#!/usr/bin/env python3
"""
Residual Graph Interpolator.

Node features: [value_norm * mask, mask, x_n, y_n, elev_n] + CLC embedding.
Initial residual: h = alpha * h0 + (1 - alpha) * Mix(h).
Masked / query nodes do not send messages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from rgi_graph import knn_edges_fast
from rgi_data import FeatureScaler
from shared.terrain import elev_bin


def two_step_var(var: str) -> bool:
    v = str(var).lower()
    return v.startswith("precip") or v.startswith("snow") or v.startswith("slr")


def clip_var(var: str, pred) -> np.ndarray:
    v = str(var).lower()
    out = np.asarray(pred, dtype=np.float64)
    if v.startswith("slr"):
        return np.clip(out, 0.0, 60.0)
    if v.startswith("precip") or v.startswith("snow") or v.startswith("wind") or v.startswith("swe"):
        return np.maximum(out, 0.0)
    if v.startswith("rh"):
        return np.clip(out, 0.0, 100.0)
    return out


def scatter_mean(src: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    out = src.new_zeros((n, src.size(1)))
    cnt = src.new_zeros((n, 1))
    out.index_add_(0, index, src)
    cnt.index_add_(0, index, torch.ones(src.size(0), 1, device=src.device, dtype=src.dtype))
    return out / cnt.clamp_min(1.0)


class MixLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
        )
        self.lin_src = nn.Linear(hidden, hidden)
        self.lin_out = nn.Linear(hidden * 2, hidden)

    def forward(self, h, edge_index, edge_attr):
        if edge_index.numel() == 0:
            agg = torch.zeros_like(h)
        else:
            src, dst = edge_index[0], edge_index[1]
            # log1p distance, raw dz already in metres — scale inside MLP
            e = edge_attr.clone()
            e[:, 0] = torch.log1p(e[:, 0].clamp_min(0.0) / 1000.0)
            e[:, 1] = e[:, 1] / 500.0
            msg = self.lin_src(h[src]) * torch.sigmoid(self.edge_mlp(e))
            agg = scatter_mean(msg, dst, h.size(0))
        return self.lin_out(torch.cat([h, agg], dim=-1))


class ResidualGNN(nn.Module):
    def __init__(
        self,
        n_clc: int,
        hidden: int = 64,
        n_layers: int = 3,
        alpha: float = 0.2,
        dropout: float = 0.1,
        clc_embed_dim: int = 8,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.n_layers = int(n_layers)
        self.clc_emb = nn.Embedding(max(n_clc, 1), clc_embed_dim)
        in_dim = 2 + 3 + clc_embed_dim + int(extra_dim)  # value*mask, mask, xyz, clc, extras
        self.in_proj = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([MixLayer(hidden) for _ in range(self.n_layers)])
        self.dropout = float(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, value, mask, xyz, clc_idx, edge_index, edge_attr, extra=None):
        clc = self.clc_emb(clc_idx)
        parts = [value * mask, mask, xyz, clc]
        if extra is not None:
            parts.append(extra)
        x0 = torch.cat(parts, dim=-1)
        h0 = self.in_proj(x0)
        h = h0
        a = self.alpha
        for layer in self.layers:
            mix = layer(h, edge_index, edge_attr)
            # No ReLU: a non-negative residual update prevented the head from
            # learning negative temperatures (predictions floored at 0).
            mix = F.dropout(mix, p=self.dropout, training=self.training)
            h = a * h0 + (1.0 - a) * mix
        return self.head(h).squeeze(-1)


@dataclass
class RGIConfig:
    k: int = 10
    n_layers: int = 3
    alpha: float = 0.2
    alpha_z: float = 10.0
    hidden_dim: int = 64
    dropout: float = 0.1
    clc_embed_dim: int = 8
    epochs: int = 80
    patience: int = 12
    lr: float = 1e-3
    weight_decay: float = 1e-4
    train_mask_frac: float = 0.25
    batch_times: int = 8
    seed: int = 22
    min_stations: int = 10
    device: str = "auto"   # auto | cuda | cpu
    use_amp: bool = True
    two_step: bool = False
    tau_wet: float = 0.5
    trace: float = 0.1
    extra_cols: tuple = ()
    var_name: str = ""


def resolve_device(spec: str = "auto") -> torch.device:
    spec = (spec or "auto").lower()
    if spec == "cpu":
        return torch.device("cpu")
    if spec == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("rgi.device=cuda but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(dev: torch.device) -> str:
    if dev.type == "cuda":
        i = torch.cuda.current_device()
        name = torch.cuda.get_device_name(i)
        mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
        return f"cuda:{i} {name} ({mem:.1f} GiB)"
    return "cpu"


class RGI:
    """Train / predict wrapper. One instance per variable."""

    def __init__(self, cfg: RGIConfig):
        self.cfg = cfg
        self.scaler: Optional[FeatureScaler] = None
        self.net: Optional[ResidualGNN] = None
        self.ind: Optional["RGI"] = None
        self.device = resolve_device(cfg.device)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

    def _build_net(self, n_clc: int) -> ResidualGNN:
        torch.manual_seed(self.cfg.seed)
        extra = len(self.cfg.extra_cols)
        # 250 m elev-bin as a single smooth index for two-step (precip/snow).
        if self.cfg.two_step and two_step_var(self.cfg.var_name):
            extra += 1
        net = ResidualGNN(
            n_clc=n_clc,
            hidden=self.cfg.hidden_dim,
            n_layers=self.cfg.n_layers,
            alpha=self.cfg.alpha,
            dropout=self.cfg.dropout,
            clc_embed_dim=self.cfg.clc_embed_dim,
            extra_dim=extra,
        )
        return net.to(self.device)

    def _tensors_for_frame(self, frame: pd.DataFrame, query_idx: np.ndarray, var: str):
        """frame: all nodes this timestamp (obs + queries). query_idx: positions that must not send."""
        n = len(frame)
        sender = np.ones(n, dtype=bool)
        sender[query_idx] = False
        elev = frame["elev"].to_numpy()
        ei, ea = knn_edges_fast(
            frame["x"].to_numpy(),
            frame["y"].to_numpy(),
            elev,
            sender,
            self.cfg.k,
            self.cfg.alpha_z,
        )
        raw_v = frame[var].to_numpy(dtype=np.float32)
        mask = np.ones((n, 1), dtype=np.float32)
        mask[query_idx] = 0.0
        value = self.scaler.transform_value(raw_v).reshape(-1, 1)
        value = value * mask
        xyz = self.scaler.coord_block(frame["x"], frame["y"], elev)
        clc = self.scaler.clc_index(frame["clc_code"])
        extra = self.scaler.extra_block(frame)
        # Append scaled 250 m elev-bin for two-step (smooth, not free one-hot).
        if self.cfg.two_step and two_step_var(var):
            b = elev_bin(elev).astype(np.float32)
            b_s = ((b - b.mean()) / max(b.std(), 1.0)).reshape(-1, 1)
            extra = b_s if extra is None else np.hstack([extra, b_s])
        nb = self.device.type == "cuda"
        t = {
            "value": torch.from_numpy(value).to(self.device, non_blocking=nb),
            "mask": torch.from_numpy(mask).to(self.device, non_blocking=nb),
            "xyz": torch.from_numpy(xyz).to(self.device, non_blocking=nb),
            "clc": torch.from_numpy(clc).to(self.device, non_blocking=nb),
            "extra": None if extra is None else torch.from_numpy(extra).to(self.device, non_blocking=nb),
            "edge_index": torch.from_numpy(ei).to(self.device, non_blocking=nb),
            "edge_attr": torch.from_numpy(ea).to(self.device, non_blocking=nb),
        }
        y = torch.from_numpy(self.scaler.transform_value(raw_v)).to(self.device, non_blocking=nb)
        return t, y

    def fit(
        self,
        train_df,
        var: str,
        val_df=None,
        log=print,
        force_log_amount: bool | None = None,
        on_epoch=None,
    ) -> dict:
        # on_epoch(model, epoch, val_mse) -> bool. Return True to abort.
        # Used by the tune script for the champion-relative early stop.
        # Amount models for precip/snow train in log1p. The indicator instance
        # must stay on the raw 0/1 scale; otherwise expm1 maps it to ~1 and the
        # gate never closes.
        if force_log_amount is not None:
            self.log_amount = bool(force_log_amount)
        else:
            self.log_amount = bool(two_step_var(var)) and not str(var).lower().startswith("slr")
        raw_df = train_df
        # Clip bound for the amount inverse. 1.0x wet p99 stops a runaway head
        # from sitting at the cap when the gate is open everywhere.
        raw_vals = np.asarray(train_df[var], dtype=np.float64)
        wet_vals = raw_vals[raw_vals > 0.1]
        self._amt_clip = float(np.quantile(wet_vals, 0.99)) if len(wet_vals) else 1e3
        if getattr(self, "log_amount", False):
            train_df = train_df.copy()
            train_df[var] = np.log1p(np.maximum(train_df[var].to_numpy(dtype=np.float64), 0.0))
            if val_df is not None and len(val_df):
                val_df = val_df.copy()
                val_df[var] = np.log1p(np.maximum(val_df[var].to_numpy(dtype=np.float64), 0.0))
        # Occurrence gate stays on for precip/snow. Weekly precip is ~95% wet;
        # turning the indicator off leaves an unbounded amount head.
        use_two = bool(self.cfg.two_step and two_step_var(var))
        if use_two and log:
            wet = float(np.mean(raw_vals > self.cfg.trace)) if len(raw_vals) else 0.0
            log(f"  two_step on: wet={wet:.3f}")
        self.cfg.two_step = use_two
        self.cfg.var_name = var
        # Keep full frames so the donor distribution at predict time matches
        # training. Loss is masked to wet queries inside epoch_loss when two-step.
        self.scaler = FeatureScaler()
        self.scaler.extra_keys = tuple(self.cfg.extra_cols)
        self.scaler.fit(train_df, var)
        self.net = self._build_net(len(self.scaler.clc_codes))
        if log:
            log(f"  device {describe_device(self.device)}  amp={self.cfg.use_amp and self.device.type=='cuda'}")
        opt = torch.optim.Adam(
            self.net.parameters(),
            lr=self.cfg.lr,
            weight_decay=self.cfg.weight_decay,
        )
        rng = np.random.default_rng(self.cfg.seed)
        best_state = None
        best_val = np.inf
        stale = 0
        history = []
        aborted = False
        use_amp = bool(self.cfg.use_amp and self.device.type == "cuda")
        try:
            scaler_amp = torch.amp.GradScaler("cuda", enabled=use_amp)
        except TypeError:
            scaler_amp = torch.cuda.amp.GradScaler(enabled=use_amp)

        def epoch_loss(df, train_mode: bool) -> float:
            self.net.train(mode=train_mode)
            total = 0.0
            n_tok = 0
            groups = list(df.groupby("time", sort=False))
            if train_mode:
                rng.shuffle(groups)
            # Gradient accumulation over batch_times timestamps (config already had the key unused).
            # Reduces optimizer overhead and keeps the GPU busier, matching the SMACNP pattern.
            accum = max(1, int(self.cfg.batch_times))
            step_count = 0
            if train_mode:
                opt.zero_grad(set_to_none=True)
            for _t, g in groups:
                g = g.reset_index(drop=True)
                if len(g) < self.cfg.min_stations:
                    continue
                n = len(g)
                n_q = max(1, int(round(self.cfg.train_mask_frac * n)))
                n_q = min(n_q, n - 3) if n > 3 else 1
                q = rng.choice(n, size=n_q, replace=False)
                batch, y = self._tensors_for_frame(g, q, var)
                try:
                    amp_ctx = torch.amp.autocast("cuda", enabled=use_amp)
                except TypeError:
                    amp_ctx = torch.cuda.amp.autocast(enabled=use_amp)
                with amp_ctx:
                    pred = self.net(
                        batch["value"], batch["mask"], batch["xyz"], batch["clc"],
                        batch["edge_index"], batch["edge_attr"], extra=batch["extra"],
                    )
                    q_t = torch.from_numpy(q.astype(np.int64)).to(self.device, non_blocking=(self.device.type == "cuda"))
                    # When two-step, amount loss only on wet queries (raw > trace).
                    if use_two and self.log_amount:
                        raw_q = np.asarray(g[var].to_numpy()[q], dtype=np.float64)
                        # g[var] is already log1p; recover approximate wet
                        wet_q = raw_q > np.log1p(self.cfg.trace)
                        if wet_q.sum() == 0:
                            continue
                        q_t = q_t[torch.from_numpy(wet_q).to(self.device, non_blocking=(self.device.type == "cuda"))]
                    loss = F.mse_loss(pred[q_t], y[q_t])
                if train_mode:
                    scaler_amp.scale(loss / accum).backward()
                    step_count += 1
                    if step_count % accum == 0:
                        scaler_amp.unscale_(opt)
                        nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                        scaler_amp.step(opt)
                        scaler_amp.update()
                        opt.zero_grad(set_to_none=True)
                total += float(loss.item()) * n_q
                n_tok += n_q
            # Final partial accumulation step
            if train_mode and step_count % accum != 0:
                scaler_amp.unscale_(opt)
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                scaler_amp.step(opt)
                scaler_amp.update()
                opt.zero_grad(set_to_none=True)
            return total / max(n_tok, 1)

        for epoch in range(1, self.cfg.epochs + 1):
            tr = epoch_loss(train_df, True)
            if val_df is not None and len(val_df):
                with torch.no_grad():
                    va = epoch_loss(val_df, False)
            else:
                va = tr
            history.append({"epoch": epoch, "train": tr, "val": va})
            if va + 1e-6 < best_val:
                best_val = va
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            # Relative-improvement early stop: stop if relative drop in val loss
            # over the last 12 epochs is < 0.3 %.
            if len(history) >= 12:
                old = history[-12]["val"]
                new = history[-1]["val"]
                if old > 0 and (old - new) / old < 0.003:
                    if log:
                        log(f"  relative-stop at epoch {epoch}  "
                            f"rel_drop={(old - new) / old:.4f} < 0.003")
                    break
            if on_epoch is not None and on_epoch(self, epoch, va):
                aborted = True
                if log:
                    log(f"  champion abort at epoch {epoch}")
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        if self.cfg.two_step and two_step_var(var):
            ind_cfg = RGIConfig(**{**self.cfg.__dict__, "two_step": False, "var_name": var})
            self.ind = RGI(ind_cfg)
            ind_df = raw_df.copy()
            ind_df[var] = (np.asarray(raw_df[var], dtype=np.float64) > self.cfg.trace).astype(np.float32)
            val_ind = None
            if val_df is not None and len(val_df):
                val_ind = val_df.copy()
                val_ind[var] = (np.asarray(val_df[var], dtype=np.float64) > self.cfg.trace).astype(np.float32)
            # Indicator stays on the 0/1 scale — never log1p.
            self.ind.fit(ind_df, var, val_df=val_ind, log=None, force_log_amount=False)
        return {
            "best_val_mse": best_val,
            "epochs": history[-1]["epoch"] if history else 0,
            "early_stopped": aborted,
        }

    @torch.no_grad()
    def predict_frame(self, obs_df, query_df, var: str) -> np.ndarray:
        """obs_df sends, query_df receives. Same columns including dummy var on queries."""
        obs = obs_df.reset_index(drop=True)
        qry = query_df.reset_index(drop=True)
        # Scaler was fit on log1p(amount). Donors must enter in the same space.
        if getattr(self, "log_amount", False):
            obs = obs.copy()
            qry = qry.copy()
            obs[var] = np.log1p(np.maximum(obs[var].to_numpy(dtype=np.float64), 0.0))
            qry[var] = np.log1p(np.maximum(qry[var].to_numpy(dtype=np.float64), 0.0))
        frame = pd.concat([obs, qry], ignore_index=True)
        q_idx = np.arange(len(obs), len(frame))
        batch, _y = self._tensors_for_frame(frame, q_idx, var)
        pred = self.net(
            batch["value"], batch["mask"], batch["xyz"], batch["clc"],
            batch["edge_index"], batch["edge_attr"], extra=batch["extra"],
        )
        yhat = pred[len(obs):].detach().cpu().numpy()
        # Clamp the raw z-score. A runaway head otherwise overflows expm1.
        yhat = np.clip(yhat, -6.0, 6.0)
        yhat = self.scaler.inverse_value(yhat)
        if getattr(self, "log_amount", False):
            cap = float(getattr(self, "_amt_clip", 1e3))
            yhat = np.clip(yhat, 0.0, np.log1p(cap))
            yhat = np.expm1(yhat)
        yhat = clip_var(var or self.cfg.var_name, yhat)
        if self.ind is not None:
            p_raw = np.asarray(self.ind.predict_frame(obs_df, query_df, var), dtype=np.float64)
            # Indicator head is unbounded. Sigmoid to a probability, then soft-gate.
            p_wet = 1.0 / (1.0 + np.exp(-np.clip(p_raw, -20, 20)))
            yhat = p_wet * np.maximum(yhat, 0.0)
        return yhat

    def predict_stations_at_time(self, df_t, var: str, hold_names) -> np.ndarray:
        hold_names = set(hold_names)
        obs = df_t[~df_t["station_name"].isin(hold_names)]
        qry = df_t[df_t["station_name"].isin(hold_names)]
        if qry.empty:
            return np.zeros(0, dtype=np.float32)
        return self.predict_frame(obs, qry, var)

    def state_dict(self) -> dict:
        return {
            "cfg": self.cfg.__dict__,
            "scaler": self.scaler.state_dict() if self.scaler else None,
            "net": self.net.state_dict() if self.net else None,
            "log_amount": bool(getattr(self, "log_amount", False)),
            "amt_clip": float(getattr(self, "_amt_clip", 1e3)),
            "ind": self.ind.state_dict() if self.ind is not None else None,
        }

    def save(self, path) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path) -> "RGI":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        cfg = RGIConfig(**{k: v for k, v in blob["cfg"].items() if k in RGIConfig.__dataclass_fields__})
        obj = cls(cfg)
        obj.scaler = FeatureScaler.from_state(blob["scaler"])
        obj.net = obj._build_net(len(obj.scaler.clc_codes))
        obj.net.load_state_dict(blob["net"])
        obj.net.eval()
        obj.log_amount = bool(blob.get("log_amount", False))
        obj._amt_clip = float(blob.get("amt_clip", 1e3))
        ind_blob = blob.get("ind")
        if ind_blob is not None:
            ind_cfg = RGIConfig(**{k: v for k, v in ind_blob["cfg"].items() if k in RGIConfig.__dataclass_fields__})
            ind = cls(ind_cfg)
            ind.scaler = FeatureScaler.from_state(ind_blob["scaler"])
            ind.net = ind._build_net(len(ind.scaler.clc_codes))
            ind.net.load_state_dict(ind_blob["net"])
            ind.net.eval()
            ind.log_amount = bool(ind_blob.get("log_amount", False))
            ind._amt_clip = float(ind_blob.get("amt_clip", 1e3))
            obj.ind = ind
        return obj
