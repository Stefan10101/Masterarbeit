#!/usr/bin/env python3
"""
Per-timestamp GAM (mode A).

Solver: mgcv bam (discrete) via fit_gam.R / predict_gam.R.
No numpy fallback.

Formulas searched on DEV:
  te_xy_s_elev   te(x,y)+s(elev)+terrain+CLC
  te_xy_ti_elev  + ti(x,elev)+ti(y,elev)
  te_xyelev      te(x,y,elev)+terrain+CLC
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

from shared.terrain import elev_bin


@dataclass
class GAMConfig:
    formula: str = "te_xy_s_elev"
    n_splines: int = 10
    spline_order: int = 3
    use_clc: bool = True
    use_terrain: bool = True
    min_clc_count: int = 15
    two_step: bool = True
    tau_wet: float = 0.5
    log_amount: bool = True
    rscript: str = "Rscript"
    fit_r: str = "fit_gam.R"
    min_stations: int = 10
    predict_tile: int = 50000
    seed: int = 22
    lam: float = 1.0  # numpy fallback only
    trace: float = 0.1
    r_timeout: float = 600.0
    rh_t_mode: str = "none"
    wind_watershed: bool = True


def two_step_var(var: str) -> bool:
    v = var.lower()
    return v.startswith("precip") or v.startswith("snow") or v.startswith("slr")


def clip_var(var: str, pred: np.ndarray) -> np.ndarray:
    v = str(var).lower()
    out = np.asarray(pred, dtype=np.float64)
    if v.startswith("slr"):
        return np.clip(out, 0.0, 60.0)
    if v.startswith("precip") or v.startswith("snow") or v.startswith("wind") or v.startswith("swe"):
        return np.maximum(out, 0.0)
    if v.startswith("rh"):
        return np.clip(out, 0.0, 100.0)
    return out


def _knots(x, n_basis, order):
    x = np.asarray(x, dtype=np.float64)
    ux = np.unique(x[np.isfinite(x)])
    if ux.size < 3:
        lo, hi = (float(ux[0]), float(ux[0]) + 1.0) if ux.size else (0.0, 1.0)
        return np.concatenate([np.full(order, lo), np.array([lo, hi]), np.full(order, hi)])
    n_basis = max(order + 1, min(int(n_basis), ux.size - 1))
    n_inner = max(2, n_basis - order + 1)
    qs = np.linspace(0.0, 1.0, n_inner)
    inner = np.quantile(x[np.isfinite(x)], qs)
    inner = np.unique(inner)
    if inner.size < 2:
        inner = np.array([float(ux[0]), float(ux[-1])])
    lo, hi = float(ux[0]), float(ux[-1])
    if hi <= lo:
        hi = lo + 1.0
    return np.concatenate([np.full(order, lo), inner, np.full(order, hi)])


def _bs(x, knots, order, n_basis):
    x = np.asarray(x, dtype=np.float64)
    B = np.zeros((x.size, n_basis), dtype=np.float64)
    for j in range(n_basis):
        c = np.zeros(n_basis)
        c[j] = 1.0
        B[:, j] = BSpline(knots, c, order, extrapolate=True)(x)
    return B


def _penalty(n):
    if n < 3:
        return np.eye(n)
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i], D[i, i + 1], D[i, i + 2] = 1.0, -2.0, 1.0
    return D.T @ D


class GAMInterpolator:
    def __init__(self, cfg: GAMConfig):
        self.cfg = cfg
        self._use_r = shutil.which(cfg.rscript) is not None
        self._r_dir = Path(__file__).resolve().parent
        self._knots = {}
        self._coef = None
        self._clc_levels = []
        self._r_model = None
        self._r_tmp = None
        self._backend = None

    def close(self):
        tmp = getattr(self, "_r_tmp", None)
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        self._r_tmp = None
        self._r_model = None

    def _frame(self, x, y, elev, values=None, clc=None, slope=None, sinasp=None, cosasp=None,
               tmean=None, tpi=None, ridge=None, region=None, elev_bin=None,
               extra=None):
        df = pd.DataFrame({
            "x": np.asarray(x, dtype=np.float64),
            "ycoord": np.asarray(y, dtype=np.float64),
            "elev": np.asarray(elev, dtype=np.float64),
        })
        if values is not None:
            df["y"] = np.asarray(values, dtype=np.float64)
        if tmean is not None:
            v = np.asarray(tmean, dtype=np.float64)
            df["tmean"] = np.where(np.isfinite(v), v, np.nanmean(v) if np.isfinite(v).any() else 0.0)
        if self.cfg.use_terrain:
            for name, arr, fill in (
                ("slope", slope, 0.0),
                ("sinasp", sinasp, 0.0),
                ("cosasp", cosasp, 1.0),
                ("tpi", tpi, 0.0),
                ("signed_dist_to_ridge", ridge, 0.0),
            ):
                if arr is None:
                    continue
                v = np.asarray(arr, dtype=np.float64)
                df[name] = np.where(np.isfinite(v), v, fill)
        if self.cfg.use_clc and clc is not None:
            df["clc"] = np.asarray(clc, dtype=np.int32)
        if region is not None:
            df["region"] = np.asarray(region, dtype=np.int32)
        if elev_bin is not None:
            df["elev_bin"] = np.asarray(elev_bin, dtype=np.int32)
        if extra:
            stats = getattr(self, "_extra_stats", {}) or {}
            for name, arr in extra.items():
                if arr is None:
                    continue
                v = np.asarray(arr, dtype=np.float64)
                if name in stats:
                    mu, sd = stats[name]
                else:
                    mu = np.nanmean(v) if np.isfinite(v).any() else 0.0
                    sd = np.nanstd(v) if np.isfinite(v).any() else 1.0
                    sd = sd if np.isfinite(sd) and sd > 1e-8 else 1.0
                df[name] = np.where(np.isfinite(v), (v - mu) / sd, 0.0)
        return df

    def _fit_r(self, df: pd.DataFrame, family: str) -> bool:
        script = self._r_dir / self.cfg.fit_r
        if not script.exists() or not self._use_r:
            raise RuntimeError("Rscript or fit_gam.R not available")
        self.close()
        tmp = Path(tempfile.mkdtemp(prefix="gam_"))
        train = tmp / "train.parquet"
        df.to_parquet(train, index=False)
        out = tmp / "fit"
        cmd = [
            self.cfg.rscript, str(script), str(train), str(out),
            self.cfg.formula, family, str(int(self.cfg.n_splines)),
        ]
        proc = None
        try:
            # Popen + explicit kill: subprocess.run(timeout=) on Windows can
            # raise and then hang in communicate/cleanup if R still holds the
            # temp dir, which freezes the process-pool worker forever.
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=float(self.cfg.r_timeout))
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.communicate(timeout=10)
                except Exception:
                    pass
                raise
            if proc.returncode != 0:
                raise subprocess.CalledProcessError(
                    proc.returncode, cmd, output=stdout, stderr=stderr,
                )
        except Exception as exc:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except Exception:
                    pass
            err = ""
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                err = exc.stderr[-500:]
            try:
                shutil.rmtree(tmp, ignore_errors=True)
            except Exception:
                pass
            raise RuntimeError(
                f"mgcv fit failed ({type(exc).__name__}): {err}"
            ) from exc
        model = out / "model.rds"
        if not model.exists():
            shutil.rmtree(tmp, ignore_errors=True)
            raise RuntimeError("mgcv fit produced no model.rds")
        self._r_model = model
        self._r_tmp = tmp
        return True

    def _predict_r(self, df: pd.DataFrame) -> np.ndarray | None:
        if self._r_model is None or self._r_tmp is None:
            return None
        pred_script = self._r_dir / "predict_gam.R"
        q = self._r_tmp / "query.parquet"
        o = self._r_tmp / "pred.parquet"
        df.to_parquet(q, index=False)
        try:
            subprocess.run(
                [self.cfg.rscript, str(pred_script), str(self._r_model), str(q), str(o)],
                check=True, capture_output=True, text=True,
                timeout=float(self.cfg.r_timeout),
            )
            return pd.read_parquet(o)["predicted"].to_numpy(dtype=np.float64)
        except Exception as exc:
            err = ""
            if isinstance(exc, subprocess.CalledProcessError):
                err = (exc.stderr or exc.stdout or "")[-400:]
            print(f"  mgcv predict failed: {type(exc).__name__} {err}", flush=True)
            return None

    def _fit_numpy(self, x, y, elev, values, clc, slope, sinasp, cosasp, family: str = "gaussian"):
        n_s, k = self.cfg.n_splines, self.cfg.spline_order
        self._knots = {
            "x": _knots(x, n_s, k), "y": _knots(y, n_s, k), "z": _knots(elev, n_s, k),
        }
        if self.cfg.use_terrain:
            sl = np.zeros_like(x) if slope is None else np.asarray(slope, dtype=np.float64)
            sa = np.zeros_like(x) if sinasp is None else np.asarray(sinasp, dtype=np.float64)
            ca = np.ones_like(x) if cosasp is None else np.asarray(cosasp, dtype=np.float64)
            sl = np.where(np.isfinite(sl), sl, 0.0)
            sa = np.where(np.isfinite(sa), sa, 0.0)
            ca = np.where(np.isfinite(ca), ca, 1.0)
            self._knots["sl"] = _knots(sl, max(n_s // 2, 4), k)
            self._knots["sa"] = _knots(sa, max(n_s // 2, 4), k)
            self._knots["ca"] = _knots(ca, max(n_s // 2, 4), k)
        X, widths = self._design(x, y, elev, clc, slope, sinasp, cosasp, fit=True)
        pen = np.zeros((X.shape[1], X.shape[1]))
        col = 1
        for w in widths[1:]:
            if w >= 3:
                pen[col:col + w, col:col + w] = _penalty(w)
            col += w
        lam = float(self.cfg.lam)
        if family == "binomial":
            # IRLS logistic with ridge + spline penalty. Keeps probabilities
            # from collapsing to the global mean on sparse snow/precip.
            yb = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
            n = yb.size
            # start at the logit of the mean
            mu0 = float(np.clip(yb.mean(), 1e-3, 1 - 1e-3))
            eta = np.full(n, np.log(mu0 / (1 - mu0)))
            coef = np.zeros(X.shape[1])
            for _ in range(12):
                mu = 1.0 / (1.0 + np.exp(-np.clip(eta, -20, 20)))
                w = mu * (1.0 - mu)
                w = np.maximum(w, 1e-6)
                z = eta + (yb - mu) / w
                WX = X * w[:, None]
                XtWX = X.T @ WX + lam * pen + 1e-6 * np.eye(X.shape[1])
                try:
                    coef = np.linalg.solve(XtWX, X.T @ (w * z))
                except np.linalg.LinAlgError:
                    coef = np.linalg.lstsq(XtWX, X.T @ (w * z), rcond=None)[0]
                eta = X @ coef
            self._coef = coef
            self._family = "binomial"
        else:
            XtX = X.T @ X + lam * pen + 1e-8 * np.eye(X.shape[1])
            try:
                self._coef = np.linalg.solve(XtX, X.T @ values)
            except np.linalg.LinAlgError:
                self._coef = np.linalg.lstsq(XtX, X.T @ values, rcond=None)[0]
            self._family = "gaussian"
        self._backend = "numpy"

    def _design(self, x, y, elev, clc, slope, sinasp, cosasp, fit: bool):
        ns, k = self.cfg.n_splines, self.cfg.spline_order
        Bx = _bs(x, self._knots["x"], k, ns)
        By = _bs(y, self._knots["y"], k, ns)
        Bz = _bs(elev, self._knots["z"], k, ns)
        parts = [np.ones((x.size, 1))]
        fid = self.cfg.formula
        if fid == "te_xyelev":
            step = 2
            T = (Bx[:, ::step][:, :, None, None]
                 * By[:, ::step][:, None, :, None]
                 * Bz[:, ::step][:, None, None, :])
            parts.append(T.reshape(x.size, -1))
        elif fid == "s_xy_s_elev":
            parts.append(Bx)
            parts.append(By)
            parts.append(Bz)
        else:
            step = 2
            tens = (Bx[:, ::step][:, :, None] * By[:, ::step][:, None, :]).reshape(x.size, -1)
            parts.append(tens)
            parts.append(Bz)
            if fid == "te_xy_ti_elev":
                parts.append((Bx[:, ::step][:, :, None] * Bz[:, ::step][:, None, :]).reshape(x.size, -1))
                parts.append((By[:, ::step][:, :, None] * Bz[:, ::step][:, None, :]).reshape(x.size, -1))
        if self.cfg.use_terrain and "sl" in self._knots:
            n2 = max(ns // 2, 4)
            sl = np.zeros_like(x) if slope is None else np.asarray(slope, dtype=np.float64)
            sa = np.zeros_like(x) if sinasp is None else np.asarray(sinasp, dtype=np.float64)
            ca = np.ones_like(x) if cosasp is None else np.asarray(cosasp, dtype=np.float64)
            sl = np.where(np.isfinite(sl), sl, 0.0)
            sa = np.where(np.isfinite(sa), sa, 0.0)
            ca = np.where(np.isfinite(ca), ca, 1.0)
            parts.append(_bs(sl, self._knots["sl"], k, n2))
            parts.append(_bs(sa, self._knots["sa"], k, n2))
            parts.append(_bs(ca, self._knots["ca"], k, n2))
        # Enabled continuous covariates as standardized linear terms.
        for name, arr in getattr(self, "_extra_linear", []) or []:
            v = np.asarray(arr, dtype=np.float64)
            if v.shape[0] != x.size:
                continue
            mu, sd = getattr(self, "_extra_stats", {}).get(name, (0.0, 1.0))
            parts.append(((np.where(np.isfinite(v), v, mu) - mu) / sd).reshape(-1, 1))
        if self.cfg.use_clc and clc is not None:
            g = np.asarray(clc, dtype=np.int32)
            if fit:
                keep = []
                for lv in sorted(set(g.tolist())):
                    if lv != 0 and int((g == lv).sum()) >= self.cfg.min_clc_count:
                        keep.append(lv)
                self._clc_levels = keep
            if self._clc_levels:
                parts.append(np.column_stack([(g == lv).astype(np.float64) for lv in self._clc_levels]))
        widths = [p.shape[1] for p in parts]
        return np.column_stack(parts), widths

    def fit_gaussian(self, x, y, elev, values, clc=None, slope=None, sinasp=None, cosasp=None,
                     family: str = "gaussian", tmean=None, tpi=None, ridge=None, region=None,
                     elev_bin=None, extra=None):
        self._fit_args = (
            np.asarray(x, float), np.asarray(y, float), np.asarray(elev, float),
            np.asarray(values, float), clc, slope, sinasp, cosasp,
        )
        if extra is None:
            extra = getattr(self, "_pending_extra", None)
        n = len(np.asarray(x))
        if extra:
            # Drop any extra array that does not match the current donor length
            # (two-step amount and per-region fits subset the main arrays).
            matched = {}
            for name, arr in extra.items():
                if arr is None:
                    continue
                v = np.asarray(arr, dtype=np.float64)
                if v.shape[0] == n:
                    matched[name] = v
            extra = matched or None
        if extra:
            self._extra_stats = {}
            cleaned = []
            for name, arr in extra.items():
                v = np.asarray(arr, dtype=np.float64)
                mu = float(np.nanmean(v)) if np.isfinite(v).any() else 0.0
                sd = float(np.nanstd(v)) if np.isfinite(v).any() else 1.0
                sd = sd if np.isfinite(sd) and sd > 1e-8 else 1.0
                self._extra_stats[name] = (mu, sd)
                cleaned.append((name, v))
            self._extra_linear = cleaned
        df = self._frame(
            x, y, elev, values, clc, slope, sinasp, cosasp,
            tmean=tmean, tpi=tpi, ridge=ridge, region=region, elev_bin=elev_bin,
            extra=extra,
        )
        if self._fit_r(df, family):
            self._backend = "mgcv"
            self._family = family
            return self
        raise RuntimeError("mgcv fit returned without a model")

    def predict_raw(self, x, y, elev, clc=None, slope=None, sinasp=None, cosasp=None,
                    tmean=None, tpi=None, ridge=None, region=None, elev_bin=None) -> np.ndarray:
        qextra = getattr(self, "_pending_extra_q", None)
        if qextra:
            self._extra_linear = [(n, np.asarray(a)) for n, a in qextra.items()]
        if getattr(self, "_backend", None) == "mgcv":
            df = self._frame(
                x, y, elev, None, clc, slope, sinasp, cosasp,
                tmean=tmean, tpi=tpi, ridge=ridge, region=region, elev_bin=elev_bin,
                extra=qextra,
            )
            hat = self._predict_r(df)
            if hat is None:
                raise RuntimeError("mgcv predict failed")
            return hat
        raise RuntimeError("GAM has no mgcv model")

    def predict_timestamp(
        self, x, y, elev, values, xq, yq, zq,
        clc=None, clc_q=None, slope=None, slope_q=None,
        sinasp=None, sinasp_q=None, cosasp=None, cosasp_q=None,
        var: str = "temp_mean", trace: float | None = None,
        tmean=None, tmean_q=None, region=None, region_q=None,
        tpi=None, tpi_q=None, ridge=None, ridge_q=None,
        extra=None, extra_q=None,
    ) -> np.ndarray:
        values = np.asarray(values, float)
        tr = self.cfg.trace if trace is None else float(trace)
        self._pending_extra = extra
        self._pending_extra_q = extra_q
        if (
            self.cfg.wind_watershed
            and str(var).lower().startswith("wind")
            and region is not None
            and region_q is not None
        ):
            hat = self._predict_by_region(
                x, y, elev, values, xq, yq, zq,
                clc, clc_q, slope, slope_q, sinasp, sinasp_q, cosasp, cosasp_q,
                var, tr, tmean, tmean_q, region, region_q,
                tpi, tpi_q, ridge, ridge_q,
            )
            return clip_var(var, hat)
        try:
            hat = self._predict_one(
                x, y, elev, values, xq, yq, zq,
                clc, clc_q, slope, slope_q, sinasp, sinasp_q, cosasp, cosasp_q,
                var, tr, tmean, tmean_q, tpi, tpi_q, ridge, ridge_q, region, region_q,
            )
            return clip_var(var, hat)
        finally:
            self.close()

    def _predict_by_region(self, x, y, elev, values, xq, yq, zq,
                           clc, clc_q, slope, slope_q, sinasp, sinasp_q, cosasp, cosasp_q,
                           var, tr, tmean, tmean_q, region, region_q,
                           tpi=None, tpi_q=None, ridge=None, ridge_q=None):
        region = np.asarray(region)
        region_q = np.asarray(region_q)
        out = np.empty(np.asarray(xq).size, dtype=np.float64)
        x = np.asarray(x); y = np.asarray(y); elev = np.asarray(elev)
        for r in np.unique(region_q):
            qmask = region_q == r
            dmask = region == r
            if int(dmask.sum()) < max(self.cfg.min_stations, 5):
                dmask = np.ones(x.size, dtype=bool)
            try:
                # Temporarily subset pending extras to this region's donors/queries.
                saved_extra = getattr(self, "_pending_extra", None)
                saved_q = getattr(self, "_pending_extra_q", None)
                if saved_extra:
                    self._pending_extra = {
                        k: np.asarray(v)[dmask] for k, v in saved_extra.items()
                        if v is not None and np.asarray(v).shape[0] == dmask.shape[0]
                    }
                if saved_q:
                    self._pending_extra_q = {
                        k: np.asarray(v)[qmask] for k, v in saved_q.items()
                        if v is not None and np.asarray(v).shape[0] == qmask.shape[0]
                    }
                out[qmask] = self._predict_one(
                    x[dmask], y[dmask], elev[dmask], values[dmask],
                    np.asarray(xq)[qmask], np.asarray(yq)[qmask], np.asarray(zq)[qmask],
                    None if clc is None else np.asarray(clc)[dmask],
                    None if clc_q is None else np.asarray(clc_q)[qmask],
                    None if slope is None else np.asarray(slope)[dmask],
                    None if slope_q is None else np.asarray(slope_q)[qmask],
                    None if sinasp is None else np.asarray(sinasp)[dmask],
                    None if sinasp_q is None else np.asarray(sinasp_q)[qmask],
                    None if cosasp is None else np.asarray(cosasp)[dmask],
                    None if cosasp_q is None else np.asarray(cosasp_q)[qmask],
                    var, tr,
                    None if tmean is None else np.asarray(tmean)[dmask],
                    None if tmean_q is None else np.asarray(tmean_q)[qmask],
                    None if tpi is None else np.asarray(tpi)[dmask],
                    None if tpi_q is None else np.asarray(tpi_q)[qmask],
                    None if ridge is None else np.asarray(ridge)[dmask],
                    None if ridge_q is None else np.asarray(ridge_q)[qmask],
                    np.asarray(region)[dmask],
                    np.asarray(region_q)[qmask],
                )
            finally:
                self._pending_extra = saved_extra
                self._pending_extra_q = saved_q
                self.close()
        return out

    def _predict_one(self, x, y, elev, values, xq, yq, zq,
                     clc, clc_q, slope, slope_q, sinasp, sinasp_q, cosasp, cosasp_q,
                     var, tr, tmean, tmean_q,
                     tpi=None, tpi_q=None, ridge=None, ridge_q=None,
                     region=None, region_q=None):
        if self.cfg.two_step and two_step_var(var):
            if str(var).lower().startswith("slr"):
                self.cfg.log_amount = False
            # Elevation bins so the occurrence and amount models see that
            # low bins are dry and high bins hold the mass (snow and precip).
            eb = elev_bin(elev)
            eb_q = elev_bin(zq)
            wet = (values > tr).astype(float)
            self.fit_gaussian(
                x, y, elev, wet, clc, slope, sinasp, cosasp,
                family="binomial", tmean=tmean, tpi=tpi, ridge=ridge, region=region,
                elev_bin=eb,
            )
            p = np.clip(self.predict_raw(
                xq, yq, zq, clc_q, slope_q, sinasp_q, cosasp_q,
                tmean=tmean_q, tpi=tpi_q, ridge=ridge_q, region=region_q,
                elev_bin=eb_q,
            ), 0.0, 1.0)
            wet_m = values > tr
            if wet_m.sum() < 5:
                # Too few wet donors for an amount model. Occurrence is
                # unusable; return a dry field of the query length.
                return np.zeros(p.size, dtype=np.float64)
            wet_vals = np.maximum(np.asarray(values)[wet_m], 0.0)
            # Data-driven cap: wet p99 of this timestamp. Stops spline
            # extrapolation (common on sparse high-elev snow donors) from
            # producing expm1 of large linear predictors.
            cap = float(np.quantile(wet_vals, 0.99)) if wet_vals.size else 1e3
            cap = max(cap, 1.0)
            use_log = bool(getattr(self.cfg, "log_amount", True))
            log_cap = np.log1p(cap) if use_log else cap
            amt_in = np.log1p(wet_vals) if use_log else wet_vals
            # Subset pending extras to the wet donors so frame lengths match.
            extra_wet = None
            pending = getattr(self, "_pending_extra", None)
            if pending:
                extra_wet = {k: np.asarray(v)[wet_m] for k, v in pending.items()
                             if v is not None and np.asarray(v).shape[0] == len(wet_m)}
            self.fit_gaussian(
                np.asarray(x)[wet_m], np.asarray(y)[wet_m], np.asarray(elev)[wet_m],
                amt_in,
                None if clc is None else np.asarray(clc)[wet_m],
                None if slope is None else np.asarray(slope)[wet_m],
                None if sinasp is None else np.asarray(sinasp)[wet_m],
                None if cosasp is None else np.asarray(cosasp)[wet_m],
                family="gaussian",
                tmean=None if tmean is None else np.asarray(tmean)[wet_m],
                tpi=None if tpi is None else np.asarray(tpi)[wet_m],
                ridge=None if ridge is None else np.asarray(ridge)[wet_m],
                region=None if region is None else np.asarray(region)[wet_m],
                elev_bin=eb[wet_m],
                extra=extra_wet,
            )
            raw = self.predict_raw(
                xq, yq, zq, clc_q, slope_q, sinasp_q, cosasp_q,
                tmean=tmean_q, tpi=tpi_q, ridge=ridge_q, region=region_q,
                elev_bin=eb_q,
            )
            raw = np.minimum(raw, log_cap)
            amt = np.maximum(np.expm1(raw), 0.0) if use_log else np.maximum(raw, 0.0)
            gate = p >= self.cfg.tau_wet
            # Robust fallback: if the occurrence model never clears tau but
            # wet donors exist, open the gate on the highest-p fraction that
            # matches the donor wet rate. Prevents constant-zero fields.
            if not gate.any() and p.size > 0:
                wet_frac = float(wet_m.mean())
                k = max(1, int(np.ceil(wet_frac * p.size)))
                thr = np.partition(p, -k)[-k]
                gate = p >= thr
            return np.where(gate, amt, 0.0)
        self.fit_gaussian(
            x, y, elev, values, clc, slope, sinasp, cosasp,
            family="gaussian", tmean=tmean, tpi=tpi, ridge=ridge, region=region,
        )
        return self.predict_raw(
            xq, yq, zq, clc_q, slope_q, sinasp_q, cosasp_q,
            tmean=tmean_q, tpi=tpi_q, ridge=ridge_q, region=region_q,
        )
