#!/usr/bin/env python3
"""Event SLR from co-located HS and precipitation.

Window: fixed 24 h ending at 06 UTC on the 30-min QC series.
HN(t) = max(HS(t) - HS(t-24h), 0)   [cm]   net pack rise
P(t)  = sum of precip on (t-24h, t] [mm]
Event iff HN >= 4 cm AND P >= 2 mm.
SLR   = (HN cm * 10) / P mm        dimensionless, clip [2, 60].
Evaluable non-event = 0. True missing only when the window cannot be classified.

One value per 06 UTC endpoint that can be classified. The date key is the
calendar date of that endpoint.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = pd.Timedelta(hours=24)
MIN_HN_CM = 4.0
MIN_P_MM = 2.0
SLR_CLIP = (2.0, 60.0)

def _min_periods_for(step: pd.Timedelta) -> int:
    """Require ~80 % of the 24 h window to be present, regardless of native step."""
    if step is None or pd.isna(step) or step <= pd.Timedelta(0):
        return 20
    n = int(round(WINDOW / step))
    return max(1, int(0.8 * n))


def slr_from_half_hourly(ts: pd.Series, hs_cm: pd.Series, precip_mm: pd.Series) -> pd.DataFrame:
    """Return one row per 06 UTC endpoint with hn_cm, p_24h, slr.

    Only timestamps that fall on 06:00 UTC are evaluated. The lag and rolling
    sum look back exactly 24 h from that endpoint.
    SLR is the clipped ratio on events, 0 on evaluable non-events, and NA
    only when the window cannot be classified.
    """
    out = pd.DataFrame({"time": pd.to_datetime(ts, utc=True, errors="coerce")})
    out["hs_cm"] = pd.to_numeric(hs_cm, errors="coerce").to_numpy()
    out["precip_mm"] = pd.to_numeric(precip_mm, errors="coerce").to_numpy()
    out = out.dropna(subset=["time"]).sort_values("time")
    out = out.drop_duplicates("time", keep="last")
    if out.empty:
        return out.assign(hn_cm=np.nan, p_24h=np.nan, slr=np.nan)

    out = out.set_index("time")
    # keep only exact 06:00 UTC endpoints
    endpoints = out.index[
        (out.index.hour == 6) & (out.index.minute == 0) & (out.index.second == 0)
    ]
    if len(endpoints) == 0:
        return pd.DataFrame(columns=["time", "hs_cm", "precip_mm", "hn_cm", "p_24h", "slr"])

    # exact 24 h lag only when a sample exists 24 h back
    hs_lag = out["hs_cm"].shift(freq=WINDOW)
    aligned = out.loc[endpoints].join(hs_lag.rename("hs_lag"), how="left")

    # precip sum over the closed 24 h window; require most steps present
    # detect native step so the same code works for 30-min and hourly
    diffs = out.index.to_series().diff().dropna()
    step = diffs.median() if not diffs.empty else pd.Timedelta(hours=1)
    min_p = _min_periods_for(step)
    p_roll = out["precip_mm"].rolling(window=WINDOW, min_periods=min_p).sum()
    n_roll = out["precip_mm"].rolling(window=WINDOW, min_periods=1).count()
    aligned["p_24h"] = np.where(
        n_roll.reindex(endpoints).ge(min_p),
        p_roll.reindex(endpoints),
        np.nan,
    )
    aligned["hn_cm"] = (aligned["hs_cm"] - aligned["hs_lag"]).clip(lower=0.0)

    event = (
        aligned["hn_cm"].ge(MIN_HN_CM)
        & aligned["p_24h"].ge(MIN_P_MM)
        & aligned["hn_cm"].notna()
        & aligned["p_24h"].notna()
    )
    evaluable = aligned["hn_cm"].notna() & aligned["p_24h"].notna()
    slr = (aligned["hn_cm"] * 10.0) / aligned["p_24h"]
    slr = slr.where(event)
    slr = slr.clip(SLR_CLIP[0], SLR_CLIP[1])
    # evaluable non-event → 0; keep NA only when the window cannot be classified
    slr = slr.where(event | ~evaluable, 0.0)
    aligned["slr"] = slr
    return aligned.reset_index()


def daily_slr(hh: pd.DataFrame) -> pd.DataFrame:
    """One row per 06 UTC day that could be classified. Date is the calendar date of the endpoint.

    Includes events (positive SLR) and evaluable non-events (0). Unclassifiable windows stay out.
    """
    if hh.empty or "slr" not in hh.columns:
        return pd.DataFrame(columns=["date", "slr"])
    x = hh.dropna(subset=["slr"]).copy()
    if x.empty:
        return pd.DataFrame(columns=["date", "slr"])
    x["date"] = pd.to_datetime(x["time"], utc=True).dt.strftime("%Y-%m-%d")
    # one value per date; take the (only) value
    return x[["date", "slr"]].drop_duplicates("date", keep="last")
