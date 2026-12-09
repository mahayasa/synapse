"""Metrics for per-entity time series (wearables: one row per user per day or per reading).

The tabular evaluator treats rows as independent, so it cannot tell a smooth heart-rate trace
from shuffled readings. These metrics compare sequences per entity (e.g. user_id), ordered by
a time column. Every score is 0..1, higher is better.

  entity_means     1 - KS between the per-entity means (do users differ like real users do?)
  entity_spread    1 - KS between the per-entity standard deviations
  autocorrelation  1 - KS between per-entity lag-1 autocorrelations (smooth vs jumpy)
  weekly_pattern   for date/time columns: 1 - TVD between the weekday profiles of the mean
  cross_variable   for two or more value columns: 1 - KS between per-entity correlations
                   of the first two columns (e.g. steps vs active minutes)
  sequence_shape   nearest-neighbour DTW distance of synthetic sequences to real ones, relative
                   to how close real sequences are to each other: min(1, real-real / synthetic-real)
                   on z-scored windows. Being much closer than real-real can mean copying; check the
                   leakage metrics for that.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

MIN_LEN = 5


def _ks(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return None
    return float(1 - stats.ks_2samp(a, b).statistic)


def _sequences(df: pd.DataFrame, entity: str, time: str, col: str) -> dict:
    t = pd.to_datetime(df[time], errors="coerce")
    d = df.assign(_t=t if t.notna().mean() > 0.9 else pd.to_numeric(df[time], errors="coerce"))
    out = {}
    for e, g in d.sort_values("_t").groupby(entity):
        v = pd.to_numeric(g[col], errors="coerce").dropna().to_numpy(float)
        if len(v) >= MIN_LEN:
            out[e] = v
    return out


def _acf1(v: np.ndarray) -> float:
    if v.std() == 0:
        return np.nan
    return float(np.corrcoef(v[:-1], v[1:])[0, 1])


def dtw(a: np.ndarray, b: np.ndarray, window: int | None = None) -> float:
    """Dynamic time warping distance (absolute differences, Sakoe-Chiba band), normalised by length."""
    n, m = len(a), len(b)
    w = max(window or max(n, m), abs(n - m))
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        lo, hi = max(1, i - w), min(m, i + w)
        for j in range(lo, hi + 1):
            D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / (n + m))


def _windows(seqs: dict, length: int, rng, cap: int) -> list[np.ndarray]:
    out = []
    for v in seqs.values():
        if len(v) >= length:
            s = rng.integers(0, len(v) - length + 1)
            w = v[s:s + length]
            sd = w.std()
            out.append((w - w.mean()) / (sd if sd > 0 else 1))
    rng.shuffle(out)
    return out[:cap]


def sequence_shape(real: dict, synth: dict, length: int = 28, cap: int = 40, seed: int = 0) -> dict | None:
    rng = np.random.default_rng(seed)
    length = min(length, *(len(v) for v in list(real.values()) + list(synth.values()))) if real and synth else 0
    if length < MIN_LEN:
        return None
    R, S = _windows(real, length, rng, cap), _windows(synth, length, rng, cap)
    if len(R) < 3 or len(S) < 2:
        return None
    band = max(2, length // 10)
    rr = [min(dtw(R[i], R[j], band) for j in range(len(R)) if j != i) for i in range(len(R))]
    sr = [min(dtw(s, r, band) for r in R) for s in S]
    m_rr, m_sr = float(np.median(rr)), float(np.median(sr))
    return {"median_dtw_real_real": m_rr, "median_dtw_synthetic_real": m_sr, "window": length,
            "score": 1.0 if m_sr == 0 else float(min(1.0, m_rr / m_sr))}


def timeseries_report(real: pd.DataFrame, synth: pd.DataFrame, entity: str, time: str, columns: list[str],
                      seed: int = 0) -> dict:
    out, comps = {"entity": entity, "time": time, "columns": {}}, []
    for col in columns:
        if col not in real.columns or col not in synth.columns:
            out["columns"][col] = {"note": "missing on one side"}
            continue
        r, s = _sequences(real, entity, time, col), _sequences(synth, entity, time, col)
        c = {"entities_real": len(r), "entities_synthetic": len(s)}
        c["entity_means"] = _ks([v.mean() for v in r.values()], [v.mean() for v in s.values()])
        c["entity_spread"] = _ks([v.std() for v in r.values()], [v.std() for v in s.values()])
        c["autocorrelation"] = _ks([_acf1(v) for v in r.values()], [_acf1(v) for v in s.values()])
        c["median_acf1_real"] = float(np.nanmedian([_acf1(v) for v in r.values()])) if r else None
        c["median_acf1_synthetic"] = float(np.nanmedian([_acf1(v) for v in s.values()])) if s else None
        tr, ts = pd.to_datetime(real[time], errors="coerce"), pd.to_datetime(synth[time], errors="coerce")
        if tr.notna().mean() > 0.9 and ts.notna().mean() > 0.9:
            pr = pd.to_numeric(real[col], errors="coerce").groupby(tr.dt.dayofweek).mean()
            ps = pd.to_numeric(synth[col], errors="coerce").groupby(ts.dt.dayofweek).mean()
            if pr.sum() > 0 and ps.sum() > 0 and (pr >= 0).all() and (ps >= 0).all():
                pr, ps = pr / pr.sum(), ps / ps.sum()
                idx = pr.index.union(ps.index)
                c["weekly_pattern"] = float(1 - 0.5 * np.abs(pr.reindex(idx, fill_value=0) - ps.reindex(idx, fill_value=0)).sum())
        shape = sequence_shape(r, s, seed=seed)
        if shape:
            c["sequence_shape"] = shape["score"]
            c["sequence_detail"] = shape
        vals = [c[k] for k in ("entity_means", "entity_spread", "autocorrelation", "weekly_pattern", "sequence_shape")
                if c.get(k) is not None]
        c["score"] = float(np.mean(vals)) if vals else None
        out["columns"][col] = c
        if c["score"] is not None:
            comps.append(c["score"])
    if len([c for c in columns if c in real.columns and c in synth.columns]) >= 2:
        a, b = [c for c in columns if c in real.columns and c in synth.columns][:2]

        def per_entity_corr(df):
            vals = []
            for _, g in df.groupby(entity):
                x, y = pd.to_numeric(g[a], errors="coerce"), pd.to_numeric(g[b], errors="coerce")
                ok = x.notna() & y.notna()
                if ok.sum() >= MIN_LEN and x[ok].std() > 0 and y[ok].std() > 0:
                    vals.append(float(np.corrcoef(x[ok], y[ok])[0, 1]))
            return vals
        cv = _ks(per_entity_corr(real), per_entity_corr(synth))
        if cv is not None:
            out["cross_variable"] = {"pair": f"{a}~{b}", "score": cv}
            comps.append(cv)
    out["score"] = float(np.mean(comps)) if comps else None
    return out
