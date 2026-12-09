"""Subgroup metrics: is the synthetic data equally good for every group of patients?

A generator can look good on average while it shrinks or distorts a minority group (women,
older patients, a rare diagnosis). For each subgroup column (e.g. sex, age bands, ethnicity):

  representation   Are the groups present in the same proportions as in the real data?
                   score = 1 - total variation distance between the group shares.
                   A group with at least 1% of real rows and no synthetic rows is "erased".
  fidelity         Column shapes and pair trends computed inside each group (real rows of the
                   group vs synthetic rows of the group). Worst group and gap to the best group.
  utility          The TSTR models from the overall utility test, scored on the real test rows
                   of each group. Compares the gap between groups for the model trained on
                   synthetic data with the gap for the model trained on real data, so a gap that
                   already exists in real data is not blamed on the generator.

Numeric subgroup columns are cut into bands at the real data's quantiles (default 4 bands).
Groups with too few rows are reported but not scored. Results are reported on their own and
are not part of the composite.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M

MIN_ROWS_FIDELITY = 30      # real and synthetic rows a group needs before its fidelity is scored
MIN_ROWS_UTILITY = 20       # real test rows a group needs before its utility is scored
ERASED_SHARE = 0.01         # a group this common in real data must appear in the synthetic data


def parse_spec(items) -> list[dict]:
    """['sex', 'age:5'] or [{'column': 'age', 'bins': 5}] -> [{'column', 'bins'}]."""
    out = []
    for it in items or []:
        if isinstance(it, dict):
            out.append({"column": it["column"], "bins": int(it.get("bins", 4))})
        else:
            col, _, b = str(it).partition(":")
            out.append({"column": col, "bins": int(b) if b else 4})
    return out


def group_labels(real: pd.Series, synth: pd.Series, bins: int = 4) -> tuple[pd.Series, pd.Series]:
    """Group label per row. Numeric columns with many values are banded at real quantiles."""
    if pd.api.types.is_numeric_dtype(real) and not pd.api.types.is_bool_dtype(real) and real.nunique() > max(bins, 10):
        edges = np.unique(np.quantile(real.dropna(), np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        names = [f"<{edges[1]:g}"] + [f"{a:g}-{b:g}" for a, b in zip(edges[1:-2], edges[2:-1])] + [f">={edges[-2]:g}"]
        cut = lambda x: pd.cut(pd.to_numeric(x, errors="coerce"), edges, labels=names, right=False)  # noqa: E731
        return (cut(real).astype(object).where(real.notna(), "__missing__"),
                cut(synth).astype(object).where(pd.to_numeric(synth, errors="coerce").notna(), "__missing__"))
    return M._to_cat(real), M._to_cat(synth)


def _fidelity(r, s, kinds) -> float | None:
    cs, pt = M.column_shapes(r, s, kinds)["score"], M.pair_trends(r, s, kinds)["score"]
    vals = [v for v in (cs, pt) if v is not None]
    return float(np.mean(vals)) if vals else None


def subgroup_report(real: pd.DataFrame, synth: pd.DataFrame, spec: dict, exclude=(),
                    utility_cfg: dict | None = None, seed: int = 0) -> dict | None:
    col = spec["column"]
    if col not in real.columns or col not in synth.columns:
        return None
    r, s, kinds = M.prepare(real, synth, exclude)
    gr, gs = group_labels(real[col].reset_index(drop=True), synth[col].reset_index(drop=True), spec.get("bins", 4))
    inner = {c: k for c, k in kinds.items() if c != col}   # the group column is constant inside a group

    share_r, share_s = gr.value_counts(normalize=True), gs.value_counts(normalize=True)
    representation = 1 - M._tvd(share_r, share_s)
    groups, erased = {}, []
    for g in share_r.index:
        mr, ms = (gr == g).to_numpy(), (gs == g).to_numpy()
        row = {"real_rows": int(mr.sum()), "synthetic_rows": int(ms.sum()),
               "real_share": float(share_r.get(g, 0.0)), "synthetic_share": float(share_s.get(g, 0.0))}
        if row["real_share"] >= ERASED_SHARE and row["synthetic_rows"] == 0:
            erased.append(str(g))
        if mr.sum() >= MIN_ROWS_FIDELITY and ms.sum() >= MIN_ROWS_FIDELITY and inner:
            row["fidelity"] = _fidelity(r[mr].reset_index(drop=True), s[ms].reset_index(drop=True), inner)
        groups[str(g)] = row
    novel = [str(g) for g in share_s.index if g not in share_r.index]

    out = {"column": col, "groups": groups, "representation": float(representation),
           "erased_groups": erased, "novel_groups": novel}
    fid = {g: v["fidelity"] for g, v in groups.items() if v.get("fidelity") is not None}
    overall = _fidelity(r, s, inner) if inner else None
    if fid:
        worst = min(fid, key=fid.get)
        out.update({"fidelity_overall": overall, "fidelity_worst_group": worst, "fidelity_worst": fid[worst],
                    "fidelity_gap": float(max(fid.values()) - fid[worst])})
    if erased:
        out["fidelity_worst"] = 0.0           # an erased group has no fidelity at all
        out["fidelity_worst_group"] = erased[0]

    if utility_cfg and utility_cfg.get("target") != col:
        fit = M.tstr_models(r, s, kinds, utility_cfg, seed)
        if fit and "note" not in fit:
            te = fit["test"]
            g_te = gr.iloc[te.index]
            per = {}
            for g in groups:
                rows = te[(g_te == g).to_numpy()]
                if len(rows) >= MIN_ROWS_UTILITY:
                    sc = M.tstr_scores(fit, rows, fixed_metric=True)
                    if sc:
                        per[g] = sc
                        groups[g]["utility"] = sc
            if len(per) >= 2:
                real_vals = {g: v["real"] for g, v in per.items()}
                syn_vals = {g: v["synth"] for g, v in per.items()}
                gap_r = max(real_vals.values()) - min(real_vals.values())
                gap_s = max(syn_vals.values()) - min(syn_vals.values())
                ratios = {g: (float(np.clip(v["synth"] / v["real"], 0, 1)) if v["real"] > 0.05 else None)
                          for g, v in per.items()}
                rated = {g: x for g, x in ratios.items() if x is not None}
                out["utility"] = {
                    "metric": next(iter(per.values()))["metric"],
                    "gap_train_real": float(gap_r), "gap_train_synthetic": float(gap_s),
                    "gap_added_by_synthetic": float(max(0.0, gap_s - gap_r)),
                    "worst_group": min(rated, key=rated.get) if rated else None,
                    "worst_ratio": min(rated.values()) if rated else None,
                }

    parts = [out["representation"]]
    if out.get("fidelity_worst") is not None and overall:
        parts.append(min(1.0, out["fidelity_worst"] / overall))    # worst group relative to the average
    if (out.get("utility") or {}).get("worst_ratio") is not None:
        parts.append(out["utility"]["worst_ratio"])
    out["score"] = float(min(parts))
    return out
