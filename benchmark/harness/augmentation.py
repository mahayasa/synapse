"""Augmentation experiment: does adding synthetic rows to a small real training set help?

TSTR (train on synthetic only) asks whether synthetic data can replace real data. Augmentation
asks the practical question: with only a little real data, does adding synthetic rows make a
better model, and for whom? The grid:

  real fraction   share of the real training rows kept (stratified): 5%, 10%, 25%, 50%, 100%
  mix             none (real only) · ratio r (add r x as many synthetic rows as real rows)
                  · balance (add synthetic rows of the smaller classes until classes are equal)
  source          each synthetic folder given, plus SMOTE built from the same real rows
  model           logreg, hgb (gradient boosting), mlp
  seed            repeats with a different real subsample and model seed

Every model is tested on the same real holdout rows, never seen by any generator.

Metrics (binary target): AUROC, AUPRC, Brier score, expected calibration error (ECE, 10 bins),
overall and per subgroup. Multiclass: macro-F1 and accuracy. Regression: R2 and MAE.
The summary reports each setting's mean over seeds and its gain over real-only at the same
real fraction, model and seed (paired), with the share of seeds where it helped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from evaluation import metrics as M
from evaluation import subgroups as SG

MODELS = ("logreg", "hgb", "mlp")


# ---------------------------------------------------------------------------
# data handling
# ---------------------------------------------------------------------------
def _frames(train: pd.DataFrame, others: dict, exclude=()) -> tuple[pd.DataFrame, dict, dict]:
    """Coerce every frame to the real training table's columns and types."""
    r, _, kinds = M.prepare(train, train, exclude)
    return r, {k: M.prepare(train, f, exclude)[1] for k, f in others.items()}, kinds


def _subsample(df: pd.DataFrame, target: str, frac: float, task: str, seed: int) -> pd.DataFrame:
    if frac >= 1:
        return df.sample(frac=1, random_state=seed).reset_index(drop=True)
    if task == "regression":
        return df.sample(frac=frac, random_state=seed).reset_index(drop=True)
    parts = []
    for _, g in df.groupby(target):
        n = max(2, int(round(len(g) * frac)))           # keep every class, at least 2 rows
        parts.append(g.sample(min(n, len(g)), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def _mix(real: pd.DataFrame, pool: pd.DataFrame, target: str, mix, task: str, seed: int) -> pd.DataFrame | None:
    """Real rows plus synthetic rows from `pool` according to `mix` (None, a ratio, or 'balance')."""
    if mix is None or mix == 0:
        return real
    if mix == "balance":
        if task == "regression":
            return None
        counts = real[target].value_counts()
        add = []
        for cls, c in counts.items():
            need = int(counts.max() - c)
            cand = pool[pool[target] == cls]
            if need > 0:
                if len(cand) == 0:
                    return None                         # the generator never made this class
                add.append(cand.sample(need, replace=need > len(cand), random_state=seed))
        return pd.concat([real] + add, ignore_index=True) if add else real
    n = int(round(float(mix) * len(real)))
    if n == 0 or len(pool) == 0:
        return real
    return pd.concat([real, pool.sample(n, replace=n > len(pool), random_state=seed)], ignore_index=True)


# ---------------------------------------------------------------------------
# models and metrics
# ---------------------------------------------------------------------------
def _model(name: str, task: str, seed: int, num: list[str], cat: list[str]):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    reg = task == "regression"
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        est = (HistGradientBoostingRegressor if reg else HistGradientBoostingClassifier)(max_iter=200, random_state=seed)
    elif name == "logreg":
        from sklearn.linear_model import LogisticRegression, Ridge
        est = Ridge() if reg else LogisticRegression(max_iter=2000)
    elif name == "mlp":
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        est = (MLPRegressor if reg else MLPClassifier)(hidden_layer_sizes=(64, 32), max_iter=500,
                                                      early_stopping=True, random_state=seed)
    else:
        raise ValueError(f"unknown model {name!r}; choose from {MODELS}")
    num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat_pipe = make_pipeline(SimpleImputer(strategy="most_frequent"),
                             OneHotEncoder(handle_unknown="ignore", max_categories=30))
    pre = ColumnTransformer([("num", num_pipe, num), ("cat", cat_pipe, cat)])
    return make_pipeline(pre, est)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: weighted gap between predicted and observed rates per bin."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def _scores(task: str, y, pred, proba, pos) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                                 mean_absolute_error, r2_score, roc_auc_score)
    if task == "regression":
        return {"r2": float(r2_score(y, pred)), "mae": float(mean_absolute_error(y, pred))}
    if proba is not None and len(np.unique(y)) == 2:
        yb = (np.asarray(y) == pos).astype(int)
        return {"auroc": float(roc_auc_score(yb, proba)), "auprc": float(average_precision_score(yb, proba)),
                "brier": float(brier_score_loss(yb, proba)), "ece": ece(yb, proba)}
    return {"macro_f1": float(f1_score(y, pred, average="macro")), "accuracy": float(accuracy_score(y, pred))}


# ---------------------------------------------------------------------------
# the experiment
# ---------------------------------------------------------------------------
def run_augmentation(train: pd.DataFrame, holdout: pd.DataFrame, synthetic: dict, target: str,
                     task: str | None = None, fractions=(0.05, 0.1, 0.25, 0.5, 1.0),
                     mixes=(0.5, 1.0, 2.0, "balance"), models=("logreg", "hgb"), seeds=(0, 1, 2),
                     smote_baseline: bool = True, subgroups=(), exclude=(), min_group_rows: int = 30) -> pd.DataFrame:
    """Return a long table: one row per (fraction, source, mix, model, seed, group, metric).

    synthetic: {label: DataFrame}. group "all" is the whole holdout; subgroup rows use
    "column=level". SMOTE is built from the same real subsample each time.
    """
    from backends.smote_backend import smote
    tr, others, kinds = _frames(train, {"__holdout__": holdout, **synthetic}, exclude)
    ho = others.pop("__holdout__")
    if target not in kinds:
        raise ValueError(f"target {target!r} is not an evaluable column of the training table")
    task = task or ("regression" if kinds[target] == "num" else "classification")
    feats = [c for c in kinds if c != target]
    num = [c for c in feats if kinds[c] == "num"]
    cat = [c for c in feats if kinds[c] == "cat"]
    if task != "regression":
        classes = sorted(tr[target].dropna().unique())
        counts = tr[target].value_counts()
        pos = "1" if "1" in classes else ("True" if "True" in classes else counts.idxmin())
    else:
        pos = None
    # subgroup labels on the holdout, banded on the full real training data
    groups = {"all": np.ones(len(ho), dtype=bool)}
    for spec in SG.parse_spec(subgroups):
        col = spec["column"]
        if col in train.columns and col in holdout.columns:
            _, gh = SG.group_labels(train[col].reset_index(drop=True), holdout[col].reset_index(drop=True), spec["bins"])
            for lvl in sorted(set(gh)):
                m = (gh == lvl).to_numpy()
                if m.sum() >= min_group_rows:
                    groups[f"{col}={lvl}"] = m

    y_ho = ho[target].astype(float) if task == "regression" else ho[target].astype(str)
    rows = []

    def fit_score(data, frac, source, mix, model, seed):
        data = data.dropna(subset=[target])
        if task != "regression" and data[target].nunique() < 2:
            return
        est = _model(model, task, seed, num, cat)
        y = data[target].astype(float) if task == "regression" else data[target].astype(str)
        try:
            est.fit(data[feats], y)
        except Exception as e:  # noqa: BLE001 - a failed fit is a result, recorded as such
            rows.append({"fraction": frac, "source": source, "mix": str(mix), "model": model, "seed": seed,
                         "group": "all", "metric": "fit_error", "value": np.nan, "note": str(e)[:200]})
            return
        pred = est.predict(ho[feats])
        proba = None
        if task != "regression" and hasattr(est, "predict_proba") and len(est.classes_) == 2 and pos in est.classes_:
            proba = est.predict_proba(ho[feats])[:, list(est.classes_).index(pos)]
        for g, m in groups.items():
            yg = y_ho[m]
            if task != "regression" and len(np.unique(yg)) < 2 and proba is not None:
                continue
            sc = _scores(task, yg, pred[m], None if proba is None else proba[m], pos)
            for k, v in sc.items():
                rows.append({"fraction": frac, "source": source, "mix": str(mix), "model": model, "seed": seed,
                             "group": g, "metric": k, "value": v, "n_train": len(data),
                             "n_real": int(n_real), "n_test": int(m.sum())})

    for seed in seeds:
        for frac in fractions:
            real_sub = _subsample(tr, target, frac, task, seed)
            n_real = len(real_sub)
            pools = dict(others)
            if smote_baseline and task != "regression":
                n_bal = int(max(2.0 * n_real, (real_sub[target].value_counts().max() * real_sub[target].nunique())))
                pools["smote"] = smote(real_sub, target, n_bal, seed=seed)
            elif smote_baseline:
                pools["smote"] = smote(real_sub, None, int(2 * n_real), seed=seed)
            for model in models:
                fit_score(real_sub, frac, "real_only", "none", model, seed)
                for source, pool in pools.items():
                    for mix in mixes:
                        data = _mix(real_sub, pool, target, mix, task, seed)
                        if data is not None:
                            fit_score(data, frac, source, mix, model, seed)
    return pd.DataFrame(rows)


def summarize(long: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds per setting, and the paired gain over real-only (same fraction, model, seed, group)."""
    if long.empty:
        return long
    ok = long[long["metric"] != "fit_error"]
    base = ok[ok["source"] == "real_only"][["fraction", "model", "seed", "group", "metric", "value"]]
    base = base.rename(columns={"value": "real_only"})
    m = ok.merge(base, on=["fraction", "model", "seed", "group", "metric"], how="left")
    lower_better = m["metric"].isin(["brier", "ece", "mae"])
    m["gain"] = np.where(lower_better, m["real_only"] - m["value"], m["value"] - m["real_only"])
    keys = ["fraction", "source", "mix", "model", "group", "metric"]
    out = m.groupby(keys).agg(mean=("value", "mean"), sd=("value", "std"), real_only=("real_only", "mean"),
                              gain=("gain", "mean"), helped=("gain", lambda g: float((g > 0).mean())),
                              seeds=("seed", "nunique"), n_real=("n_real", "first")).reset_index()
    return out


def to_markdown(summary: pd.DataFrame, metric: str | None = None, group: str = "all") -> str:
    """Pivot of gains over real-only: one row per source and mix, one column per real fraction."""
    if summary.empty:
        return "No results."
    s = summary[(summary["group"] == group) & (summary["source"] != "real_only")]
    metric = metric or ("auroc" if "auroc" in set(s["metric"]) else s["metric"].iloc[0])
    s = s[s["metric"] == metric]
    lines = [f"### Gain in {metric} over real-only ({group}; mean over seeds and models; "
             f"{'lower is better, so gain = reduction' if metric in ('brier', 'ece', 'mae') else 'higher is better'})", ""]
    piv = s.groupby(["source", "mix", "fraction"])["gain"].mean().unstack("fraction")
    fr = list(piv.columns)
    lines += ["| Source | Mix | " + " | ".join(f"{f:g} real" for f in fr) + " |", "|---|---|" + "---|" * len(fr)]
    for (src, mix), row in piv.iterrows():
        lines.append(f"| {src} | {mix} | " + " | ".join("n/a" if pd.isna(v) else f"{v:+.3f}" for v in row) + " |")
    base = summary[(summary["group"] == group) & (summary["source"] == "real_only") & (summary["metric"] == metric)]
    if len(base):
        b = base.groupby("fraction")["mean"].mean()
        lines += ["", "Real-only " + metric + ": " + ", ".join(f"{f:g}: {v:.3f}" for f, v in b.items())]
    return "\n".join(lines)
