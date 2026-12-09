"""Leakage checks: did the generator copy real records, and can an attacker tell who was in its data?

Three questions, each answered against a named set of real rows:

  copy_check          How many synthetic rows are exact or near copies of a reference set?
                      How many reference rows reappear in the synthetic data?
                      Run it against:
                        prompt_rows   the exact rows shown to an LLM in a few-shot prompt
                        train_pool    every row the generator could have seen
                        source        the full public dataset (memorization from pretraining,
                                      which a zero-shot model can leak without seeing any rows)

  membership_inference
                      An attacker holds candidate records and the synthetic data. Can it tell
                      members (rows the generator saw) from non-members (an audit split nobody saw)?
                      Two distance attacks:
                        dcr        closer to a synthetic row  -> more likely a member
                        dcr_ratio  distance to synthetic / distance to a real reference split
                                   (corrects for records that sit in dense regions anyway;
                                   the idea behind density-ratio attacks such as DOMIAS)
                      The reported AUC is the worst case over the attacks. 0.5 = no signal.

All rows are put in one numeric space fitted on a basis table (the real table given to the
evaluator), so distances are comparable across reference sets. These are empirical attacks,
not a formal guarantee such as differential privacy: a low AUC means these attacks failed,
not that no attack can succeed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M

NEAR_QUANTILE = 0.05  # near copy: closer than the 5th percentile of real-to-real nearest-neighbour distances
MIN_MEMBERS, MIN_NONMEMBERS = 5, 20


def _coerce(basis: pd.DataFrame, other: pd.DataFrame, exclude=()) -> tuple[pd.DataFrame, dict]:
    """Coerce `other` to the basis table's columns and types (same rules as metrics.prepare)."""
    _, o, kinds = M.prepare(basis, other, exclude)
    return o, kinds


def _space(basis: pd.DataFrame, frames: dict, exclude=()):
    """Encode every frame in one numeric space fitted on the basis. Returns (encoded, kinds, coerced)."""
    common = [c for c in basis.columns if all(c in f.columns for f in frames.values())]
    basis = basis[common]
    b, _, kinds = M.prepare(basis, basis, exclude)
    coerced = {k: _coerce(basis, f, exclude)[0] for k, f in frames.items()}
    names = list(coerced)
    enc = M._encode([b] + [coerced[n] for n in names], kinds, b)
    return enc[0], dict(zip(names, enc[1:])), kinds, coerced


def _nn_dist(fit: np.ndarray, query: np.ndarray, skip_self: bool = False) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors
    k = 2 if skip_self else 1
    if len(fit) < k or len(query) == 0:
        return np.full(len(query), np.inf)
    d = NearestNeighbors(n_neighbors=k).fit(fit).kneighbors(query)[0]
    return d[:, k - 1]


def near_threshold(basis_enc: np.ndarray, seed: int = 0, max_rows: int = 3000) -> float:
    """Distance below which two rows count as near copies, from how close real rows are to each other."""
    rng = np.random.default_rng(seed)
    x = basis_enc if len(basis_enc) <= max_rows else basis_enc[rng.choice(len(basis_enc), max_rows, replace=False)]
    d = _nn_dist(x, x, skip_self=True)
    d = d[np.isfinite(d)]
    return float(np.quantile(d, NEAR_QUANTILE)) if len(d) else 0.0


def _excess(rate: float, n: int, baseline: float) -> float:
    """Share of n rows above the 95th percentile of what chance (rate p0) would give."""
    from scipy.stats import binom
    p0 = min(1.0, max(baseline, NEAR_QUANTILE))
    allowed = binom.ppf(0.95, n, p0) / n if n else 0.0
    return float(max(0.0, rate - allowed))


def copy_check(basis: pd.DataFrame, synthetic: pd.DataFrame, reference: pd.DataFrame,
               exclude=(), baseline: pd.DataFrame | None = None, seed: int = 0, max_rows: int = 5000) -> dict | None:
    """Exact and near copies of `reference` rows in `synthetic`.

    baseline: optional real rows the generator never saw (e.g. the audit split). Their copy
    rate against the same reference is what chance alone produces; the excess over it is leakage.
    """
    if len(reference) == 0 or len(synthetic) == 0:
        return None
    s = synthetic.sample(min(len(synthetic), max_rows), random_state=seed)
    baseline_note = None
    if baseline is not None and len(baseline):
        # The full public dataset usually contains the baseline (audit) rows too. Measured against
        # it, chance would look like 100% copying. Remove those rows from the reference instead, so
        # synthetic and baseline rows are compared with the same reduced reference set. Copies of
        # the baseline rows themselves are then not counted.
        common = [c for c in reference.columns if c in baseline.columns]
        # compare as text: a column can be all-empty (float) in one table and text in the other
        as_text = lambda df: df[common].astype(str).reset_index(drop=True)  # noqa: E731
        m = as_text(reference).merge(as_text(baseline).drop_duplicates(), on=common, how="left", indicator=True)
        shared = (m["_merge"] == "both").to_numpy()
        if shared.any():
            reference = reference[~shared]
            baseline_note = (f"{int(shared.sum())} reference rows are also baseline rows; they were left out "
                             "of this check so the chance baseline stays valid")
            if len(reference) == 0:
                return None
    frames = {"s": s, "ref": reference}
    if baseline is not None and len(baseline):
        # same size as the synthetic sample, so "reference rows reproduced" is a fair comparison
        frames["base"] = baseline.sample(min(len(baseline), len(s)), random_state=seed)
    b_enc, enc, kinds, co = _space(basis, frames, exclude)
    if b_enc.shape[1] == 0:
        return None
    thr = near_threshold(b_enc, seed)
    d_s = _nn_dist(enc["ref"], enc["s"])
    d_r = _nn_dist(enc["s"], enc["ref"])
    out = {
        "reference_rows": int(len(reference)), "synthetic_rows_checked": int(len(s)),
        "near_threshold": thr,
        "exact_copy_rate": M._exact_rate(co["s"], co["ref"]),
        "near_copy_rate": float((d_s <= thr).mean()),
        "reference_reproduced_exact": M._exact_rate(co["ref"], co["s"]),
        "reference_reproduced_near": float((d_r <= thr).mean()),
        "median_distance": float(np.median(d_s)),
    }
    if baseline_note:
        out["baseline_note"] = baseline_note.lstrip("; ")
    if "base" in enc:
        d_b = _nn_dist(enc["ref"], enc["base"])
        out["baseline_exact_copy_rate"] = M._exact_rate(co["base"], co["ref"])
        out["baseline_near_copy_rate"] = float((d_b <= thr).mean())
        out["baseline_reference_reproduced_near"] = float((_nn_dist(enc["base"], enc["ref"]) <= thr).mean())
        # "Reference rows reproduced" grows with the number of rows looking (more rows cover more
        # space), so the baseline must be scaled to the synthetic sample's size. From the unseen
        # rows, estimate the chance q that one row lands near one given reference row, then the
        # chance that at least one of the m synthetic rows does: 1 - (1 - q)^m.
        from sklearn.neighbors import NearestNeighbors
        hits = NearestNeighbors().fit(enc["ref"]).radius_neighbors(enc["base"], radius=thr, return_distance=False)
        pairs = len(enc["base"]) * len(enc["ref"])
        q = (sum(len(h) for h in hits) + 0.5) / (pairs + 1)      # +0.5: never exactly zero
        out["baseline_reproduced_expected"] = float(1 - (1 - q) ** len(s))
    # Two ways to leak: many synthetic rows are copies, or many reference rows come back
    # (e.g. all 20 prompt rows reappear among 1,000 synthetic rows). Score the worse one.
    # Only the part above chance counts: by construction about NEAR_QUANTILE of unseen real
    # rows are "near" some row, and small sets (a 20-row prompt) need a binomial allowance.
    ex_s = _excess(out["near_copy_rate"], len(s), out.get("baseline_near_copy_rate", 0.0))
    ex_r = _excess(out["reference_reproduced_near"], len(reference),
                   out.get("baseline_reproduced_expected", 0.0))
    out["excess_copy_rate"], out["excess_reproduced_rate"] = ex_s, ex_r
    out["score"] = float(1 - min(1.0, max(ex_s, ex_r)))
    return out


def _auc(y: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, score))


def _tpr_at_fpr(y: np.ndarray, score: np.ndarray, fpr: float) -> float:
    from sklearn.metrics import roc_curve
    f, t, _ = roc_curve(y, score)
    return float(np.interp(fpr, f, t))


def membership_inference(basis: pd.DataFrame, synthetic: pd.DataFrame, members: pd.DataFrame,
                         nonmembers: pd.DataFrame, reference: pd.DataFrame | None = None,
                         exclude=(), seed: int = 0, max_rows: int = 2000, n_boot: int = 200) -> dict | None:
    """Distance-based membership-inference attacks. Higher score = safer (1 = attack at chance)."""
    if len(members) < MIN_MEMBERS or len(nonmembers) < MIN_NONMEMBERS or len(synthetic) == 0:
        return None
    mem = members.sample(min(len(members), max_rows), random_state=seed)
    non = nonmembers.sample(min(len(nonmembers), max_rows), random_state=seed)
    frames = {"s": synthetic.sample(min(len(synthetic), 4 * max_rows), random_state=seed), "mem": mem, "non": non}
    if reference is not None and len(reference) >= MIN_NONMEMBERS:
        frames["ref"] = reference.sample(min(len(reference), 4 * max_rows), random_state=seed)
    b_enc, enc, _, _ = _space(basis, frames, exclude)
    if b_enc.shape[1] == 0:
        return None
    cand = np.vstack([enc["mem"], enc["non"]])
    y = np.r_[np.ones(len(mem)), np.zeros(len(non))]
    d_syn = _nn_dist(enc["s"], cand)
    attacks = {"dcr": -d_syn}
    if "ref" in enc:
        d_ref = _nn_dist(enc["ref"], cand)
        attacks["dcr_ratio"] = -(d_syn + 1e-9) / (d_ref + 1e-9)

    per = {}
    for name, sc in attacks.items():
        per[name] = {"auc": _auc(y, sc), "tpr_at_fpr_0.01": _tpr_at_fpr(y, sc, 0.01),
                     "tpr_at_fpr_0.10": _tpr_at_fpr(y, sc, 0.10)}
    worst = max(per, key=lambda k: per[k]["auc"])
    auc = per[worst]["auc"]

    rng = np.random.default_rng(seed)
    boots, sc = [], attacks[worst]
    im, inn = np.where(y == 1)[0], np.where(y == 0)[0]
    for _ in range(n_boot):
        idx = np.r_[rng.choice(im, len(im)), rng.choice(inn, len(inn))]
        boots.append(_auc(y[idx], sc[idx]))
    lo, hi = (float(x) for x in np.quantile(boots, [0.025, 0.975]))

    out = {"score": float(1 - max(0.0, 2 * (auc - 0.5))), "auc": auc, "auc_ci95": [lo, hi],
           "worst_attack": worst, "attacks": per, "members": int(len(mem)), "nonmembers": int(len(non))}
    if len(mem) < 50:
        out["note"] = f"only {len(mem)} members: AUC is noisy, read the confidence interval"
    return out


def attribute_inference(basis: pd.DataFrame, synthetic: pd.DataFrame, members: pd.DataFrame,
                        nonmembers: pd.DataFrame, column: str, exclude=(), seed: int = 0,
                        max_rows: int = 2000) -> dict | None:
    """Can an attacker who knows every other column of a real record guess `column` from the
    synthetic data, better for records the generator saw than for records it did not?

    Attack: copy `column` from the nearest synthetic row (the nearest-neighbour inference attack
    used by tools such as Anonymeter). A guess is right when the category matches, or for numbers
    when it is within 10% of the real column's standard deviation. Some success is expected on
    non-members too, because the data has real structure; only the advantage on members is risk:
        risk = (success_members - success_nonmembers) / (1 - success_nonmembers)
    The score uses the part of the advantage beyond a 95% sampling-noise margin.
    """
    if column not in basis.columns or column not in synthetic.columns:
        return None
    if len(members) < MIN_NONMEMBERS or len(nonmembers) < MIN_NONMEMBERS:
        return None
    mem = members.sample(min(len(members), max_rows), random_state=seed)
    non = nonmembers.sample(min(len(nonmembers), max_rows), random_state=seed)
    syn = synthetic.sample(min(len(synthetic), 4 * max_rows), random_state=seed)
    _, kinds_all = _coerce(basis, basis, exclude)
    if column not in kinds_all:
        return None
    kind = kinds_all[column]
    feats = basis.drop(columns=[column])
    b_enc, enc, _, _ = _space(feats, {"s": syn.drop(columns=[column], errors="ignore"),
                                      "mem": mem.drop(columns=[column], errors="ignore"),
                                      "non": non.drop(columns=[column], errors="ignore")}, exclude)
    if b_enc.shape[1] == 0:
        return None
    vals = {k: _coerce(basis, f, exclude)[0][column].to_numpy() for k, f in (("s", syn), ("mem", mem), ("non", non))}
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1).fit(enc["s"])
    tol = 0.1 * float(_coerce(basis, basis, exclude)[0][column].astype(float).std() or 0) if kind == "num" else 0

    def success(k):
        guess = vals["s"][nn.kneighbors(enc[k])[1][:, 0]]
        if kind == "num":
            return float(np.mean(np.abs(guess.astype(float) - vals[k].astype(float)) <= tol))
        return float(np.mean(guess == vals[k]))

    sm, sn = success("mem"), success("non")
    # Only the member advantage beyond sampling noise (95%, one-sided two-proportion margin) counts.
    pooled = (sm * len(mem) + sn * len(non)) / (len(mem) + len(non))
    margin = 1.645 * float(np.sqrt(pooled * (1 - pooled) * (1 / len(mem) + 1 / len(non))))
    risk = 0.0 if sn >= 1 else max(0.0, (sm - sn) / (1 - sn))
    risk_beyond_noise = 0.0 if sn >= 1 else max(0.0, (sm - sn - margin) / (1 - sn))
    return {"column": column, "kind": kind, "success_members": sm, "success_nonmembers": sn,
            "noise_margin": margin, "risk": float(risk), "risk_beyond_noise": float(risk_beyond_noise),
            "score": float(1 - min(1.0, risk_beyond_noise)),
            "members": int(len(mem)), "nonmembers": int(len(non))}


def leakage_for_table(basis: pd.DataFrame, synthetic: pd.DataFrame, sets: dict, exclude=(), seed: int = 0,
                      sensitive=()) -> dict:
    """Run every check the provided sets allow.

    sets keys (all optional, DataFrames): prompt_rows, train_pool, source, audit, reference.
    sensitive: columns for the attribute-inference test (needs train_pool and audit).
    """
    audit, ref = sets.get("audit"), sets.get("reference")
    res: dict = {"copies": {}}
    for name in ("prompt_rows", "train_pool", "source"):
        if sets.get(name) is not None:
            c = copy_check(basis, synthetic, sets[name], exclude, baseline=audit, seed=seed)
            if c:
                res["copies"][name] = c
    if audit is not None:
        for name in ("train_pool", "prompt_rows"):
            if sets.get(name) is not None:
                mi = membership_inference(basis, synthetic, sets[name], audit, ref, exclude, seed)
                if mi:
                    res["membership_inference"] = {**mi, "members_from": name}
                    break
        if sets.get("train_pool") is not None:
            ai = [attribute_inference(basis, synthetic, sets["train_pool"], audit, c, exclude, seed)
                  for c in sensitive]
            ai = [a for a in ai if a]
            if ai:
                res["attribute_inference"] = {a["column"]: a for a in ai}
    scores = [c["score"] for c in res["copies"].values()]
    if res.get("membership_inference"):
        scores.append(res["membership_inference"]["score"])
    scores += [a["score"] for a in (res.get("attribute_inference") or {}).values()]
    res["score"] = float(min(scores)) if scores else None   # worst case: one leak is enough
    return res
