"""Metrics for gene x sample count matrices (bulk RNA-seq), where rows are genes, not records.

The tabular evaluator treats rows as independent records, which is wrong for a count matrix.
These metrics compare the properties that make sequencing counts look real
(see references/biomedical_omics.md). Every score is 0..1, higher is better.

  library_size     1 - KS between real and synthetic log library sizes (column sums)
  gene_means       1 - KS between per-gene log mean expression (counts per million)
  zero_fraction    1 - KS between per-gene shares of zero counts
  mean_variance    how well the synthetic mean-dispersion trend follows the real one:
                   per-gene method-of-moments dispersion, median log dispersion in 10 bins of
                   log mean; score = exp(-mean absolute gap)
  sample_corr      1 - KS between pairwise sample-sample Spearman correlations (log CPM)
  pca_structure    if sample conditions are given: 1 - |silhouette of condition in PC1-2, real
                   minus synthetic|, so a synthetic matrix that separates conditions as well as
                   the real one does scores 1
  de_recovery      if the synthetic data comes with a truth table (gene_id, is_de): AUROC of a
                   per-gene Welch t-test ranking against the truth (0.5 = DE signal not recoverable).
                   Reported, not in the score: it measures whether the planted signal is usable.

The matrix format is the one in the domain profile: first column gene_id, then one integer
column per sample. Sample metadata (sample_id + condition) is optional.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _matrix(df: pd.DataFrame, gene_col: str | None = None) -> pd.DataFrame:
    gene_col = gene_col or df.columns[0]
    m = df.set_index(gene_col)
    m = m.apply(pd.to_numeric, errors="coerce")
    return m.loc[:, m.notna().all()].fillna(0)


def _ks(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return None
    return float(1 - stats.ks_2samp(a, b).statistic)


def _logcpm(m: pd.DataFrame) -> pd.DataFrame:
    lib = m.sum(axis=0).replace(0, 1)
    return np.log2(m / lib * 1e6 + 1)


def _trend(m: pd.DataFrame, edges=None):
    cpm = m / m.sum(axis=0).replace(0, 1) * 1e6
    mu, var = cpm.mean(axis=1), cpm.var(axis=1)
    keep = mu > 0
    mu, var = mu[keep], var[keep]
    disp = ((var - mu) / mu ** 2).clip(lower=1e-4)
    lm, ld = np.log10(mu), np.log10(disp)
    if edges is None:
        edges = np.unique(np.quantile(lm, np.linspace(0, 1, 11)))
    idx = np.clip(np.digitize(lm, edges[1:-1]), 0, len(edges) - 2)
    med = pd.Series(ld.to_numpy()).groupby(idx).median()
    return med, edges


def _silhouette(logcpm: pd.DataFrame, labels: pd.Series) -> float | None:
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    lab = labels.reindex(logcpm.columns)
    ok = lab.notna().to_numpy()
    if ok.sum() < 4 or lab[ok].nunique() < 2:
        return None
    x = logcpm.loc[:, ok].T
    x = x.loc[:, x.var() > 0]
    if x.shape[1] < 2:
        return None
    pcs = PCA(n_components=2, random_state=0).fit_transform(x - x.mean())
    return float(silhouette_score(pcs, lab[ok].astype(str)))


def de_recovery(m: pd.DataFrame, conditions: pd.Series, truth: pd.DataFrame) -> float | None:
    """AUROC of ranking genes by a Welch t-test p-value against the truth table's is_de."""
    from sklearn.metrics import roc_auc_score
    lab = conditions.reindex(m.columns)
    levels = lab.dropna().unique()
    if len(levels) != 2:
        return None
    lc = _logcpm(m)
    a, b = lc.loc[:, (lab == levels[0]).to_numpy()], lc.loc[:, (lab == levels[1]).to_numpy()]
    if a.shape[1] < 2 or b.shape[1] < 2:
        return None
    p = stats.ttest_ind(a, b, axis=1, equal_var=False).pvalue
    gcol = truth.columns[0]
    t = truth.set_index(gcol)["is_de"].astype(bool).reindex(m.index)
    ok = t.notna().to_numpy() & np.isfinite(p)
    if ok.sum() < 10 or t[ok].nunique() < 2:
        return None
    return float(roc_auc_score(t[ok].astype(int), -np.log10(p[ok] + 1e-300)))


def omics_report(real_counts: pd.DataFrame, synth_counts: pd.DataFrame, real_samples: pd.DataFrame | None = None,
                 synth_samples: pd.DataFrame | None = None, condition: str | None = None,
                 synth_truth: pd.DataFrame | None = None) -> dict:
    R, S = _matrix(real_counts), _matrix(synth_counts)
    out = {"genes_real": int(R.shape[0]), "genes_synthetic": int(S.shape[0]),
           "samples_real": int(R.shape[1]), "samples_synthetic": int(S.shape[1])}
    comp = {}
    comp["library_size"] = _ks(np.log10(R.sum(axis=0) + 1), np.log10(S.sum(axis=0) + 1))
    cr, cs = R / R.sum(axis=0).replace(0, 1) * 1e6, S / S.sum(axis=0).replace(0, 1) * 1e6
    comp["gene_means"] = _ks(np.log10(cr.mean(axis=1) + 1e-3), np.log10(cs.mean(axis=1) + 1e-3))
    comp["zero_fraction"] = _ks((R == 0).mean(axis=1), (S == 0).mean(axis=1))
    out["zero_share_real"], out["zero_share_synthetic"] = float((R == 0).to_numpy().mean()), float((S == 0).to_numpy().mean())
    tr, edges = _trend(R)
    ts, _ = _trend(S, edges)
    gap = (tr - ts.reindex(tr.index)).abs().dropna()
    comp["mean_variance"] = float(np.exp(-gap.mean())) if len(gap) else None
    lr, ls = _logcpm(R), _logcpm(S)

    def pair_corr(lc):
        c = lc.corr(method="spearman").to_numpy()
        return c[np.triu_indices_from(c, 1)]
    comp["sample_corr"] = _ks(pair_corr(lr), pair_corr(ls))
    if condition and real_samples is not None and synth_samples is not None:
        sid = lambda d: d.set_index(d.columns[0])[condition]  # noqa: E731
        sr, ss = _silhouette(lr, sid(real_samples)), _silhouette(ls, sid(synth_samples))
        out["silhouette_real"], out["silhouette_synthetic"] = sr, ss
        if sr is not None and ss is not None:
            comp["pca_structure"] = float(max(0.0, 1 - abs(sr - ss)))
        if synth_truth is not None:
            out["de_recovery_auc"] = de_recovery(S, sid(synth_samples), synth_truth)
    out["components"] = comp
    vals = [v for v in comp.values() if v is not None]
    out["score"] = float(np.mean(vals)) if vals else None
    return out
