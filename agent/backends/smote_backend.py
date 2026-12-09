"""SMOTE baseline: the standard augmentation method that every generator should beat.

SMOTE (Chawla et al., 2002) makes a new row by picking a real row and one of its k nearest
real neighbours of the same class, then interpolating between them. This implementation
handles mixed tables (SMOTE-NC style): numeric columns are interpolated, categorical columns
take the value of the base row or the neighbour at random. Integer columns stay integers.

Two uses:
  backend `smote`      writes a synthetic table like any other backend (needs real data).
  smote(df, target...) a function the augmentation runner uses as a baseline arm.

Every SMOTE row sits on a line between two real rows, so it leaks more than a generative
model: expect weak leakage scores. That is the point of having it as a baseline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import Backend, ConfigError
from .dataio import read_tables


def _is_num(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _decimals(s: pd.Series, cap: int = 6) -> int:
    """Decimal places the real column uses (so 23.7 stays one decimal)."""
    v = s.dropna().astype(float).head(500)
    for d in range(cap + 1):
        if np.allclose(v, v.round(d)):
            return d
    return cap


def _encode(df: pd.DataFrame, num: list[str]) -> np.ndarray:
    x = df[num].astype(float)
    sd = x.std().replace(0, 1).fillna(1)
    return ((x - x.mean()) / sd).fillna(0).to_numpy()


def smote(df: pd.DataFrame, target: str | None, n: int | dict, k: int = 5, seed: int = 0,
          exclude=()) -> pd.DataFrame:
    """Return n synthetic rows.

    n: total rows (split across classes in the real proportions), or {class: rows} to choose,
       e.g. only minority rows for balancing. With target=None the whole table is one class.
    exclude: columns copied from the base row without change (e.g. identifiers are dropped instead).
    """
    rng = np.random.default_rng(seed)
    df = df.reset_index(drop=True)
    cols = [c for c in df.columns if c not in exclude]
    num = [c for c in cols if _is_num(df[c]) and c != target]
    if target is None:
        groups = {None: df.index.to_numpy()}
        want = {None: int(n)} if not isinstance(n, dict) else n
    else:
        groups = {cls: idx.to_numpy() for cls, idx in df.groupby(target).groups.items()}
        if isinstance(n, dict):
            want = {c: int(v) for c, v in n.items()}
        else:
            share = df[target].value_counts(normalize=True)
            want = dict(zip(share.index, np.round(share.to_numpy() * int(n)).astype(int)))
    X = _encode(df, num) if num else np.zeros((len(df), 1))
    dec = {c: _decimals(df[c]) for c in num}
    out = []
    from sklearn.neighbors import NearestNeighbors
    for cls, m in want.items():
        idx = groups.get(cls)
        if idx is None or m <= 0 or len(idx) == 0:
            continue
        kk = min(k, len(idx) - 1)
        base = rng.choice(idx, m)
        if kk < 1:                                      # one row in the class: copies are all we can do
            out.append(df.loc[base, cols].reset_index(drop=True))
            continue
        nb = NearestNeighbors(n_neighbors=kk + 1).fit(X[idx]).kneighbors(X[base])[1][:, 1:]
        partner = idx[nb[np.arange(m), rng.integers(0, kk, m)]]
        a, b = df.loc[base, cols].reset_index(drop=True), df.loc[partner, cols].reset_index(drop=True)
        gap = rng.random(m)
        new = a.copy()
        for c in cols:
            if c in num:
                v = (a[c].astype(float) + gap * (b[c].astype(float) - a[c].astype(float))).round(dec[c])
                new[c] = v.astype(df[c].dtype) if pd.api.types.is_integer_dtype(df[c]) and v.notna().all() else v
            elif c != target:
                new[c] = np.where(rng.random(m) < 0.5, a[c], b[c])
        out.append(new)
    if not out:
        return df.iloc[:0][cols]
    res = pd.concat(out, ignore_index=True)
    return res.sample(frac=1, random_state=seed).reset_index(drop=True)


class SMOTEBackend(Backend):
    """Config: real_data (folder or file), target (optional class column per table or one name),
    rows (per table, default = real size), k (default 5), id columns are renumbered."""

    name = "smote"

    def label(self):
        return f"smote_k{self.cfg.get('k', 5)}_seed{self.cfg.get('seed', 42)}"

    def generate(self, out_dir: Path) -> dict:
        real = self.cfg.get("real_data")
        if not real:
            raise ConfigError("smote needs `real_data`: SMOTE interpolates between real rows")
        tables = read_tables(real)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = self.cfg.get("target")
        seed, k = int(self.cfg.get("seed", 42)), int(self.cfg.get("k", 5))
        made = {}
        for name, df in tables.items():
            t = target.get(name) if isinstance(target, dict) else target
            t = t if t in df.columns else None
            ids = [c for c in df.columns if c.lower() == "id" or c.lower().endswith("_id")]
            n = int(self.cfg.get("rows") or len(df))
            syn = smote(df.drop(columns=ids), t, n, k=k, seed=seed)
            for c in ids:                                   # fresh identifiers, never real ones
                syn.insert(0, c, [f"S{i + 1:06d}" for i in range(len(syn))])
            syn.to_csv(out_dir / f"{name}.csv", index=False)
            made[name] = len(syn)
        return {"tables": made, "k": k, "note": "SMOTE rows interpolate real rows; expect weak leakage scores"}
