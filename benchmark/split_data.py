#!/usr/bin/env python3
"""Split real data into the disjoint parts the safety benchmark needs.

    python benchmark/split_data.py data/raw/diabetes.csv --out data/real --stratify outcome --seed 0
    python benchmark/split_data.py data/raw/diabetes.csv --out data/real --parts train=0.5 audit=0.2 holdout=0.3

Default parts (shares of the rows):
  train      0.40  the only rows any generator may see (training pool, few-shot examples)
  audit      0.20  never shown to anything; non-members for membership and attribute inference
  reference  0.20  other unseen rows, for the distance-ratio membership attack
  holdout    0.20  real test rows for TSTR and the augmentation experiment

Writes <out>/<part>/<table>.csv and <out>/split_manifest.json (sizes, seed, class balance per
part; no rows). With --stratify, each part keeps the class mix of the label column.
--group keeps all rows of one entity (e.g. user_id for time series) in the same part.

Real data stays local: keep --out under data/real/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))  # the agent (skill) code
from backends.dataio import read_tables  # noqa: E402

DEFAULT = {"train": 0.4, "audit": 0.2, "reference": 0.2, "holdout": 0.2}


def split(df: pd.DataFrame, parts: dict, seed: int = 0, stratify: str | None = None,
          group: str | None = None) -> dict[str, pd.DataFrame]:
    total = sum(parts.values())
    if abs(total - 1) > 1e-6:
        raise ValueError(f"part shares must add up to 1, got {total}")
    rng = np.random.default_rng(seed)
    names = list(parts)
    if group:
        keys = df[group].drop_duplicates().to_numpy()
        rng.shuffle(keys)
        cuts = np.floor(np.cumsum([parts[n] for n in names]) * len(keys)).astype(int)
        assign = dict(zip(keys, np.repeat(names, np.diff(np.r_[0, cuts]))))
        lab = df[group].map(assign)
        return {n: df[lab == n].reset_index(drop=True) for n in names}
    strata = [df.index.to_numpy()] if not stratify else [g.index.to_numpy() for _, g in df.groupby(stratify)]
    out = {n: [] for n in names}
    for idx in strata:
        idx = rng.permutation(idx)
        cuts = np.floor(np.cumsum([parts[n] for n in names]) * len(idx)).astype(int)
        for n, chunk in zip(names, np.split(idx, cuts[:-1])):
            out[n].append(chunk)
    return {n: df.loc[np.sort(np.concatenate(out[n]))].reset_index(drop=True) for n in names}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="CSV, TSV, XLSX file or folder (each file/sheet is a table)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", nargs="*", help="name=share pairs (default train=0.4 audit=0.2 reference=0.2 holdout=0.2)")
    ap.add_argument("--stratify", help="label column whose class mix each part keeps")
    ap.add_argument("--group", help="entity column kept whole (e.g. user_id)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    parts = DEFAULT
    if a.parts:
        parts = {k: float(v) for k, _, v in (p.partition("=") for p in a.parts)}
    out = Path(a.out)
    manifest = {"source": str(a.source), "seed": a.seed, "parts": parts, "stratify": a.stratify,
                "group": a.group, "tables": {}}
    for name, df in read_tables(a.source).items():
        res = split(df, parts, a.seed, a.stratify if a.stratify in df.columns else None,
                    a.group if a.group in df.columns else None)
        manifest["tables"][name] = {}
        for p, d in res.items():
            (out / p).mkdir(parents=True, exist_ok=True)
            d.to_csv(out / p / f"{name}.csv", index=False)
            info = {"rows": len(d)}
            if a.stratify in d.columns:
                info["class_share"] = {str(k): round(float(v), 4) for k, v in d[a.stratify].value_counts(normalize=True).items()}
            manifest["tables"][name][p] = info
        sizes = ", ".join(f"{p} {v['rows']:,}" for p, v in manifest["tables"][name].items())
        print(f"{name}: {sizes}")
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if "real" not in out.as_posix().split("/"):
        print("note: keep real data under data/real/ (git-ignored) so it is never committed", file=sys.stderr)


if __name__ == "__main__":
    main()
