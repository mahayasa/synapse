#!/usr/bin/env python3
"""Augmentation experiment: real training rows + synthetic rows, tested on real holdout rows.

    python benchmark/augment.py --train data/real/train/patients.csv --holdout data/real/holdout/patients.csv \
        --synthetic claude=out/claude_run ctgan=out/ctgan_run --target outcome \
        --subgroups sex age:4 --out results/augmentation

--synthetic takes label=folder-or-file pairs; a folder must hold a CSV named like the train file.
SMOTE (built from the same real rows) is always added as a baseline unless --no-smote.

Writes augmentation_long.csv (every fit), augmentation_summary.csv (mean over seeds, paired
gain over real-only) and augmentation_report.md into --out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))  # the agent (skill) code
from harness.augmentation import MODELS, run_augmentation, summarize, to_markdown  # noqa: E402


def _read(path: str, table: str) -> pd.DataFrame:
    p = Path(path)
    if p.is_dir():
        p = p / f"{table}.csv"
    if not p.exists():
        sys.exit(f"not found: {p}")
    return pd.read_csv(p)


def _mix(v: str):
    return v if v == "balance" else float(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="real training rows (CSV); a generator may have seen them")
    ap.add_argument("--holdout", required=True, help="real rows no generator saw; every model is tested here")
    ap.add_argument("--synthetic", nargs="*", default=[], help="label=folder-or-file pairs")
    ap.add_argument("--target", required=True)
    ap.add_argument("--task", choices=["classification", "regression"])
    ap.add_argument("--fractions", nargs="*", type=float, default=[0.05, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--mixes", nargs="*", type=_mix, default=[0.5, 1.0, 2.0, "balance"],
                    help="ratios of synthetic to real rows, and/or 'balance'")
    ap.add_argument("--models", nargs="*", choices=MODELS, default=["logreg", "hgb"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--subgroups", nargs="*", default=[], help="e.g. sex age:4")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--no-smote", action="store_true")
    ap.add_argument("--out", default="out/augmentation")
    a = ap.parse_args()

    table = Path(a.train).stem
    train, holdout = _read(a.train, table), _read(a.holdout, table)
    syn = {}
    for item in a.synthetic:
        label, sep, path = item.partition("=")
        if not sep:
            sys.exit(f"--synthetic needs label=path, got {item!r}")
        syn[label] = _read(path, table)
    long = run_augmentation(train, holdout, syn, a.target, a.task, a.fractions, a.mixes, a.models,
                            tuple(range(a.seeds)), not a.no_smote, a.subgroups, a.exclude)
    summ = summarize(long)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "augmentation_long.csv", index=False)
    summ.to_csv(out / "augmentation_summary.csv", index=False)
    metrics = [m for m in ("auroc", "auprc", "ece", "brier", "macro_f1", "r2") if m in set(summ.get("metric", []))]
    parts = [f"# Augmentation experiment: target `{a.target}`", "",
             f"Real training rows: {len(train):,}; holdout rows: {len(holdout):,}; seeds: {a.seeds}; "
             f"models: {', '.join(a.models)}; sources: {', '.join(list(syn) + ([] if a.no_smote else ['smote']))}.", ""]
    parts += [to_markdown(summ, m) + "\n" for m in metrics]
    overall = list(parts)
    groups = sorted(g for g in set(summ.get("group", [])) if g != "all")
    if groups and metrics:
        parts += ["## Per subgroup", ""] + [to_markdown(summ, metrics[0], g) + "\n" for g in groups]
    parts += ["Gain is paired: each setting minus real-only at the same real fraction, model, seed and group. "
              "See augmentation_summary.csv for the share of seeds where a setting helped."]
    (out / "augmentation_report.md").write_text("\n".join(parts), encoding="utf-8")
    print("\n".join(overall))
    if groups:
        print(f"Per-subgroup tables ({len(groups)} groups) are in augmentation_report.md.")
    print(f"\nWrote {out}/augmentation_long.csv, augmentation_summary.csv, augmentation_report.md")


if __name__ == "__main__":
    main()
