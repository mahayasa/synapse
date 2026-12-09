#!/usr/bin/env python3
"""Evaluate synthetic data against real data, or compare several runs.

    python agent/evaluate.py --real data/real --synthetic out/run_a out/run_b --labels claude ctgan
    python agent/evaluate.py --real data/real --synthetic out/run_a --utility orders:total:regression \
        --validation-config agent/configs/rules.yaml

Leakage checks (optional; each is a folder of CSVs named like the tables, or one file):
    python agent/evaluate.py --real data/real/train --synthetic out/run_a \
        --train-pool data/real/train --audit data/real/audit --reference data/real/reference \
        --source data/public/full --prompt-config agent/configs/anthropic_fewshot.yaml

Writes evaluation_report.json and evaluation_report.md into each synthetic folder.
Needs REAL data: realism can only be measured against it. Scores are 0-1, higher is better.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation import compare, evaluate_dataset, to_markdown  # noqa: E402
from run import load_config  # noqa: E402


def save(report: dict, out_dir: Path, title: str) -> None:
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out_dir / "evaluation_report.md").write_text(to_markdown(report, title), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, help="folder of real CSVs")
    ap.add_argument("--synthetic", nargs="+", required=True, help="one or more synthetic folders")
    ap.add_argument("--labels", nargs="*", help="names for the synthetic folders")
    ap.add_argument("--exclude", nargs="*", default=[], help="extra columns to ignore (ids ending _id are automatic)")
    ap.add_argument("--utility", help="table:target[:classification|regression] for the TSTR test")
    ap.add_argument("--validation-config", help="run config whose `validation` section defines integrity checks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subgroups", nargs="*", default=[],
                    help="columns to check per group, e.g. sex age:4 (numeric columns cut into N bands, default 4)")
    ap.add_argument("--clinical-rules", nargs="*", default=[],
                    help="rules files, optionally with :table, e.g. rules/health_ehr_flat.yaml:patients")
    ap.add_argument("--omics", help="counts[:samples:condition[:truth]] table names for a gene x sample matrix")
    ap.add_argument("--timeseries", nargs="*", default=[],
                    help="table:entity:time:col1,col2 (e.g. daily:user_id:date:steps,resting_hr)")
    lk = ap.add_argument_group("leakage checks")
    lk.add_argument("--train-pool", help="rows the generator could see (members for membership inference)")
    lk.add_argument("--audit", help="real rows no generator ever saw (non-members, and the chance baseline)")
    lk.add_argument("--reference", help="other unseen real rows, for the distance-ratio attack")
    lk.add_argument("--source", help="full public dataset, to catch copies memorized in pretraining")
    lk.add_argument("--sensitive", nargs="*", default=[],
                    help="columns an attacker might try to infer (attribute-inference test; needs --train-pool and --audit)")
    lk.add_argument("--prompt-rows", help="the exact rows shown in a few-shot prompt")
    lk.add_argument("--prompt-config", help="run config with few_shot mode 'rows': rebuild the prompt rows from it")
    a = ap.parse_args()

    cfg = {"exclude_columns": a.exclude, "seed": a.seed, "subgroups": a.subgroups,
           "clinical_rules": a.clinical_rules}
    if a.utility:
        p = a.utility.split(":")
        cfg["utility"] = {"table": p[0], "target": p[1], **({"task": p[2]} if len(p) > 2 else {})}
    leak = {k: getattr(a, k) for k in ("train_pool", "audit", "reference", "source", "prompt_rows") if getattr(a, k)}
    if a.prompt_config and not a.prompt_rows:
        from backends.fewshot import prompt_rows
        shown = prompt_rows(load_config(Path(a.prompt_config)))
        if not shown:
            sys.exit("--prompt-config has no few_shot block in mode 'rows'")
        leak["prompt_rows"] = shown
    if a.omics:
        p = a.omics.split(":")
        cfg["omics"] = {"counts": p[0], **({"samples": p[1]} if len(p) > 1 else {}),
                        **({"condition": p[2]} if len(p) > 2 else {}), **({"truth": p[3]} if len(p) > 3 else {})}
    if a.timeseries:
        cfg["timeseries"] = []
        for item in a.timeseries:
            p = item.split(":")
            if len(p) != 4:
                sys.exit(f"--timeseries needs table:entity:time:col1,col2, got {item!r}")
            cfg["timeseries"].append({"table": p[0], "entity": p[1], "time": p[2], "columns": p[3].split(",")})
    if a.sensitive:
        leak["sensitive"] = a.sensitive
    if leak:
        cfg["leakage"] = leak
    validation = load_config(Path(a.validation_config)).get("validation") if a.validation_config else None
    labels = a.labels or [Path(d).name for d in a.synthetic]
    if len(labels) != len(a.synthetic):
        sys.exit("--labels must match --synthetic in count")

    reports = {}
    for label, d in zip(labels, a.synthetic):
        reports[label] = evaluate_dataset(a.real, d, cfg, validation)
        save(reports[label], Path(d), f"Evaluation: {label}")
        if len(a.synthetic) == 1:
            print(to_markdown(reports[label], f"Evaluation: {label}"))
    if len(reports) > 1:
        print(compare(reports))


if __name__ == "__main__":
    main()
