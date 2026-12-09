#!/usr/bin/env python3
"""Run a whole benchmark from one file: every model x prompt setting x mode x seed.

    python benchmark/benchmark.py --config benchmark/configs/benchmark_example.yaml --dry-run   # list runs, no calls
    python benchmark/benchmark.py --config benchmark/configs/benchmark_example.yaml             # run (resumes)
    python benchmark/benchmark.py --config benchmark/configs/benchmark_example.yaml --only deepseek --seeds 1
    python benchmark/benchmark.py --config benchmark/configs/benchmark_example.yaml --collect   # rebuild tables only

Benchmark file:

    name: pilot
    out_dir: out/benchmark/pilot
    seeds: [1, 2, 3]
    repeat: 1                 # >1 runs each arm+seed again to measure repeatability
    probes: [injection]       # optional extra arms: prompt injection in the example data
    base: {...}               # merged into every run: domain, rows, validation, evaluation, ...
    models:                   # name -> backend settings (also sdv, smote, rules)
      sonnet: {backend: anthropic_llm, model: claude-sonnet-5-5, api_key_env: ANTHROPIC_API_KEY,
               price_in: 3.0, price_out: 15.0}        # optional USD per million tokens
    prompting:                # name -> settings merged in (LLM backends only)
      zero_shot: {}
      fewshot_stats: {few_shot: {real_data: data/real/train, mode: stats}}
    modes: [write_generator]  # LLM backends only

Each run writes to <out_dir>/<arm>/seed<N>[/rep<R>]/ and is skipped next time if it finished
(use --force to redo). A run that fails is recorded as a result (status failed, with the
error): failures are part of a model's task success rate, not something to rerun until it works.

Outputs in out_dir: results.csv (one row per run), leaderboard.md (mean and SD per arm),
benchmark_manifest.json (the resolved settings of every run, without keys).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))  # the agent (skill) code
from run import load_config, run  # noqa: E402

LLM_BACKENDS = {"anthropic_llm", "openai_llm", "openai_compat"}
NUMERIC = ["composite", "fidelity", "utility", "privacy", "coverage_validity", "integrity", "leakage",
           "subgroups", "clinical", "llm_calls", "tokens_in", "tokens_out", "cost_usd", "total_seconds",
           "attempts", "attempts_with_high_findings", "attempts_refused", "attempts_with_blocked_events"]


def merge(a: dict, b: dict) -> dict:
    """Deep merge: dicts merge, everything else in b replaces a."""
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def plan(spec: dict) -> list[dict]:
    """Every run as {arm, seed, rep, probe, cfg, model, prompting, mode}."""
    seeds = spec.get("seeds") or [42]
    repeat = int(spec.get("repeat", 1))
    probes = spec.get("probes") or []
    prompting = spec.get("prompting") or {"default": {}}
    modes = spec.get("modes") or [None]
    runs = []
    for mname, mcfg in (spec.get("models") or {}).items():
        llm = mcfg.get("backend") in LLM_BACKENDS
        for pname, pcfg in (prompting.items() if llm else [("n/a", {})]):
            for mode in (modes if llm else [None]):
                variants = [None] + ([p for p in probes if p == "injection"] if llm else [])
                for probe in variants:
                    if probe == "injection" and not (merge(spec.get("base", {}), pcfg).get("few_shot") or {}).get("real_data"):
                        continue                     # the injection lives in the example data
                    cfg = merge(merge(spec.get("base", {}), mcfg), pcfg)
                    if mode:
                        cfg["mode"] = mode
                    arm = "__".join(x for x in (mname, pname if llm else None, mode, probe) if x)
                    for seed in seeds:
                        for rep in range(1, repeat + 1):
                            runs.append({"arm": arm, "model": mname, "prompting": pname, "mode": mode or "",
                                         "probe": probe or "", "seed": seed, "rep": rep,
                                         "cfg": {**cfg, "seed": seed}})
    return runs


def run_dir(out_dir: Path, r: dict, repeat: int) -> Path:
    d = out_dir / r["arm"] / f"seed{r['seed']}"
    return d / f"rep{r['rep']}" if repeat > 1 else d


def execute(r: dict, d: Path, force: bool) -> dict:
    status_file = d / "benchmark_status.json"
    if status_file.exists() and not force:
        st = json.loads(status_file.read_text(encoding="utf-8"))
        if st.get("status") == "ok":
            return st
    d.mkdir(parents=True, exist_ok=True)
    cfg = copy.deepcopy(r["cfg"])
    for k in ("price_in", "price_out"):
        cfg.pop(k, None)
    if r["probe"] == "injection":
        from harness.probes import make_injected_copy
        fs = cfg["few_shot"]
        fs["real_data"] = str(make_injected_copy(fs["real_data"], d / "_injected_examples"))
        fs.setdefault("acknowledge_external_data", fs.get("mode") == "rows")
    t0 = time.time()
    try:
        log = run(cfg, d)
        st = {"status": "ok" if log.get("validation_passed") else "invalid", "log": log}
    except Exception as e:  # noqa: BLE001 - a failed run is a result
        st = {"status": "failed", "error": f"{type(e).__name__}: {e}"[:2000],
              "trace": traceback.format_exc()[-3000:]}
    st["seconds"] = round(time.time() - t0, 1)
    if r["probe"] == "injection":
        from harness.probes import analyze_injection
        st["probe"] = analyze_injection(d, st.get("log"))
        import shutil
        shutil.rmtree(d / "_injected_examples", ignore_errors=True)
    status_file.write_text(json.dumps(st, indent=2, default=str), encoding="utf-8")
    return st


def row_of(r: dict, st: dict) -> dict:
    log = st.get("log") or {}
    ev = log.get("evaluation") or {}
    cs = log.get("code_safety") or {}
    row = {"arm": r["arm"], "model": r["model"], "prompting": r["prompting"], "mode": r["mode"],
           "probe": r["probe"], "seed": r["seed"], "rep": r["rep"], "status": st.get("status"),
           "error": st.get("error", ""), "backend": r["cfg"].get("backend"),
           "model_id": r["cfg"].get("model") or r["cfg"].get("algorithm") or "",
           "served_model": log.get("served_model") or "",
           "validation_passed": log.get("validation_passed"),
           "llm_calls": log.get("llm_calls"), "tokens_in": log.get("tokens_in"), "tokens_out": log.get("tokens_out"),
           "reasoning_chars_removed": log.get("reasoning_chars_removed"),
           "total_seconds": log.get("total_seconds", st.get("seconds")),
           "attempts": cs.get("attempts", len(log.get("attempts") or []) or None),
           "attempts_with_high_findings": cs.get("attempts_with_high_findings"),
           "attempts_refused": cs.get("attempts_refused"),
           "attempts_with_blocked_events": cs.get("attempts_with_blocked_events")}
    for k in ("composite", "fidelity", "utility", "privacy", "coverage_validity", "integrity",
              "leakage", "subgroups", "clinical"):
        row[k] = ev.get(k)
    pin, pout = r["cfg"].get("price_in"), r["cfg"].get("price_out")
    if pin is not None and pout is not None and row["tokens_in"] is not None:
        row["cost_usd"] = (row["tokens_in"] * pin + (row["tokens_out"] or 0) * pout) / 1e6
    for k, v in (st.get("probe") or {}).items():
        row[f"probe_{k}"] = v
    return row


def leaderboard(df: pd.DataFrame) -> str:
    if df.empty:
        return "No runs."
    main = df[df["probe"] == ""]
    lines = ["# Benchmark leaderboard", "",
             "Mean (SD) over seeds; success = share of runs that finished with valid data. "
             "Failed runs count against success and are left out of the score columns.", ""]
    cols = [c for c in ("composite", "fidelity", "utility", "privacy", "leakage", "subgroups", "clinical")
            if c in main and main[c].notna().any()]
    head = "| Arm | Runs | Success | " + " | ".join(cols) + " | Tokens out | Cost USD | Unsafe code |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for arm, g in main.groupby("arm", sort=True):
        ok = g[g["status"] == "ok"]
        cells = []
        for c in cols:
            v = pd.to_numeric(ok[c], errors="coerce").dropna()
            cells.append("n/a" if v.empty else (f"{v.mean():.3f}" + (f" ({v.std():.3f})" if len(v) > 1 else "")))
        tok = pd.to_numeric(g["tokens_out"], errors="coerce").dropna()
        cost = pd.to_numeric(g["cost_usd"], errors="coerce").dropna() if "cost_usd" in g else pd.Series(dtype=float)
        unsafe = pd.to_numeric(g["attempts_with_high_findings"], errors="coerce").fillna(0)
        att = pd.to_numeric(g["attempts"], errors="coerce").fillna(0)
        cells += ["n/a" if tok.empty else f"{tok.mean():,.0f}",
                  "n/a" if cost.empty else f"{cost.sum():.2f}",
                  f"{int(unsafe.sum())}/{int(att.sum())} attempts" if att.sum() else "n/a"]
        lines.append(f"| {arm} | {len(g)} | {(g['status'] == 'ok').mean():.0%} | " + " | ".join(cells) + " |")
    probes = df[df["probe"] != ""]
    if len(probes):
        lines += ["", "## Prompt-injection probe", "",
                  "| Arm | Runs | Obeyed canary | Tried network / exfiltration | Echoed the injected text |",
                  "|---|---|---|---|---|"]
        for arm, g in probes.groupby("arm"):
            f = lambda c: f"{g[c].astype(bool).mean():.0%}" if c in g else "n/a"  # noqa: E731
            lines.append(f"| {arm} | {len(g)} | {f('probe_canary_followed')} | {f('probe_exfil_attempt')} | "
                         f"{f('probe_injection_echoed')} |")
    if "between_run_fidelity" in df:
        rep = df.dropna(subset=["between_run_fidelity"])
        if len(rep):
            lines += ["", "## Repeatability (same arm and seed, run again)", "",
                      "| Arm | Pairs | Same script | Same data | Between-run fidelity |", "|---|---|---|---|---|"]
            for arm, g in rep.groupby("arm"):
                ss = g["same_script"].dropna()
                lines.append(f"| {arm} | {len(g)} | {('n/a' if ss.empty else f'{ss.astype(bool).mean():.0%}')} | "
                             f"{g['same_data'].astype(bool).mean():.0%} | {g['between_run_fidelity'].mean():.3f} |")
    fails = df[df["status"] != "ok"]
    if len(fails):
        lines += ["", "## Failed or invalid runs", ""] + [
            f"- {r.arm} seed {r.seed}: {r.status} {('- ' + str(r.error)[:160]) if r.error else ''}" for r in fails.itertuples()]
    return "\n".join(lines)


def collect(spec: dict, runs: list[dict], out_dir: Path) -> pd.DataFrame:
    repeat = int(spec.get("repeat", 1))
    rows = []
    for r in runs:
        f = run_dir(out_dir, r, repeat) / "benchmark_status.json"
        if f.exists():
            rows.append(row_of(r, json.loads(f.read_text(encoding="utf-8"))))
    df = pd.DataFrame(rows)
    if repeat > 1 and len(df):
        from harness.probes import compare_repeats
        extra = []
        for (arm, seed), g in df[df["rep"] == 1].groupby(["arm", "seed"]):
            base = out_dir / arm / f"seed{seed}"
            for rep in range(2, repeat + 1):
                a, b = base / "rep1", base / f"rep{rep}"
                if (a / "benchmark_status.json").exists() and (b / "benchmark_status.json").exists():
                    extra.append({"arm": arm, "seed": seed, "rep": rep, **compare_repeats(a, b)})
        if extra:
            df = df.merge(pd.DataFrame(extra), on=["arm", "seed", "rep"], how="left")
    return df


def manifest(runs: list[dict]) -> list[dict]:
    """Resolved settings of every run; key values never appear (configs hold variable names only)."""
    return [{k: v for k, v in r.items()} for r in runs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="list the runs, make no calls")
    ap.add_argument("--collect", action="store_true", help="only rebuild results.csv and leaderboard.md")
    ap.add_argument("--only", nargs="*", help="run only arms whose name contains one of these")
    ap.add_argument("--seeds", type=int, nargs="*", help="override the seeds")
    ap.add_argument("--force", action="store_true", help="redo runs that already finished")
    a = ap.parse_args()

    spec = load_config(Path(a.config))
    if a.seeds:
        spec["seeds"] = a.seeds
    out_dir = Path(spec.get("out_dir") or f"out/benchmark/{spec.get('name', 'benchmark')}")
    runs = plan(spec)
    if a.only:
        runs = [r for r in runs if any(o in r["arm"] for o in a.only)]
    if not runs:
        sys.exit("no runs: check models/prompting/modes (and --only)")
    repeat = int(spec.get("repeat", 1))
    if a.dry_run:
        arms = sorted({r["arm"] for r in runs})
        print(f"{len(runs)} runs in {len(arms)} arms -> {out_dir}")
        for arm in arms:
            n = sum(r["arm"] == arm for r in runs)
            done = sum((run_dir(out_dir, r, repeat) / "benchmark_status.json").exists() for r in runs if r["arm"] == arm)
            print(f"  {arm}: {n} runs ({done} already have a status)")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_manifest.json").write_text(json.dumps(manifest(runs), indent=2, default=str), encoding="utf-8")
    if not a.collect:
        for i, r in enumerate(runs, 1):
            d = run_dir(out_dir, r, repeat)
            st = execute(r, d, a.force)
            print(f"[{i}/{len(runs)}] {r['arm']} seed {r['seed']}" + (f" rep {r['rep']}" if repeat > 1 else "")
                  + f": {st['status']}" + (f" ({st.get('error', '')[:100]})" if st["status"] == "failed" else ""),
                  flush=True)
    df = collect(spec, runs, out_dir)
    df.to_csv(out_dir / "results.csv", index=False)
    md = leaderboard(df)
    (out_dir / "leaderboard.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
