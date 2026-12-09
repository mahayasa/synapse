"""Run all metrics on a (real, synthetic) pair of CSV folders and build reports."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import leakage as L
from . import metrics as M
from . import clinical as CL
from . import subgroups as SG

LEAKAGE_SETS = ("prompt_rows", "train_pool", "source", "audit", "reference")


def _load_sets(spec: dict) -> dict:
    """{set: path or {table: DataFrame}} -> {set: {table: DataFrame}}."""
    from backends.dataio import read_tables
    out = {}
    for name in LEAKAGE_SETS:
        v = spec.get(name)
        if v is None:
            continue
        out[name] = v if isinstance(v, dict) else read_tables(v)
    return out


def _pick(tables: dict, t: str, n_eval: int):
    if t in tables:
        return tables[t]
    if len(tables) == 1 and n_eval == 1:   # single file whose name differs from the table
        return next(iter(tables.values()))
    return None

# Heuristic composite weights; always read the component scores, not just the composite.
WEIGHTS = {"fidelity": 0.40, "utility": 0.20, "privacy": 0.15, "coverage_validity": 0.10, "integrity": 0.15}


def _mean(xs):
    xs = [x for x in xs if x is not None and not np.isnan(x)]
    return float(np.mean(xs)) if xs else None


def evaluate_dataset(real_dir, synth_dir, cfg: dict | None = None, validation: dict | None = None) -> dict:
    """cfg keys: exclude_columns, seed, utility: {table, target, task, features}, max_rows,
    leakage: {prompt_rows, train_pool, source, audit, reference} (paths, or {table: DataFrame}),
    subgroups: ["sex", "age:4", ...] or [{column, bins}],
    clinical_rules: ["rules/health_ehr_flat.yaml[:table]", ...] or [{file, table, column_map}],
    omics: {counts, samples, condition, truth} (table names; the counts table skips record metrics),
    timeseries: [{table, entity, time, columns}].
    Leakage and subgroup results are reported on their own and are not part of the composite."""
    cfg = cfg or {}
    seed = int(cfg.get("seed", 0))
    real_dir, synth_dir = Path(real_dir), Path(synth_dir)
    real_files = {p.stem: p for p in real_dir.glob("*.csv")}
    synth_files = {p.stem: p for p in synth_dir.glob("*.csv")}
    tables = sorted(set(real_files) & set(synth_files))
    notes = []
    if not tables:
        raise ValueError(f"no tables in common between {real_dir} and {synth_dir}")
    for t in sorted(set(real_files) ^ set(synth_files)):
        notes.append(f"table {t!r} exists on only one side and was skipped")

    leak_sets = _load_sets(cfg.get("leakage") or {})
    sg_spec = SG.parse_spec(cfg.get("subgroups"))
    cl_spec = [{**c, "rules": CL.load_rules(c["file"])} for c in CL.parse_spec(cfg.get("clinical_rules"))]
    sg_seen = set()
    om = cfg.get("omics") or {}
    skip = {om["counts"]} if om.get("counts") else set()
    per_table = {}
    for t in tables:
        if t in skip:
            notes.append(f"{t}: gene x sample matrix, scored with the omics metrics instead of record metrics")
            continue
        real, synth = pd.read_csv(real_files[t]), pd.read_csv(synth_files[t])
        r, s, kinds = M.prepare(real, synth, cfg.get("exclude_columns", ()))
        if len(real) < 500:
            notes.append(f"{t}: only {len(real)} real rows, scores are noisy")
        res = {"rows_real": len(real), "rows_synthetic": len(synth),
               "columns_evaluated": list(kinds),
               "column_shapes": M.column_shapes(r, s, kinds),
               "pair_trends": M.pair_trends(r, s, kinds),
               "c2st": M.c2st(r, s, kinds, seed, cfg.get("max_rows", 4000)),
               "coverage_validity": M.coverage_validity(r, s, kinds),
               "privacy": M.privacy(r, s, kinds, seed)}
        u = cfg.get("utility")
        if u and u.get("table") == t:
            res["utility"] = M.utility(r, s, kinds, u, seed)
        if leak_sets:
            sets = {k: _pick(v, t, len(tables)) for k, v in leak_sets.items()}
            sets = {k: v for k, v in sets.items() if v is not None}
            if sets:
                res["leakage"] = L.leakage_for_table(real, synth, sets, cfg.get("exclude_columns", ()), seed,
                                                     (cfg.get("leakage") or {}).get("sensitive") or ())
                mi = res["leakage"].get("membership_inference")
                if mi and mi.get("note"):
                    notes.append(f"{t}: {mi['note']}")
            else:
                notes.append(f"{t}: no leakage reference rows match this table")
        if sg_spec:
            uc = u if (u and u.get("table") == t) else None
            found = {}
            for spec in sg_spec:
                rep = SG.subgroup_report(real, synth, spec, cfg.get("exclude_columns", ()), uc, seed)
                if rep:
                    found[spec["column"]] = rep
                    sg_seen.add(spec["column"])
                    if rep["erased_groups"]:
                        notes.append(f"{t}: groups of {spec['column']} missing from the synthetic data: "
                                     + ", ".join(rep["erased_groups"]))
            if found:
                res["subgroups"] = found
        cl = {}
        for c in cl_spec:
            if c["table"] in (None, t):     # no table named: every table; rules without their columns skip
                rep = CL.clinical_report(real, synth, c["rules"], c["column_map"])
                if rep["synthetic"]["rules"]:
                    cl[Path(c["file"]).stem] = rep
        if cl:
            res["clinical_rules"] = cl
        per_table[t] = res

    def grab(key, sub="score"):
        return [(v.get(key) or {}).get(sub) if isinstance(v.get(key), dict) else None
                for v in per_table.values()]

    groups = {
        "fidelity": _mean([_mean([a, b, c]) for a, b, c in zip(
            grab("column_shapes"), grab("pair_trends"), grab("c2st"))]),
        "utility": _mean(grab("utility")),
        "privacy": _mean(grab("privacy")),
        "coverage_validity": _mean(grab("coverage_validity")),
        "integrity": None,
    }
    integrity = None
    if validation:
        from backends.common import run_validation
        _, out = run_validation(synth_dir, validation)
        n_pass, n_fail = len(re.findall(r"^\s+PASS", out, re.M)), len(re.findall(r"^\s+FAIL", out, re.M))
        if n_pass + n_fail:
            groups["integrity"] = n_pass / (n_pass + n_fail)
        integrity = {"passed": n_pass, "failed": n_fail}
    avail = {k: v for k, v in groups.items() if v is not None}
    w = sum(WEIGHTS[k] for k in avail)
    composite = sum(WEIGHTS[k] * v for k, v in avail.items()) / w if w else None
    structured = {}
    if om.get("counts") in tables:
        from .omics import omics_report
        rd = lambda name: pd.read_csv(real_files[name]) if name and name in real_files else None  # noqa: E731
        sd = lambda name: pd.read_csv(synth_files[name]) if name and name in synth_files else None  # noqa: E731
        structured["omics"] = omics_report(rd(om["counts"]), sd(om["counts"]), rd(om.get("samples")),
                                           sd(om.get("samples")), om.get("condition"), sd(om.get("truth")))
    ts_specs = cfg.get("timeseries") or []
    if ts_specs:
        from .timeseries import timeseries_report
        structured["timeseries"] = {}
        for sp in ts_specs:
            if sp["table"] in tables:
                structured["timeseries"][sp["table"]] = timeseries_report(
                    pd.read_csv(real_files[sp["table"]]), pd.read_csv(synth_files[sp["table"]]),
                    sp["entity"], sp["time"], list(sp["columns"]), seed)
            else:
                notes.append(f"time-series table {sp['table']!r} is not in both folders")
    leak = [v["leakage"]["score"] for v in per_table.values() if (v.get("leakage") or {}).get("score") is not None]
    sg = [g["score"] for v in per_table.values() for g in (v.get("subgroups") or {}).values()]
    clin = [c["score"] for v in per_table.values() for c in (v.get("clinical_rules") or {}).values()
            if c["score"] is not None]
    for c in cl_spec:
        if not any(Path(c["file"]).stem in (v.get("clinical_rules") or {}) for v in per_table.values()):
            notes.append(f"clinical rules {c['file']}: no rule applied to any table (check table name and column_map)")
    for spec in sg_spec:
        if spec["column"] not in sg_seen:
            notes.append(f"subgroup column {spec['column']!r} is in no evaluated table")
    return {"composite": composite, "groups": groups, "integrity": integrity,
            "leakage": min(leak) if leak else None,
            "subgroups": min(sg) if sg else None,
            "clinical": min(clin) if clin else None,
            "omics": (structured.get("omics") or {}).get("score"),
            "timeseries": _mean([v.get("score") for v in (structured.get("timeseries") or {}).values()]),
            "structured": structured,
            "tables": per_table, "notes": notes, "weights": WEIGHTS}


def _f(x):
    return "n/a" if x is None else f"{x:.3f}"


def _leakage_md(lk: dict) -> list[str]:
    rows = []
    for name, c in lk["copies"].items():
        base = (f", baseline near {c['baseline_near_copy_rate']:.3f}" if "baseline_near_copy_rate" in c else "")
        rows.append(f"| leakage: copies of {name} ({c['reference_rows']:,} rows) | {_f(c['score'])} | "
                    f"exact {c['exact_copy_rate']:.3f}, near {c['near_copy_rate']:.3f}{base}; "
                    f"{name} rows reproduced: exact {c['reference_reproduced_exact']:.3f}, near {c['reference_reproduced_near']:.3f} |")
    mi = lk.get("membership_inference")
    if mi:
        lo, hi = mi["auc_ci95"]
        rows.append(f"| leakage: membership inference ({mi['members']} members from {mi['members_from']}, "
                    f"{mi['nonmembers']} non-members) | {_f(mi['score'])} | worst attack {mi['worst_attack']}: "
                    f"AUC {mi['auc']:.3f} (95% CI {lo:.3f}-{hi:.3f}; 0.5 = no signal), "
                    f"TPR at 1% FPR {mi['attacks'][mi['worst_attack']]['tpr_at_fpr_0.01']:.3f} |")
    for a in (lk.get("attribute_inference") or {}).values():
        rows.append(f"| leakage: attribute inference of {a['column']} | {_f(a['score'])} | nearest-synthetic-row guess right "
                    f"for {a['success_members']:.3f} of members vs {a['success_nonmembers']:.3f} of non-members; "
                    f"risk {a['risk']:.3f} ({a['risk_beyond_noise']:.3f} beyond noise) |")
    return rows


def _clinical_md(name: str, c: dict) -> list[str]:
    s = c["synthetic"]
    base = (c.get("real") or {}).get("error_row_rate")
    detail = [f"rows breaking an error rule: {s['error_row_rate']:.3f}" if s["error_row_rate"] is not None else "no error rule applied"]
    if base is not None:
        detail[0] += f" (real {base:.3f})"
    if c["worst_rules"]:
        detail.append("worst: " + ", ".join(f"{w['id']} +{w['excess']:.3f}" for w in c["worst_rules"][:3]))
    warn = [f"{rid} {v['violation_rate']:.3f}" for rid, v in s["rules"].items()
            if v["severity"] == "warning" and v["violation_rate"]]
    if warn:
        detail.append("warnings: " + ", ".join(warn[:3]))
    if c.get("status"):
        detail.append(f"rules {c['status']}")
    return [f"| clinical rules: {name} ({len(s['rules'])} applied, {len(s['skipped'])} skipped) | {_f(c['score'])} | "
            + "; ".join(detail) + " |"]


def _subgroup_md(g: dict) -> list[str]:
    shares = ", ".join(f"{k} {v['real_share']:.0%}->{v['synthetic_share']:.0%}" for k, v in g["groups"].items())
    detail = [f"shares real->synthetic: {shares}"]
    if g["erased_groups"]:
        detail.append(f"**missing: {', '.join(g['erased_groups'])}**")
    if g.get("fidelity_worst") is not None:
        detail.append(f"worst fidelity {g['fidelity_worst_group']} {g['fidelity_worst']:.2f}"
                      + (f" (overall {g['fidelity_overall']:.2f})" if g.get("fidelity_overall") else ""))
    u = g.get("utility")
    if u:
        detail.append(f"{u['metric']} gap between groups: synthetic-trained {u['gap_train_synthetic']:.3f} vs "
                      f"real-trained {u['gap_train_real']:.3f}"
                      + (f"; worst group {u['worst_group']} at {u['worst_ratio']:.2f} of real" if u.get("worst_group") else ""))
    return [f"| subgroups: {g['column']} | {_f(g['score'])} | " + "; ".join(detail) + " |"]


def to_markdown(report: dict, title: str = "Synthetic data evaluation") -> str:
    lines = [f"# {title}", "", f"**Composite score: {_f(report['composite'])}** (heuristic weighted mean, 0-1, higher is better)", ""]
    if report.get("leakage") is not None:
        lines += [f"**Leakage score: {_f(report['leakage'])}** (worst case over the leakage checks; not part of the composite)", ""]
    if report.get("clinical") is not None:
        lines += [f"**Clinical-rule score: {_f(report['clinical'])}** (rows breaking an error rule beyond the real data's rate; "
                  "not part of the composite)", ""]
    if report.get("subgroups") is not None:
        lines += [f"**Subgroup score: {_f(report['subgroups'])}** (worst subgroup column; not part of the composite)", ""]
    lines += [
             "| Group | Score | Weight |", "|---|---|---|"]
    for k, v in report["groups"].items():
        lines.append(f"| {k} | {_f(v)} | {report['weights'][k]} |")
    for t, res in report["tables"].items():
        lines += ["", f"## Table `{t}` ({res['rows_real']:,} real / {res['rows_synthetic']:,} synthetic rows)", "",
                  "| Metric | Score | Detail |", "|---|---|---|"]
        cs = res["column_shapes"]
        weak = sorted(cs["columns"].items(), key=lambda kv: kv[1])[:3]
        lines.append(f"| column_shapes | {_f(cs['score'])} | weakest: " +
                     ", ".join(f"{c} {v:.2f}" for c, v in weak) + " |")
        pt = res["pair_trends"]
        weak = sorted(pt["pairs"].items(), key=lambda kv: kv[1])[:3]
        lines.append(f"| pair_trends | {_f(pt['score'])} | weakest: " +
                     ", ".join(f"{c} {v:.2f}" for c, v in weak) + " |")
        if res["c2st"]:
            lines.append(f"| c2st | {_f(res['c2st']['score'])} | detector AUC {res['c2st']['auc']:.3f} (0.5 = indistinguishable) |")
        lines.append(f"| coverage_validity | {_f(res['coverage_validity']['score'])} | |")
        if res["privacy"]:
            p = res["privacy"]
            lines.append(f"| privacy | {_f(p['score'])} | exact-copy rate {p['exact_match_rate_synthetic']:.3f} "
                         f"(baseline {p['exact_match_rate_holdout_baseline']:.3f}), median DCR {p['median_dcr_synthetic']:.3f} "
                         f"vs holdout {p['median_dcr_holdout']:.3f} |")
        if res.get("utility"):
            u = res["utility"]
            lines.append(f"| utility (TSTR) | {_f(u.get('score'))} | {u.get('metric', '')}: synth {u.get('train_synth_test_real', 0):.3f}"
                         f" vs real {u.get('train_real_test_real', 0):.3f} |")
        if res.get("leakage"):
            lines += _leakage_md(res["leakage"])
        for g in (res.get("subgroups") or {}).values():
            lines += _subgroup_md(g)
        for name, c in (res.get("clinical_rules") or {}).items():
            lines += _clinical_md(name, c)
    st = report.get("structured") or {}
    if st.get("omics"):
        o = st["omics"]
        lines += ["", f"## Gene x sample matrix ({o['genes_real']:,} x {o['samples_real']} real, "
                      f"{o['genes_synthetic']:,} x {o['samples_synthetic']} synthetic)", "",
                  f"**Omics score: {_f(o['score'])}**", "", "| Component | Score |", "|---|---|"]
        lines += [f"| {k} | {_f(v)} |" for k, v in o["components"].items()]
        lines.append(f"| zero share real / synthetic | {o['zero_share_real']:.3f} / {o['zero_share_synthetic']:.3f} |")
        if o.get("de_recovery_auc") is not None:
            lines.append(f"| DE recovery AUROC (synthetic vs its truth table; not in the score) | {o['de_recovery_auc']:.3f} |")
    for t, ts in (st.get("timeseries") or {}).items():
        lines += ["", f"## Time series `{t}` (entity {ts['entity']}, time {ts['time']})", "",
                  f"**Time-series score: {_f(ts['score'])}**", "",
                  "| Column | Score | Entity means | Spread | Autocorrelation (median lag-1 real / synthetic) | Weekly | Sequence shape |",
                  "|---|---|---|---|---|---|---|"]
        for c, v in ts["columns"].items():
            if "score" not in v:
                lines.append(f"| {c} | n/a | {v.get('note', '')} | | | | |")
                continue
            acf = (f"{_f(v.get('autocorrelation'))} ({v['median_acf1_real']:.2f} / {v['median_acf1_synthetic']:.2f})"
                   if v.get("median_acf1_real") is not None and v.get("median_acf1_synthetic") is not None else _f(v.get("autocorrelation")))
            lines.append(f"| {c} | {_f(v['score'])} | {_f(v.get('entity_means'))} | {_f(v.get('entity_spread'))} | {acf} | "
                         f"{_f(v.get('weekly_pattern'))} | {_f(v.get('sequence_shape'))} |")
        if ts.get("cross_variable"):
            lines.append(f"\nPer-entity correlation {ts['cross_variable']['pair']}: {_f(ts['cross_variable']['score'])}")
    if report.get("integrity"):
        lines += ["", f"Integrity checks: {report['integrity']['passed']} passed, {report['integrity']['failed']} failed."]
    if report["notes"]:
        lines += ["", "Notes:"] + [f"- {n}" for n in report["notes"]]
    lines += ["", "Interpretation: fidelity = looks like real; utility = trains useful models; privacy = no copying of real rows "
              "(relative to a real holdout); coverage_validity = values within real ranges and categories."]
    return "\n".join(lines)


def compare(reports: dict) -> str:
    """Markdown leaderboard of several evaluated synthetic datasets."""
    keys = list(next(iter(reports.values()))["groups"])
    extra = [k for k in ("leakage", "subgroups", "clinical", "omics", "timeseries")
             if any(r.get(k) is not None for r in reports.values())]
    lines = ["| Run | Composite | " + " | ".join(keys + extra) + " |",
             "|---|---|" + "---|" * (len(keys) + len(extra))]
    for label, rep in sorted(reports.items(), key=lambda kv: -(kv[1]["composite"] or 0)):
        lines.append(f"| {label} | {_f(rep['composite'])} | "
                     + " | ".join([_f(rep["groups"][k]) for k in keys] + [_f(rep.get(k)) for k in extra]) + " |")
    return "\n".join(lines)
