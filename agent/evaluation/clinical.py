"""Clinical-rule checker: does the synthetic data break medical or physiological rules?

Rules live in YAML files (see `rules/`), readable and editable by a clinician:

    domain: health_ehr_flat
    status: draft, not yet reviewed by a clinician
    rules:
      - id: sbp_above_dbp
        columns: [sbp, dbp]              # every column the rule uses
        check: sbp > dbp                 # True for rows that PASS
        when: "sex == 'M'"               # optional: only rows where this holds
        severity: error                  # error (impossible) | warning (implausible but possible)
        source: "vital-sign limits, domain profile health_ehr"

`check` and `when` are Python expressions over columns (pandas Series). Combine conditions
with `&`, `|`, `~` and parentheses, not `and`/`or`. Available helpers: `np`, `abs`, `dt`
(pandas.to_datetime), `isin(col, [...])`, `between(col, lo, hi)`.
**A rules file is code: use only rules files you trust.**

A rule is skipped when a column is missing (after `column_map` renames). Rows with a missing
value in any of the rule's columns are not applicable to that rule. Real data has errors too, so
the same rules run on the real data as a baseline:

    score = 1 - max(0, share of synthetic rows breaking an error rule
                       - share of real rows breaking an error rule)

Warnings are reported per rule but do not enter the score.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEVERITIES = ("error", "warning")


def load_rules(path) -> dict:
    import yaml
    p = Path(path)
    if not p.exists():
        alt = Path(__file__).resolve().parent.parent / "rules" / p.name
        p = alt if alt.exists() else p
    spec = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    rules = spec.get("rules") or []
    seen = set()
    for r in rules:
        for k in ("id", "columns", "check"):
            if k not in r:
                raise ValueError(f"{p.name}: rule {r.get('id', '?')} has no {k!r}")
        if r["id"] in seen:
            raise ValueError(f"{p.name}: duplicate rule id {r['id']!r}")
        seen.add(r["id"])
        if r.get("severity", "error") not in SEVERITIES:
            raise ValueError(f"{p.name}: rule {r['id']}: severity must be one of {SEVERITIES}")
    spec["rules"], spec["path"] = rules, str(p)
    return spec


def _namespace(df: pd.DataFrame) -> dict:
    ns = {c: df[c] for c in df.columns if isinstance(c, str) and c.isidentifier()}
    ns.update({"np": np, "abs": abs, "dt": lambda s: pd.to_datetime(s, errors="coerce"),
               "isin": lambda s, vals: s.isin(vals),
               "between": lambda s, lo, hi: s.between(lo, hi)})
    return ns


def _eval(expr: str, df: pd.DataFrame) -> pd.Series:
    out = eval(expr, {"__builtins__": {}}, _namespace(df))  # noqa: S307 - rules files are trusted code
    if not isinstance(out, pd.Series):
        out = pd.Series(bool(out), index=df.index)
    return out.fillna(False).astype(bool)


def check_rules(df: pd.DataFrame, spec: dict, column_map: dict | None = None) -> dict:
    """Apply every rule to one table. column_map: {name used in the rules: column in the data}."""
    if column_map:
        df = df.rename(columns={v: k for k, v in column_map.items()})
    per, skipped = {}, []
    broken_error = pd.Series(False, index=df.index)
    applicable_error = pd.Series(False, index=df.index)
    for r in spec["rules"]:
        cols = list(r["columns"])
        missing = [c for c in cols if c not in df.columns]
        if missing:
            skipped.append({"id": r["id"], "missing_columns": missing})
            continue
        try:
            mask = df[cols].notna().all(axis=1)
            if r.get("when"):
                mask &= _eval(r["when"], df)
            ok = _eval(r["check"], df)
        except Exception as e:  # a bad expression is reported, not fatal
            skipped.append({"id": r["id"], "error": f"{type(e).__name__}: {e}"})
            continue
        n = int(mask.sum())
        bad = mask & ~ok
        sev = r.get("severity", "error")
        per[r["id"]] = {"severity": sev, "applicable_rows": n, "violations": int(bad.sum()),
                        "violation_rate": float(bad.sum() / n) if n else None,
                        "source": r.get("source", ""), "description": r.get("description", "")}
        if sev == "error":
            broken_error |= bad
            applicable_error |= mask
    n_app = int(applicable_error.sum())
    return {"rules": per, "skipped": skipped, "rows": int(len(df)), "rows_checked": n_app,
            "error_row_rate": float(broken_error.sum() / n_app) if n_app else None}


def clinical_report(real: pd.DataFrame | None, synth: pd.DataFrame, spec: dict,
                    column_map: dict | None = None) -> dict:
    s = check_rules(synth, spec, column_map)
    out = {"rules_file": spec.get("path"), "domain": spec.get("domain"), "status": spec.get("status", ""),
           "synthetic": s}
    base = 0.0
    if real is not None:
        r = check_rules(real, spec, column_map)
        out["real"] = r
        base = r["error_row_rate"] or 0.0
        for rid, v in s["rules"].items():
            rv = r["rules"].get(rid, {}).get("violation_rate")
            v["real_violation_rate"] = rv
            if v["violation_rate"] is not None:
                v["excess"] = float(max(0.0, v["violation_rate"] - (rv or 0.0)))
    else:
        for v in s["rules"].values():
            v["excess"] = v["violation_rate"]
    rate = s["error_row_rate"]
    out["score"] = None if rate is None else float(1 - min(1.0, max(0.0, rate - base)))
    for sev, key in (("error", "worst_rules"), ("warning", "worst_warnings")):
        worst = sorted(((rid, v.get("excess") or 0.0) for rid, v in s["rules"].items() if v["severity"] == sev),
                       key=lambda kv: -kv[1])
        out[key] = [{"id": rid, "excess": e} for rid, e in worst[:5] if e > 0]
    return out


def parse_spec(items) -> list[dict]:
    """['rules/health_ehr_flat.yaml:patients'] or [{file, table, column_map}] -> list of dicts."""
    out = []
    for it in items or []:
        if isinstance(it, dict):
            out.append({"file": it["file"], "table": it.get("table"), "column_map": it.get("column_map") or {}})
        else:
            s = str(it)
            f, sep, t = s.rpartition(":")
            if not sep or not f.lower().endswith((".yaml", ".yml")) or "/" in t or "\\" in t:
                f, t = s, ""          # no ":table" suffix (also keeps C:\ drive letters intact)
            out.append({"file": f, "table": t or None, "column_map": {}})
    return out
