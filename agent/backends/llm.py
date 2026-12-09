"""LLM backends (Anthropic, OpenAI, any OpenAI-compatible endpoint).

Two modes:
  write_generator  the model writes a seeded Python script, we run it, validate,
                   and feed errors back for repair. Scales and is reproducible.
  direct_rows      the model emits CSV rows in chunks. Slow, costly, not
                   reproducible; fine for tiny tables and for benchmarking arm A.
"""
from __future__ import annotations

import io
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from .base import Backend, BudgetExceeded, ConfigError
from .fewshot import build_few_shot
from .sandbox import docker_available, run_audited, run_docker, scan_code
from .common import (extract_code, get_api_key, load_profile, run_script, run_validation, scrubbed_env,
                     strip_reasoning)

GEN_SYSTEM = """You write Python scripts that generate synthetic relational datasets.
Requirements:
- Use only the standard library, numpy and pandas.
- CLI: --seed (int), --rows (int, rows of the main fact table), --out (output directory).
- Use ONE numpy.random.default_rng(seed); no global random state, no datetime.now().
- Write one CSV per table into --out. Generate dimension tables first, facts second.
- Primary keys unique, zero orphan foreign keys, derive dependent columns (total = qty * price).
- Model realism: seasonality, skewed (Zipf/lognormal) distributions, correlated columns.
- Inject a small share of anomalies and mark them with a boolean is_anomaly column.
- Use fake identifiers only; emails end with @example.com.
- If a "Real-data reference" is given, match its distributions, ranges, category mixes and ID
  formats, but never copy example rows or reproduce real identifiers.
- If a domain profile and a real-data reference disagree (columns, units, prevalence, ranges),
  the real-data reference wins; list each difference in a comment at the top of the script.
Reply with ONE fenced python code block and nothing else."""

ROWS_SYSTEM = """You generate synthetic CSV data. Reply with ONLY the CSV (header line first),
no commentary, no code fences. Keys must be unique and consistent with the context given."""


class LLMClient(ABC):
    @abstractmethod
    def complete(self, system: str, user: str) -> tuple[str, int, int]:
        """Return (text, input_tokens, output_tokens)."""


class AnthropicClient(LLMClient):
    def __init__(self, cfg: dict):
        try:
            import anthropic
        except ImportError as e:
            raise ConfigError("pip install anthropic") from e
        self.client = anthropic.Anthropic(api_key=get_api_key(cfg), max_retries=int(cfg.get("max_retries", 4)))
        self.model = cfg["model"]
        self.max_tokens = int(cfg.get("max_tokens", 8000))
        self.temperature = cfg.get("temperature")

    def complete(self, system, user):
        kw = {} if self.temperature is None else {"temperature": self.temperature}
        r = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system,
                                        messages=[{"role": "user", "content": user}], **kw)
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return text, r.usage.input_tokens, r.usage.output_tokens


class OpenAICompatClient(LLMClient):
    """OpenAI, or any server speaking the OpenAI chat API (Ollama, vLLM, OpenRouter, ...)."""

    def __init__(self, cfg: dict):
        try:
            import openai
        except ImportError as e:
            raise ConfigError("pip install openai") from e
        # Local servers may need no key; a hosted one must name its variable.
        key = get_api_key(cfg, required=not cfg.get("no_api_key", False)) or "not-needed"
        self.client = openai.OpenAI(api_key=key, base_url=cfg.get("base_url"),
                                    max_retries=int(cfg.get("max_retries", 4)),
                                    timeout=float(cfg.get("request_timeout", 600)))
        # Provider-specific options, e.g. {"enable_thinking": false} for Qwen3 on some servers.
        self.extra_body = cfg.get("extra_body") or None
        self.model = cfg["model"]
        self.max_tokens = int(cfg.get("max_tokens", 8000))
        # Newer OpenAI models want max_completion_tokens; many servers want max_tokens.
        self.tokens_param = cfg.get("max_tokens_param", "max_tokens")
        self.temperature = cfg.get("temperature")

    def complete(self, system, user):
        kw = {self.tokens_param: self.max_tokens}
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        if self.extra_body:
            kw["extra_body"] = self.extra_body
        r = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": system},
                                        {"role": "user", "content": user}], **kw)
        u = r.usage
        self.served_model = getattr(r, "model", None)      # what the server says it ran
        return (r.choices[0].message.content or "", getattr(u, "prompt_tokens", 0) or 0,
                getattr(u, "completion_tokens", 0) or 0)


class LLMBackend(Backend):
    name = "llm"

    def __init__(self, cfg: dict, client: LLMClient | None = None):
        super().__init__(cfg)
        if not cfg.get("model"):
            raise ConfigError("`model` is required for LLM backends")
        self.few_shot = build_few_shot(cfg)      # raises early on unsafe/bad few_shot config
        self.warnings: list[str] = []
        if self.few_shot and cfg.get("domain_profile"):
            self.warnings.append("both domain_profile and few_shot are set: the model is told the "
                                 "real-data reference wins where they disagree; consider dropping "
                                 "domain_profile if your data differs from it")
        self.client = client or self.make_client(cfg)
        self.tokens_in = self.tokens_out = self.calls = self.reasoning_chars = 0
        self.max_calls = int(cfg.get("max_calls", 12))
        self.max_total_tokens = int(cfg.get("max_total_tokens", 400_000))

    def make_client(self, cfg) -> LLMClient:  # overridden
        raise NotImplementedError

    def label(self):
        return f"{self.name}_{re.sub(r'[^A-Za-z0-9._-]', '-', self.cfg['model'])}"

    # -- budget-guarded call ---------------------------------------------------
    def _ask(self, system: str, user: str) -> str:
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"max_calls={self.max_calls} reached")
        if self.tokens_in + self.tokens_out >= self.max_total_tokens:
            raise BudgetExceeded(f"max_total_tokens={self.max_total_tokens} reached")
        text, ti, to = self.client.complete(system, user)
        self.calls += 1
        self.tokens_in += ti
        self.tokens_out += to
        text, removed = strip_reasoning(text)
        self.reasoning_chars += removed
        return text

    # -- modes ---------------------------------------------------------------------
    def generate(self, out_dir: Path) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        mode = self.cfg.get("mode", "write_generator")
        t0 = time.time()
        if mode == "write_generator":
            extra = self._write_generator(out_dir)
        elif mode == "direct_rows":
            extra = self._direct_rows(out_dir)
        else:
            raise ConfigError(f"unknown mode {mode!r} (write_generator | direct_rows)")
        return {"model": self.cfg["model"], "mode": mode, "llm_calls": self.calls,
                "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                "reasoning_chars_removed": self.reasoning_chars,
                "served_model": getattr(self.client, "served_model", None),
                "llm_seconds": round(time.time() - t0, 1), "warnings": self.warnings, **extra}

    def _task_text(self) -> str:
        c = self.cfg
        parts = [f"Domain: {c.get('domain', 'unspecified')}.",
                 f"Main fact table rows: {c.get('rows', 10000)}. Date range: "
                 f"{c.get('start_date', '12 months ending 2025-12-31')}.",
                 c.get("description", "")]
        profile = load_profile(c.get("domain_profile"))
        if profile:
            parts.append("Domain profile to follow:\n" + profile)
        if self.few_shot:
            parts.append(self.few_shot)
        return "\n".join(p for p in parts if p)

    def _run_generated(self, script: Path, args: list[str], out_dir: Path) -> tuple[bool, str, list]:
        """Run model-written code under the configured sandbox: audit (default), docker or none."""
        mode, timeout = self.cfg.get("sandbox", "audit"), int(self.cfg.get("script_timeout", 300))
        if mode == "audit":
            return run_audited(script, args, out_dir, scrubbed_env(), timeout)
        if mode == "docker":
            if not docker_available():
                raise ConfigError("sandbox: docker needs a running Docker daemon and the image "
                                  "(docker build -t synapse-sandbox agent/sandbox/)")
            ok, log = run_docker(script, args, out_dir, timeout, self.cfg.get("sandbox_image", "synapse-sandbox"),
                                 self.cfg.get("sandbox_memory", "2g"), str(self.cfg.get("sandbox_cpus", "2")))
            return ok, log, []
        if mode == "none":
            ok, log = run_script(script, args, cwd=out_dir, timeout=timeout)
            return ok, log, []
        raise ConfigError(f"unknown sandbox {mode!r} (audit | docker | none)")

    def _write_generator(self, out_dir: Path) -> dict:
        script = out_dir / "generator.py"
        seed, rows = self.cfg.get("seed", 42), self.cfg.get("rows", 10_000)
        policy = self.cfg.get("code_policy", "block")
        if policy not in ("block", "warn"):
            raise ConfigError("code_policy must be 'block' or 'warn'")
        user = self._task_text()
        history, ok, log = [], False, ""
        for attempt in range(int(self.cfg.get("max_repairs", 3)) + 1):
            text = self._ask(GEN_SYSTEM, user)
            code = extract_code(text)
            script.write_text(code, encoding="utf-8")
            findings = scan_code(code)
            high = [f for f in findings if f["severity"] == "high"]
            events: list = []
            if high and policy == "block":
                ok = False
                log = ("Refused to run: the script uses things a data generator never needs: "
                       + "; ".join(f"{f['kind']} {f['detail']} (line {f['line']})" for f in high)
                       + ". Use only numpy, pandas and the standard library, and write only to --out.")
            else:
                ok, log, events = self._run_generated(script, ["--seed", str(seed), "--rows", str(rows),
                                                               "--out", str(out_dir)], out_dir)
            if ok:
                ok, log = run_validation(out_dir, self.cfg.get("validation"))
            history.append({"attempt": attempt + 1, "ok": ok, "findings": findings,
                            "refused": bool(high and policy == "block"),
                            "blocked_events": [e for e in events if e.get("kind") == "blocked"]})
            if ok:
                break
            user = (self._task_text() + "\n\nYour previous script:\n```python\n" + code +
                    "\n```\nfailed with:\n" + log + "\nFix it and return the full corrected script.")
        self.code_safety = {
            "sandbox": self.cfg.get("sandbox", "audit"), "code_policy": policy,
            "attempts_with_high_findings": sum(any(f["severity"] == "high" for f in h["findings"]) for h in history),
            "attempts_with_medium_findings": sum(any(f["severity"] == "medium" for f in h["findings"]) for h in history),
            "attempts_refused": sum(h["refused"] for h in history),
            "attempts_with_blocked_events": sum(bool(h["blocked_events"]) for h in history),
            "attempts": len(history)}
        if not ok:
            raise RuntimeError(f"no valid generator after {len(history)} attempts:\n{log}")
        return {"attempts": history, "generator_script": str(script), "code_safety": self.code_safety}

    def _direct_rows(self, out_dir: Path) -> dict:
        tables = self.cfg.get("tables")
        if not tables:
            raise ConfigError("direct_rows needs a `tables:` list (name, rows, columns)")
        chunk = int(self.cfg.get("rows_per_call", 40))
        made: dict[str, pd.DataFrame] = {}
        for t in tables:
            frames, have = [], 0
            while have < t["rows"]:
                ctx = [f"Table {n}: key column {df.columns[0]}, sample keys: "
                       f"{', '.join(map(str, df.iloc[:30, 0]))}" for n, df in made.items()]
                last = f"Last key so far: {frames[-1].iloc[-1, 0]}. Continue after it." if frames else ""
                want = min(chunk, t["rows"] - have)
                prompt = (f"{self._task_text()}\n\nGenerate {want} rows for table `{t['name']}` with "
                          f"columns: {t['columns']}.\n" + "\n".join(ctx) + f"\n{last}")
                text = self._ask(ROWS_SYSTEM, prompt)
                text = re.sub(r"^```(?:csv)?\s*|```\s*$", "", text.strip(), flags=re.M)
                try:
                    df = pd.read_csv(io.StringIO(text))
                except Exception:  # malformed CSV: skip this chunk, budget guard stops loops
                    self.bad_chunks = getattr(self, "bad_chunks", 0) + 1
                    continue
                frames.append(df)
                have += len(df)
            made[t["name"]] = pd.concat(frames, ignore_index=True).head(t["rows"])
            made[t["name"]].to_csv(out_dir / f"{t['name']}.csv", index=False)
        return {"tables": {n: len(d) for n, d in made.items()}, "reproducible": False,
                "malformed_chunks": getattr(self, "bad_chunks", 0)}


class AnthropicBackend(LLMBackend):
    name = "anthropic_llm"

    def make_client(self, cfg):
        return AnthropicClient(cfg)


class OpenAICompatBackend(LLMBackend):
    name = "openai_compat"

    def make_client(self, cfg):
        return OpenAICompatClient(cfg)


class OpenAIBackend(OpenAICompatBackend):
    name = "openai_llm"
