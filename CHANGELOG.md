# Changelog

## Unreleased

### Changed: repository layout
- The repository is split in two. `agent/` is the skill (generation, validation, the full evaluator including the safety checks, the code sandbox, domain profiles, clinical rules, configs and docs) and installs on its own. `benchmark/` is the research harness (`benchmark.py`, `augment.py`, `split_data.py`, `harness/` with the augmentation experiment and probes, benchmark configs, `docs/guide.md` and `docs/plan.md`) and uses `agent/`. Commands now run from the repository root, for example `python agent/run.py --config agent/configs/rules.yaml`.
- The skill is tool-neutral: `agent/SKILL.md` follows the Agent Skills format read by Claude Code and Codex, no longer names one provider, and runs its scripts by path from the user's project so data and outputs stay there. `agent/AGENTS.md` points tools that read `AGENTS.md` to it.
- `install_skill.py` installs `agent/` as `synapse` for Claude Code (`~/.claude/skills`), Codex (`~/.agents/skills`), one project (`--project`) or any folder (`--dest`), by copy or symlink.
- Root `AGENTS.md` (with `CLAUDE.md` importing it) gives coding agents the layout and rules for working on the repository: `agent/` must never import from `benchmark/`.
- `tests/paths.py` puts both parts on the import path; `tests/test_layout.py` checks the layout rules and that an installed copy runs from another folder.
- Requirements moved to `agent/requirements*.txt`; CI updated.
- The rule-based generator is no longer a benchmark arm (it stays in the skill for ordinary generation). The demo benchmark compares a Gaussian copula with SMOTE; the CTGAN arm of `benchmark_example.yaml` now uses the `conventional:` block the SDV backend reads, and both set `holdout_fraction: 0` so every training row counts as seen in the membership tests.

### Added
- Leakage checks (`evaluation/leakage.py`), reported separately from the composite:
  - copy check against the few-shot prompt rows, the training pool and the full public source dataset (catches rows memorized in pretraining), with exact and near copies, reference rows reproduced, and an audit-split chance baseline with a binomial allowance for small sets;
  - membership inference with two distance attacks (`dcr`, `dcr_ratio`), worst-case AUC with a bootstrap 95% CI, TPR at 1% and 10% FPR.
- `evaluate.py` flags `--train-pool`, `--audit`, `--reference`, `--source`, `--prompt-rows`, `--prompt-config`; `leakage:` block in the `evaluation:` config; a leakage column in the leaderboard.
- `backends.fewshot.prompt_rows()` rebuilds the exact rows a `rows`-mode prompt shows, so they can be checked without writing real rows to disk; `run.py` checks them automatically.
- 10 offline tests on constructed cases (fresh data, copied training data, noisy copies, leaked prompt rows, memorized public data).
- Subgroup metrics (`evaluation/subgroups.py`), reported separately from the composite: group shares and missing groups, fidelity inside each group, and TSTR utility per group with the gap the synthetic data adds over the real-data gap. Numeric columns are banded at real quantiles. `evaluate.py --subgroups sex age:4`, `subgroups:` in the `evaluation:` config, and a subgroups column in the leaderboard.
- `metrics.tstr_models` and `metrics.tstr_scores` split the TSTR test so it can be scored on any subset of the real test rows; `utility` results are unchanged.
- 8 offline tests on constructed cases (fair data, an erased group, a shrunk minority, one group's relationships destroyed, age bands, small groups).
- Attribute-inference test (`--sensitive`): nearest-synthetic-row guess of a sensitive column, member advantage beyond sampling noise.
- Clinical-rule checker (`evaluation/clinical.py`, `--clinical-rules`, `clinical_rules:`): YAML rule files with error and warning severities, column maps, the real data's own violation rate as the baseline; draft rule files `rules/health_ehr_flat.yaml`, `rules/health_ehr_relational.yaml`, `rules/exercise_wearables.yaml` (not yet reviewed by a clinician).
- Augmentation experiment (`augment.py`, `evaluation/augmentation.py`): real + synthetic training across real-data fractions, mixes (ratios and class balancing), models and seeds, tested on real holdout rows; AUROC, AUPRC, Brier score and calibration error, per subgroup, with paired gains over real-only.
- SMOTE backend (`backend: smote`) and SMOTE baseline arm in the augmentation experiment.
- Code safety for model-written code (`backends/sandbox.py`): static scan with severities, `code_policy: block|warn`, runtime audit hook blocking network, subprocesses and writes outside the output folder (`sandbox: audit`, default), Docker isolation (`sandbox: docker`, `sandbox/Dockerfile`); per-attempt findings and blocked events in `run_log.json`.
- Benchmark runner (`benchmark.py`, `configs/benchmark_example.yaml`): models × prompting × modes × seeds, resume, failures recorded as results, cost columns, `results.csv`, `leaderboard.md`, manifest; prompt-injection probe and repeatability (`evaluation/probes.py`).
- Omics metrics for gene x sample matrices (`evaluation/omics.py`, `--omics`) and time-series metrics per entity (`evaluation/timeseries.py`, `--timeseries`).
- `split_data.py`: stratified or grouped train / audit / reference / holdout split with a manifest.
- LLM backends: reasoning text (`<think>` blocks) removed before use, `max_retries`, `request_timeout`, `extra_body` for OpenAI-compatible servers, `served_model` and `reasoning_chars_removed` in the run log, malformed `direct_rows` chunks counted.
- `docs/safety-benchmark.md`: the full research workflow.
- `configs/benchmark_demo.yaml`: an offline demo benchmark (rule-based generator vs SMOTE) on the diabetes demo data.

### Fixed
- Copy check: "reference rows reproduced" was compared with a baseline measured on fewer rows, so a large synthetic set looked like it reproduced training rows (example: 1,000 fresh rows vs 100 audit rows scored 0.80). The chance rate is now scaled to the synthetic sample's size (same example: 0.996).
- Copy check: comparing reference and audit rows failed when a column was all-empty in one table and text in the other.
- Copy check against the full public dataset: when that dataset also contains the audit rows, the chance baseline was about 100%, so copying the source went almost unpenalized (SMOTE demo: 0.898). Those rows are now left out of the reference for that check (SMOTE demo: 0.376).

### Changed
- Model-written code now runs under the runtime audit by default (`sandbox: audit`) and scripts with high-severity findings are not run (`code_policy: block`). Set `sandbox: none` and `code_policy: warn` for the previous behaviour.

## 0.2.0 (2026-11-19) - few-shot from example data

### Added
- `profile_data.py`: profile example data from CSV, TSV, pasted text (markdown, tab, comma, semicolon, pipe, aligned) or XLSX (one table per sheet); prints column summaries, likely keys and foreign keys, derived columns, strong correlations, and warnings about sample size, mostly-empty columns and possibly personal columns; `--export` and `--holdout` write normalised CSVs with a held-out part for evaluation.
- `backends/dataio.py` reader; the `few_shot` config now accepts a folder or a single file, including XLSX.
- `SKILL.md` workflow for example data given in a session: privacy confirmation, few-shot not copying, the sample wins over the domain profile, honest size limits, holdout evaluation.
- LLM prompts state that the real-data reference wins over the domain profile; `run.py` warns when both are set and records it in `run_log.json`.
- Flags and small integer codes are summarised as category mixes (class balance is visible).
- `docs/example-data.md`; `openpyxl` as an optional dependency; 12 new offline tests (38 in total).

### Fixed
- Key detection in `profile_data.py` assumed the `object` dtype and found no keys under pandas 3, which uses a dedicated string dtype. Found by CI; the suite now passes on pandas 2.3.3 and 3.1.1.

### Known limitations
- Tested only with constructed samples, not real datasets; legacy `.xls` is not supported.

## 0.1.0 (2026-11-19) - initial release

First public version.

### Added
- Agent skill definition (`SKILL.md`) with a seven-step process and rules for reproducible, validated synthetic data.
- Config-driven runner (`run.py`) with swappable backends: `rules`, `anthropic_llm`, `openai_llm`, `openai_compat`, `sdv`.
- LLM write-generator mode with a repair loop, plus direct-rows mode; cost guards (`max_calls`, `max_total_tokens`, `max_repairs`).
- API keys read from a named environment variable; pasted keys are rejected; generated code runs with secrets stripped from its environment.
- Few-shot context from real data (`stats` or `rows` mode) with an explicit acknowledgement required for sending real rows to a hosted model.
- Train/sample workflow for Gaussian copula, CTGAN and TVAE (`train.py`): rebuilt primary and foreign keys, derived columns, held-out evaluation, loss logging.
- Evaluator (`evaluate.py`): column shapes, pair trends, C2ST, TSTR utility, DCR privacy with exact-copy rate, coverage and validity, integrity, composite score, and a comparison leaderboard.
- Domain profiles: `health_ehr`, `biomedical_omics`, `exercise_wearables`.
- Generic validator (`scripts/validate.py`) and a seeded generator template.
- 26 offline unit tests; worked diabetes classification example.

### Known limitations
- Offline tests pass in CI on Linux (Python 3.11, 3.13) and Windows (3.13); SDV training was tested only on Windows with Python 3.13; no real LLM calls or real datasets yet.
- No evaluator metrics yet for gene-by-sample matrices or time series.
- GAN training is not byte-reproducible; saved models are pickles.
