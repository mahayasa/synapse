<p align="center">
  <img src="assets/synapse-icon.png" alt="Synapse icon" width="140">
</p>

<h1 align="center">Synapse: A Tabular Synthetic Data Agent</h1>

**Synthetic data agent for health and biomedical research (EHR, RNA-seq, wearables).** Synapse is a config-driven agent skill and Python toolkit that generates, trains, validates and evaluates synthetic datasets, and lets you swap the generator between rule-based code, large language models and classical machine-learning models (CTGAN, TVAE, Gaussian copula) so they can be benchmarked against each other.

> **Status: research prototype (v0.2.0).** Everything here is tested offline with fake LLM clients and generator-made data. Real LLM calls and real clinical, genomic or wearable datasets have not been tested yet. Synthetic data produced by Synapse is **not** real patient data and must not be used for medical or biological conclusions.

## Why

Comparing synthetic-data generators fairly is hard: they need the same schema, the same validation and the same quality metrics. Synapse provides one harness where the model and the API-key variable are configuration, quality is measured against real data with standard methods, and the domain knowledge (EHR, RNA-seq, wearables) is kept in editable reference files.

## Features

- **Swappable backends:** rule-based generator, Claude (Anthropic), OpenAI and any OpenAI-compatible server (DeepSeek, Qwen, Kimi, Ollama, vLLM, OpenRouter), SDV models (Gaussian copula, CTGAN, TVAE) and a SMOTE baseline. Reasoning output (`<think>` blocks) is cleaned. See [docs/backends.md](agent/docs/backends.md).
- **LLM agent loop:** the model writes a seeded generator script, Synapse runs and validates it, and errors are fed back for repair. Cost guards limit calls, tokens and repairs.
- **Few-shot from your own example data:** paste a table into the chat, or point Synapse at a CSV, TSV or Excel (XLSX) file. A profile of the sample (types, ranges, category mixes, missingness, correlations, keys, derived columns, size and privacy warnings) guides the generator, and a held-out part can be used to evaluate it. For API backends the same data goes in through a `few_shot` config with privacy guards. See [docs/example-data.md](agent/docs/example-data.md).
- **Train, then sample:** fit CTGAN/TVAE/Gaussian copula once on real data, save the model, and sample any size later without the real data. Keys, foreign keys and derived columns are rebuilt so integrity holds by construction. See [docs/training.md](agent/docs/training.md).
- **Evaluator:** fidelity (column shapes, pair trends, C2ST), utility (TSTR), privacy (distance to closest record and exact-copy rate), coverage and validity, and integrity, plus a leaderboard to compare runs. See [docs/evaluation.md](agent/docs/evaluation.md).
- **Safety benchmark:** leakage checks (copies of prompt rows, training rows and public datasets; membership and attribute inference), subgroup metrics, clinical-rule checks, an augmentation experiment with calibration, code-safety scanning and sandboxing of model-written code, prompt-injection and repeatability probes, metrics for RNA-seq matrices and time series, and one command to run many models × prompt settings × seeds. See [docs/safety-benchmark.md](benchmark/docs/guide.md).
- **Health and biomedical domain profiles:** EHR and disease classification, gene-level RNA-seq, and exercise and wearable data. See [docs/domains.md](agent/docs/domains.md).
- **One skill for any assistant:** `agent/` follows the Agent Skills format (`SKILL.md`) used by Claude Code and Codex, with an `AGENTS.md` for tools that read that instead. Install it with `python install_skill.py`.
- **Two parts:** `agent/` is the skill you install and use; `benchmark/` is the research harness that compares models with it.

## Quick start

Requirements: Python 3.11+ (developed on Python 3.13 on Windows; CI also runs Python 3.11 and 3.13 on Linux). Commands run from the repository root.

```bash
git clone https://github.com/mahayasa/synapse.git
cd synapse
pip install -r agent/requirements.txt            # numpy, pandas, scipy, scikit-learn, pyyaml
# optional, only for the backends you use:
pip install -r agent/requirements-optional.txt   # anthropic, openai, sdv (sdv pulls in PyTorch), openpyxl (.xlsx)
```

Generate data with the rule-based backend (no model, no key) and validate it:

```bash
python agent/run.py --config agent/configs/rules.yaml --out out/demo
```

Run the offline test suite:

```bash
python -m unittest discover tests
```

Score synthetic data against real data, or compare several runs:

```bash
python agent/evaluate.py --real data/real --synthetic out/run_a out/run_b --labels claude ctgan
```

Train a classical model on real data, then sample from it:

```bash
python agent/train.py --config agent/configs/ctgan.yaml
python agent/run.py   --config agent/configs/ctgan.yaml
```

Use an LLM backend (the config names the environment variable that holds your key, never the key itself):

```bash
# PowerShell:  $env:ANTHROPIC_API_KEY = "..."
# bash:        export ANTHROPIC_API_KEY="..."
python agent/run.py --config agent/configs/anthropic.yaml
```

Profile your own example data (CSV, TSV, pasted text or XLSX) and keep a part back for evaluation:

```bash
python agent/profile_data.py data/real/my_patients.xlsx --exclude name email
python agent/profile_data.py data/real/my_patients.xlsx --export data/real/prepared --holdout 0.3
python agent/evaluate.py --real data/real/prepared/holdout --synthetic out/run_a
```

Run the research benchmark (offline demo, needs `sdv`):

```bash
python benchmark/split_data.py ../diabetes-demo/data/diabetes.csv --out data/real/demo --stratify outcome --seed 0
python benchmark/benchmark.py --config benchmark/configs/benchmark_demo.yaml
```

A complete worked example (a small diabetes classification table) is in [agent/examples/diabetes_classification/](agent/examples/diabetes_classification/).

## Install the skill

`agent/` is the skill. One folder serves every assistant that reads Agent Skills (`SKILL.md`); its `AGENTS.md` points tools that read `AGENTS.md` to the same instructions.

```bash
python install_skill.py --tool claude                # Claude Code: ~/.claude/skills/synapse
python install_skill.py --tool codex                 # Codex: ~/.agents/skills/synapse
python install_skill.py --tool claude --project .    # for one project only: ./.claude/skills/synapse
python install_skill.py --dest <any skills folder>   # other assistants
```

The skill is installed as a folder named `synapse` (matching `name: synapse`). Add `--link` to symlink instead of copy, so edits in `agent/` show up at once. Install the packages once with `pip install -r <installed folder>/requirements.txt`, then restart the assistant. Codex documents two skill locations (`.agents/skills` and `.codex/skills`); if Codex does not list the skill, use `--dest ~/.codex/skills` and check its current docs.

Then ask in a new session, for example "generate a small diabetes classification table" (in Claude Code also `/synapse ...`). See [agent/docs/getting-started.md](agent/docs/getting-started.md).

**How the data is produced in a session.** The assistant designs and writes a seeded generator script from the domain profile (and from your example data, if you give any) and runs it on your machine. The numbers come from that code, not from the model typing rows, so the same script and seed give the same file. The quality depends on the model that writes the script and on the knowledge it brings. Other generators, such as another LLM or CTGAN/TVAE trained on your real data, are selected through a config; see [agent/docs/backends.md](agent/docs/backends.md).

**Use your own example data.** Paste a table into the chat, or give the path of a CSV, TSV or XLSX file ("generate data like `data/real/my_patients.xlsx`"). The assistant profiles the sample, uses it as few-shot guidance (the sample wins over the built-in domain profile, and it never copies your rows), and evaluates against it when there is enough data. Pasted or uploaded data is sent to the provider of the assistant you use as part of the chat, so remove identifiers first and only use data you are allowed to share. Details: [agent/docs/example-data.md](agent/docs/example-data.md).

## How it fits together

```mermaid
flowchart LR
    C[config.yaml] --> R[run.py]
    R --> B{backend}
    B -->|rules| G1[seeded generator script]
    B -->|LLM| G2[model writes generator + repair loop]
    B -->|sdv| G3[saved CTGAN / TVAE / copula model]
    G1 --> O[CSV tables]
    G2 --> O
    G3 --> O
    O --> V[validate.py: PK, FK, ranges]
    O --> E[evaluate.py vs real data]
    P[references/*.md domain profiles] -.-> G2
    S[example data: paste, CSV, TSV, XLSX] --> PD[profile_data.py]
    PD -.->|profile| G2
    PD -->|holdout| E
    F[few_shot config] -.-> G2
    T[train.py on real data] --> G3
```

More detail: [docs/architecture.md](agent/docs/architecture.md).

## Repository layout

```
synapse/
├── agent/                  # THE SKILL: install this folder (python install_skill.py)
│   ├── SKILL.md            # instructions in the Agent Skills format (Claude Code, Codex, ...)
│   ├── AGENTS.md           # pointer to SKILL.md for tools that read AGENTS.md
│   ├── run.py              # config-driven runner
│   ├── train.py            # train a classical model on real data
│   ├── evaluate.py         # score synthetic vs real (incl. leakage, subgroups, clinical rules), compare runs
│   ├── profile_data.py     # profile example data (CSV/TSV/pasted/XLSX) for few-shot
│   ├── backends/           # rules, LLM (Anthropic/OpenAI/compatible), SDV, SMOTE, sandbox, few-shot, data reader
│   ├── evaluation/         # metrics: fidelity, utility, leakage, subgroups, clinical rules, omics, time series
│   ├── rules/              # clinical rule files (drafts, need clinician review)
│   ├── sandbox/            # Dockerfile for isolating model-written code
│   ├── scripts/            # generator template and validate.py
│   ├── references/         # domain profiles: health_ehr, biomedical_omics, exercise_wearables
│   ├── configs/            # example configs for each backend
│   ├── examples/           # worked example
│   └── docs/               # skill documentation
├── benchmark/              # THE RESEARCH HARNESS: compares models using agent/
│   ├── benchmark.py        # models x prompting x modes x seeds, results.csv, leaderboard.md
│   ├── augment.py          # augmentation experiment: real + synthetic, tested on real holdout
│   ├── split_data.py       # split real data into train / audit / reference / holdout
│   ├── harness/            # augmentation and behaviour probes (injection, repeatability)
│   ├── configs/            # benchmark_example.yaml, benchmark_demo.yaml
│   └── docs/               # guide.md (how to run the study), plan.md (research design)
├── tests/                  # offline tests for both parts
├── docs/roadmap.md
├── install_skill.py        # install agent/ for Claude Code, Codex or another assistant
├── AGENTS.md, CLAUDE.md    # rules for coding agents working on this repository
└── README.md, CHANGELOG.md, CONTRIBUTING.md, LICENSE
```

## Documentation

| Document | Contents |
|---|---|
| [Getting started](agent/docs/getting-started.md) | Install, first runs, use as a skill, troubleshooting |
| [Backends and configuration](agent/docs/backends.md) | Every config key, API keys, few-shot, cost guards |
| [Example data (few-shot)](agent/docs/example-data.md) | Paste or upload CSV/TSV/XLSX, the profile, holdout evaluation, privacy |
| [Training classical models](agent/docs/training.md) | Train/sample workflow, key handling, derived columns |
| [Evaluation](agent/docs/evaluation.md) | Metric definitions, how to read scores, caveats |
| [Domain profiles](agent/docs/domains.md) | The three profiles, real data vs profile, adding a domain |
| [Security and privacy](agent/docs/security-and-privacy.md) | Keys, sandboxing, pickles, sensitive data |
| [Architecture](agent/docs/architecture.md) | Data flow and module responsibilities |
| [Extending](agent/docs/extending.md) | Adding a backend (GAN, diffusion) |
| [Safety benchmark guide](benchmark/docs/guide.md) | Full research workflow: splits, models, benchmark file, augmentation, code safety, analysis |
| [Benchmark plan](benchmark/docs/plan.md) | Research design for comparing generators |
| [Roadmap](docs/roadmap.md) | Known gaps and next steps |

## Limitations

- Offline tests pass in CI on Linux (Python 3.11, 3.13) and Windows (3.13) without sdv. SDV training was tested only on Windows with Python 3.13, using generator-made data. No real LLM calls, no real public datasets, no GPU timing yet.
- Few-shot from example data is tested offline with constructed samples only. A small sample teaches formats and rough distributions, not exact relationships, and cannot support a reliable evaluation.
- The safety-benchmark features (leakage, subgroups, clinical rules, augmentation, code safety, probes, omics and time-series metrics, benchmark runner) are tested offline on constructed data and fake model clients only. The clinical rule files are drafts that need clinician review. Docker isolation is tested as a command, not yet run end to end.
- Classical models are not byte-reproducible; saved models are pickles.
- The privacy score is a distance heuristic, not a formal guarantee.
- Clinical and physiological values in the domain profiles are rules of thumb and have not been checked against sources.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

MIT, see [LICENSE](LICENSE).
