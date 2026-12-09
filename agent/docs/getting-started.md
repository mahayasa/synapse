# Getting started

Commands below run from the root of the Synapse repository, where the skill is the `agent/` folder. If you only have the installed skill, replace `agent/` with the folder you installed it to, and run from your own project folder so data and outputs stay there.

## Requirements

- Python 3.11 or newer (developed on Python 3.13 on Windows; CI runs Python 3.11 and 3.13 on Linux and 3.13 on Windows).
- Core packages: `numpy`, `pandas`, `scipy`, `scikit-learn`, `pyyaml` (`pip install -r agent/requirements.txt`).
- Optional, per backend: `anthropic`, `openai`, `sdv` (`pip install -r agent/requirements-optional.txt`). `sdv` installs PyTorch and is a large download.

## Install

```bash
git clone https://github.com/mahayasa/synapse.git
cd synapse
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1      bash: source .venv/bin/activate
pip install -r agent/requirements.txt
python -m unittest discover tests
```

All tests should pass. Tests that need `sdv` are skipped if it is not installed.

## First run: rule-based backend

The `rules` backend needs no model and no key. It runs the seeded template in `agent/scripts/generator_template.py`:

```bash
python agent/run.py --config agent/configs/rules.yaml --out out/demo
```

Output in `out/demo/`:

| File | Contents |
|---|---|
| `customers.csv`, `products.csv`, `orders.csv` | The generated tables |
| `run_log.json` | Backend, seed, rows, timing, validation result |
| `validation_report.txt` | PK, FK, range and not-null checks |

Run the command twice with the same seed: the CSVs are byte-identical.

## Run with an LLM

1. Install the package: `pip install anthropic` (or `openai`).
2. Set the key in your own shell. The config only names the variable:
   ```bash
   # PowerShell:  $env:ANTHROPIC_API_KEY = "..."
   # bash:        export ANTHROPIC_API_KEY="..."
   ```
3. Run: `python agent/run.py --config agent/configs/anthropic.yaml`

The model writes a generator script, Synapse runs and validates it, and any error is sent back for repair (up to `max_repairs`). The accepted script is saved as `generator.py` in the output folder so the run can be reproduced without the model.

For a local model, use `agent/configs/openai_compat.yaml` with an Ollama or vLLM server and no key. See [backends.md](backends.md).

## Use your own example data

Paste a table into an assistant session or give a CSV, TSV or XLSX path, or profile it yourself:

```bash
pip install openpyxl    # only for .xlsx
python agent/profile_data.py data/real/my_patients.xlsx --exclude name email
```

See [example-data.md](example-data.md) for the profile, the holdout evaluation workflow and the privacy rules.

## Train a classical model on real data

```bash
pip install sdv
python agent/train.py --config agent/configs/ctgan.yaml    # fit once, save to model_dir
python agent/run.py   --config agent/configs/ctgan.yaml    # sample from the saved model
```

Put your real CSVs in `data/real/` (git-ignored). See [training.md](training.md).

## Evaluate against real data

```bash
python agent/evaluate.py --real data/real --synthetic out/run_a out/run_b --labels claude ctgan
```

See [evaluation.md](evaluation.md).

## Use as a skill (Claude Code, Codex and others)

The `agent/` folder is the skill. It follows the Agent Skills format (`SKILL.md` with `name` and `description`), which Claude Code and Codex both read; its `AGENTS.md` points tools that read `AGENTS.md` to the same instructions. Install it from the repository root:

```bash
python install_skill.py --tool claude                # ~/.claude/skills/synapse
python install_skill.py --tool codex                 # ~/.agents/skills/synapse
python install_skill.py --tool claude --project .    # one project: ./.claude/skills/synapse
python install_skill.py --dest <skills folder>       # any other assistant
```

The folder is installed as `synapse`, matching `name: synapse`. Install the packages once with `pip install -r <installed folder>/requirements.txt`. Assistants load skills when a session starts, so start a new session. Then ask in plain language, for example "generate a small diabetes classification table" (in Claude Code you can also type `/synapse` followed by the request). The assistant follows `SKILL.md`: it loads the matching domain profile, designs the schema, generates, validates, and reports.

Codex documents two skill locations (`.agents/skills` and `.codex/skills`). If Codex does not list the skill, install with `--dest ~/.codex/skills` and check the current Codex docs.

In Claude.ai, zip the installed `synapse` folder (with `SKILL.md` at its top level) and upload it under Settings, Capabilities, Skills (requires a plan with Skills and code execution).

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `error: pip install anthropic` | Optional package missing; install it |
| `Environment variable ... is not set` | Set the variable named in `api_key_env` in your shell |
| `api_key_env must be an environment variable NAME` | You pasted a key into the config. Remove it and rotate the key if it was ever committed |
| `sdv backend needs ... real_data` | Conventional models cannot learn from a description; provide real CSVs or use another backend |
| CTGAN crashes with `_posixsubprocess` on Windows | The runner sets `JOBLIB_MULTIPROCESSING=0` automatically; if you run the library directly, set it yourself |
| Skill not found | Start a new session; check the folder is `<skills folder>/synapse/SKILL.md` (for Claude Code `~/.claude/skills/synapse/SKILL.md`; for Codex see above) |
