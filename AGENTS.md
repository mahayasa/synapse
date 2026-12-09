# Working on the Synapse repository

Instructions for coding agents (Codex, Claude Code, Cursor, Copilot and others) that change this repository. To *use* Synapse to generate data, read [`agent/SKILL.md`](agent/SKILL.md) instead.

## Layout

| Folder | What it is | Depends on |
|---|---|---|
| `agent/` | The skill: `SKILL.md`, `AGENTS.md`, generation backends, evaluator (including the safety checks), sandbox, domain profiles, clinical rules, configs, docs. Installed on its own by copying the folder. | nothing in this repo |
| `benchmark/` | The research harness: `benchmark.py`, `augment.py`, `split_data.py`, `harness/` (augmentation, probes), benchmark configs and research docs. | `agent/` |
| `tests/` | Offline tests for both. `tests/paths.py` puts `agent/` and `benchmark/` on the import path. | both |
| `docs/` | Repository-level docs (roadmap). | |

## Rules

- **`agent/` must stay self-contained.** Nothing in `agent/` may import from `benchmark/` or read files outside `agent/`, because users install `agent/` alone. `benchmark/` may import from `agent/`.
- **Keep the skill tool-neutral.** `agent/SKILL.md` follows the Agent Skills format (`name`, `description` front matter) and must not depend on one assistant's tool names. `agent/AGENTS.md` points to `SKILL.md`; keep them consistent.
- **Never commit real data, outputs, models or keys.** `data/real/`, `out/`, `models/` and `*.pkl` are git-ignored; keep it that way.
- **Tests:** `python -m unittest discover tests` (offline, no API keys; about 5 minutes). Add a test with every change; check new metrics on constructed data with a known answer.
- **Docs:** update `agent/docs/` or `benchmark/docs/` and `CHANGELOG.md` with every user-visible change.
- **Commands** run from the repository root: `python agent/run.py ...`, `python benchmark/benchmark.py --config benchmark/configs/...`.
