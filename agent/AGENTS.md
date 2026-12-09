# Synapse agent instructions

This folder is the **Synapse** skill: a synthetic-data agent for health and biomedical research.

The full instructions are in [`SKILL.md`](SKILL.md). Read it and follow it; it is the single source of truth. This file exists for tools that read `AGENTS.md` (for example Codex, Cursor, GitHub Copilot or Gemini CLI) but do not load `SKILL.md` on their own.

Rules that always apply, even before you open `SKILL.md`:

- **Synthetic only.** Never present generated data as real or as de-identified real data, and never as clinically or biologically valid.
- **Privacy first.** Before using real patient, genomic or location data, tell the user it will be sent to the provider of the assistant they are using and confirm they are allowed to share it. Offer to drop identifiers first.
- **No secrets in files.** Configs hold the *name* of an environment variable (`api_key_env`), never a key. Never ask for, print or store a key.
- **Reproducible.** Seeded generators only; the same seed and config give the same output.
- **Validate before hand-off,** and evaluate against real data when the user has it. Report every score group, not only the composite.
- **Run from the user's project.** Call scripts by path (`python <this folder>/run.py ...`) so data and outputs stay in the user's project.
