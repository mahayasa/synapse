#!/usr/bin/env python3
"""Install the Synapse skill (the agent/ folder) for an AI coding assistant.

    python install_skill.py --tool claude              # ~/.claude/skills/synapse
    python install_skill.py --tool codex               # ~/.agents/skills/synapse
    python install_skill.py --tool claude --project .  # <project>/.claude/skills/synapse
    python install_skill.py --dest D:/somewhere/skills # any skills folder
    python install_skill.py --tool codex --link        # symlink instead of copy (edits show up live)

The folder is installed as `synapse`, matching `name: synapse` in SKILL.md (the Agent Skills
format expects the folder name and the skill name to match). Restart the assistant afterwards.

Codex's documentation names two locations (.agents/skills and .codex/skills); this script uses
.agents/skills. If Codex does not list the skill, install with --dest ~/.codex/skills and check
the current Codex docs.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

AGENT = Path(__file__).resolve().parent / "agent"
TARGETS = {"claude": ".claude/skills", "codex": ".agents/skills", "agents": ".agents/skills"}
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "out", "data", "models", "*.pkl", ".pytest_cache")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tool", choices=sorted(TARGETS), help="assistant to install for")
    ap.add_argument("--project", help="install into this project instead of your home folder")
    ap.add_argument("--dest", help="skills folder to install into (overrides --tool)")
    ap.add_argument("--link", action="store_true", help="symlink to agent/ instead of copying")
    ap.add_argument("--force", action="store_true", help="replace an existing installation")
    a = ap.parse_args()
    if not (a.tool or a.dest):
        ap.error("give --tool or --dest")
    base = Path(a.dest).expanduser() if a.dest else (Path(a.project) if a.project else Path.home()) / TARGETS[a.tool]
    target = base / "synapse"
    if target.exists() or target.is_symlink():
        if not a.force:
            sys.exit(f"{target} already exists; use --force to replace it")
        if target.is_symlink() or target.is_file():
            target.unlink()
        else:
            shutil.rmtree(target)
    base.mkdir(parents=True, exist_ok=True)
    if a.link:
        try:
            os.symlink(AGENT, target, target_is_directory=True)
        except OSError as e:
            sys.exit(f"could not create a symlink ({e}). On Windows, enable Developer Mode or run without --link.")
    else:
        shutil.copytree(AGENT, target, ignore=SKIP)
    print(f"Installed Synapse skill at {target}")
    print(f"Install its Python packages once: pip install -r \"{target / 'requirements.txt'}\"")
    print("Restart your assistant so it loads the skill.")


if __name__ == "__main__":
    main()
