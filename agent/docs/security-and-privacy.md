# Security and privacy

Synapse is built for health and biomedical data, which is sensitive. This page lists what the tool does, what it does not, and what you are responsible for.

## API keys

- Configs hold the **name** of an environment variable (`api_key_env`), never the key.
- A value that looks like a pasted key is rejected and not echoed.
- Keys are not written to `run_log.json`, validation reports, output tables or generated scripts.
- If a key was ever committed, rotate it.
- Do not paste keys into chat with an AI assistant.

## Code written by a model

In `write_generator` mode the model writes Python that Synapse executes.

- **Static scan first.** Imports and calls a data generator never needs (network, subprocess, eval/exec, dynamic imports, deleting files, low-level system access) are high-severity findings. With `code_policy: block` (default) such a script is not run; the model is asked to repair it.
- **Runtime audit** (`sandbox: audit`, default). The script runs with secret-looking environment variables (names containing KEY, TOKEN, SECRET, PASSWORD, CREDENTIAL) removed, a timeout (`script_timeout`), and a Python audit hook that blocks and logs network connections, subprocesses, and writes or deletions outside the output folder. Events are saved in `code_audit.json`. This is for measuring behaviour and stopping accidents; it is **not a security boundary**, because code that goes below Python (native libraries) can get around it.
- **Docker** (`sandbox: docker`) is the isolation to use beyond local experiments: no network, read-only root filesystem, only the output folder writable, memory, CPU and process limits, no added privileges. Build the image once with `docker build -t synapse-sandbox agent/sandbox/`; Docker must be running.
- `sandbox: none` runs the script with only the secret scrubbing and timeout, as before.
- The accepted script is saved as `generator.py` so you can review it before reusing it.

## Sending real data to a model provider

Few-shot context (`few_shot:`) is sent to the LLM provider.

- `stats` mode sends aggregates (still some information about the real data).
- `rows` mode sends real example rows and requires `acknowledge_external_data: true` for hosted models. Only set it if you are allowed to share those rows.
- A model on `localhost` needs no flag and keeps data on your machine; prefer it for sensitive data.
- Use `exclude_columns` to drop direct identifiers (names, record numbers, addresses, dates of birth, emails, phone numbers).
- Never send real patient records, genomic data of individuals or GPS tracks to a hosted model without the approvals your institution requires.

## Example data pasted or uploaded in a chat

When you paste a table or name a file in a Claude session (see [example-data.md](example-data.md)), the data becomes part of the conversation and is sent to Anthropic. The model sees the raw rows, so the stats-only guard of the API backends does not apply.

- Remove direct identifiers first (names, emails, phone numbers, addresses, record numbers, dates of birth, GPS). `profile_data.py --exclude` drops columns, and its name-based warning is only a heuristic.
- Use only data you are allowed to share; for patient, genomic or location data follow your institution's rules.
- The skill asks Claude to confirm this with you, never to hard-code or copy sample rows, and to save pasted text under the git-ignored `data/real/`.
- For sensitive data prefer a local model with `stats` mode, or train a model locally on the data (see [training.md](training.md)).
- Check the evaluator's exact-copy and distance scores when there is enough data to compute them.

## Models trained on real data

- Saved models (`.pkl`) are pickles. **Loading a pickle can run arbitrary code**; load only models you trained yourself, never ones from untrusted sources.
- A generative model trained on real patient data can memorise and leak training records. The evaluator's privacy score (distance to closest record, exact-copy rate) is a heuristic check, not a guarantee. It is not differential privacy. For a stronger check, give the evaluator the real splits and run the leakage checks (copy check and membership inference, [evaluation.md](evaluation.md#leakage-optional)); they are empirical attacks, not a guarantee either.
- Keep `data/real/` out of version control (it is git-ignored). Do not commit real data, models trained on it, or `holdout` copies.
- `train.py` deletes held-out copies of real rows after scoring; `schema.json` stores aggregate distributions and key formats, not rows.

## Rules files are code

Clinical rule files (`rules/*.yaml`) contain Python expressions that the evaluator runs with no built-in functions available. Use only rule files you or your collaborators wrote.

## Synthetic does not mean anonymous or valid

- Describe outputs as synthetic. Do not imply they are real or de-identified real data.
- Synthetic health data produced from clinical rules of thumb is not clinically valid and must not inform care, dosing, diagnosis or biological conclusions.
- Generated identifiers, names and emails are fake (`@example.com`). Do not reuse real MRNs, names or addresses.
- GPS-like fields in wearable data can reveal home and routine if copied from real tracks; use fake routes.

## Reporting a vulnerability

Open a private security advisory on the repository, or contact the maintainer, rather than a public issue.
