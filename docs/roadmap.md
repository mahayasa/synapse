# Roadmap and known gaps

## Not yet tested

- The benchmark, leakage, subgroup, clinical-rule, augmentation, omics, time-series and code-safety features (unreleased) are tested offline on constructed data only.
- `sandbox: docker` end to end (the command is tested; a container run needs Docker running).

- Real LLM calls with any provider (all LLM behaviour is tested with fake clients).
- Real public datasets (all evaluation so far used generator-made data).
- SDV training outside Windows (CI covers the offline tests without sdv on Linux and Windows, not SDV training); GPU training and timing on larger data.

## Planned

- [x] **Real data wins over the domain profile** (v0.2.0): the LLM prompts and SKILL.md state the precedence, differences are listed in the hand-off, and `run.py` warns when both `domain_profile` and `few_shot` are set.
- [x] **Few-shot from example data** (v0.2.0): paste, CSV, TSV and XLSX, profile, holdout export ([example-data.md](../agent/docs/example-data.md)).
- [ ] **Few-shot validation on real datasets:** the feature is tested only with constructed samples; check how well profiles transfer on real public data.
- [ ] **Model adapter interface** so new GAN or diffusion models plug into the shared training pipeline ([extending.md](../agent/docs/extending.md)).
- [ ] **Hyperparameter tuning** with the evaluator as the objective (`tune.py`).
- [x] **Benchmark runner** (unreleased): `benchmark.py` runs models × prompting × modes × seeds, resumes, records failures, adds prompt-injection and repeatability probes ([safety-benchmark.md](../benchmark/docs/guide.md)).
- [x] **Omics evaluation metrics** (unreleased): library size, gene means, zero fraction, mean-variance trend, sample correlation, PCA structure, DE recovery.
- [x] **Time-series evaluation metrics** (unreleased): per-entity means and spread, autocorrelation, weekly pattern, DTW sequence shape, cross-variable correlation.
- [ ] **Sequential models:** SDV's sequential synthesizer (PAR) is not wired in for sensor time series.
- [ ] **Conditional sampling** (for example generate only a given diagnosis) for CTGAN.
- [x] **Leakage checks** (unreleased): copy check against prompt rows, training pool and full public source, and a membership-inference test ([evaluation.md](../agent/docs/evaluation.md#leakage-optional)).
- [x] **Subgroup metrics** (unreleased): representation, fidelity and TSTR utility per group ([evaluation.md](../agent/docs/evaluation.md#subgroups-optional)).
- [x] **Clinical-rule checker** (unreleased) with draft rule files for three domains; the rules still need clinician review.
- [x] **Augmentation runner** (unreleased): `augment.py`, real + synthetic across real-data fractions, calibration and subgroups.
- [x] **SMOTE baseline** backend (unreleased).
- [x] **Code safety** (unreleased): static scan, runtime audit, Docker sandbox, code policy.
- [x] **Reasoning-model output** cleaned; retries and provider options for OpenAI-compatible servers (unreleased).
- [x] **Data splitter** (unreleased): `split_data.py`.
- [ ] **Differential-privacy training** option.
- [ ] **Statistics helper** (mixed-effects models, critical-difference diagrams) on top of `results.csv`.
- [x] **Attribute-inference test** (unreleased).
- [ ] **LLM fine-tuning** (open-weight models on serialised rows) as a research benchmark arm.
- [ ] **Expert review** of the clinical, physiological and biological values in the domain profiles, with citations.
- [ ] **Packaging** (`pyproject.toml`) and a continuous-integration matrix across Python versions and platforms.

## Contributing to these

See [CONTRIBUTING.md](../CONTRIBUTING.md).
