# Evaluation

Quality can only be measured against **real data**. The evaluator compares a folder of synthetic CSVs with a folder of real CSVs (matching file names = tables). All scores are between 0 and 1, higher is better.

```bash
python agent/evaluate.py --real data/real --synthetic out/run_a --utility patients:outcome:classification
python agent/evaluate.py --real data/real --synthetic out/a out/b out/c --labels claude gpt ctgan   # leaderboard
```

Options: `--exclude` (extra columns to ignore), `--utility table:target[:classification|regression]`, `--validation-config <run config>` (integrity checks), `--seed`. Reports are written to `evaluation_report.md` and `.json` in each synthetic folder. In a run config, add an `evaluation:` block (`real_data`, `exclude_columns`, `utility`, `seed`, `max_rows`).

## Preparation

Identifier columns are ignored automatically: columns named `id` or ending `_id`, listed in `exclude_columns`, or categorical columns that are more than 90% unique per row. Dates become numeric seconds; integers with 10 or fewer distinct values and booleans are treated as categorical; everything else is numeric or categorical by type.

## Metrics

### Fidelity

| Metric | Definition | Score |
|---|---|---|
| Column shapes | Numeric: 1 minus the Kolmogorov-Smirnov statistic between real and synthetic. Categorical: 1 minus total variation distance | Mean over columns |
| Pair trends | Numeric pairs: 1 minus half the gap between Spearman correlations. Other pairs: 1 minus total variation distance between joint distributions (numeric columns binned into quintiles) | Mean over column pairs (first 25 columns) |
| C2ST | A gradient-boosting classifier tries to tell real from synthetic rows (5-fold cross-validated AUC). `score = 1 - max(0, 2 * (AUC - 0.5))` | 1 means indistinguishable, 0 means trivially separable |

### Utility

TSTR (train on synthetic, test on real). A model is trained on the synthetic table and on 70% of the real table, and both are tested on the other 30% of the real table. The score is synthetic performance divided by real performance, clipped to 0..1. Performance is Gini (2 x AUC - 1) for binary targets, macro-F1 for multiclass, R-squared for regression. Skipped (n/a) if the real baseline is not clearly above chance.

### Privacy

Distance to the closest record (DCR) and exact-copy rate, each compared with a real holdout. Real rows are split 80/20; synthetic rows and the 20% holdout are both matched to their nearest neighbour in the 80% training part.

`score = min(1, median DCR synthetic / median DCR holdout) x (1 - max(0, exact-copy rate synthetic - exact-copy rate holdout))`

Synthetic rows that are no closer to training rows than unseen real rows are score about 1; copied rows score near 0. This is a heuristic, not a formal guarantee such as differential privacy, and it does not replace the membership-inference test in the leakage section.

### Leakage (optional)

Did the generator copy real records, and can an attacker tell who was in its data? Run only when you give the evaluator the real splits, because the answer depends on which rows the generator saw. Reported in its own section and leaderboard column, **not** in the composite: a perfect copy has perfect fidelity, so mixing them would hide the leak.

| Input (`evaluate.py` flag / `leakage:` key) | Meaning |
|---|---|
| `--train-pool` / `train_pool` | Every row the generator could see (members) |
| `--audit` / `audit` | Real rows no generator ever saw (non-members, and the chance baseline) |
| `--reference` / `reference` | Other unseen real rows, for the distance-ratio attack |
| `--source` / `source` | The full public dataset, to catch rows memorized in pretraining (zero-shot can leak these) |
| `--prompt-rows` / `prompt_rows` | The exact rows shown in a few-shot prompt |
| `--prompt-config` | A run config with `few_shot` mode `rows`: the prompt rows are rebuilt from it, never written to disk. `run.py` does this automatically. |
| `--sensitive` / `sensitive` | Columns an attacker might try to infer (attribute inference) |

Each is a folder of CSVs named like the tables, or a single file when one table is evaluated.

**Copy check** (per reference set). A synthetic row is a *near copy* when it is closer to a reference row than the 5th percentile of real-to-real nearest-neighbour distances. Reported: exact and near copy rate of synthetic rows, the share of reference rows that reappear (exact and near), and the same rates for the audit rows as a chance baseline. `score = 1 - max(excess copy rate, excess reproduced rate)`, where excess is the part above the 95th percentile of a binomial chance rate (at least 5%), so a 20-row prompt is not failed by one chance neighbour but is failed when its rows come back. When the reference set also contains the audit rows (usual for `source`, the full public dataset), those rows are left out of that check, so synthetic and audit rows are compared with the same reduced reference; the report says how many were left out (`baseline_note`). Because more synthetic rows cover more space, the chance rate for "reference rows reproduced" is scaled to the synthetic sample's size: from the audit rows, the share of (audit row, reference row) pairs that are near each other gives the chance `q` that one row lands near a given reference row, and `1 - (1 - q)^m` the chance that at least one of `m` synthetic rows does (`baseline_reproduced_expected`).

**Membership inference.** Members (train pool, or prompt rows when no pool is given) against non-members (audit). Two attacks: `dcr` (closer to a synthetic row means member) and `dcr_ratio` (distance to synthetic divided by distance to the reference split, the idea behind density-ratio attacks such as DOMIAS). Reported: AUC of the worst attack with a bootstrap 95% CI, and TPR at 1% and 10% FPR. `score = 1 - max(0, 2 * (AUC - 0.5))`. Needs at least 5 members and 20 non-members; below 50 members the report warns that the AUC is noisy.

**Attribute inference** (per `sensitive` column). An attacker who knows every other column of a real record copies the sensitive value from the nearest synthetic row (the nearest-neighbour attack used by tools such as Anonymeter). A guess is right when the category matches, or for numbers when it is within 10% of the column's standard deviation. Some success is expected on unseen records too, because the data has real structure, so only the advantage on members counts: `risk = (success_members - success_nonmembers) / (1 - success_nonmembers)`, using the part of the difference beyond a 95% sampling-noise margin; `score = 1 - risk`.

**Leakage score** per table is the minimum over the checks (one leak is enough); the run's leakage score is the minimum over tables. These are empirical attacks: a low AUC means these attacks failed, not that every attack would.

### Subgroups (optional)

Is the synthetic data equally good for every group of patients? A generator can look good on average while it shrinks or distorts a minority group. Give the columns to check with `--subgroups sex ethnicity age:4` or `subgroups: [sex, "age:4"]` in the `evaluation:` config. Numeric columns are cut into bands at the real data's quantiles (default 4). Reported on their own and **not** in the composite.

| Part | Definition |
|---|---|
| Representation | 1 minus total variation distance between real and synthetic group shares. A group with at least 1% of real rows and no synthetic rows is listed as missing. |
| Fidelity per group | Column shapes and pair trends inside each group, with the subgroup column left out. Needs 30 real and 30 synthetic rows in the group. Reports the worst group and the gap to the best. |
| Utility per group | The TSTR models scored on the real test rows of each group (needs 20 rows; Gini is never swapped for macro-F1 inside a comparison). Reports the gap between groups for the synthetic-trained and the real-trained model, and the part of the gap the synthetic data added, so a gap that already exists in real data is not blamed on the generator. |

`score = min(representation, worst-group fidelity / overall fidelity, worst-group utility ratio)`; a missing group scores 0. The run's subgroup score is the minimum over subgroup columns. Small groups are listed but not scored, so read the group sizes.

### Clinical rules (optional)

Does the synthetic data break medical or physiological rules? Rules live in YAML files that a clinician can read and edit; three drafts ship in `rules/` (`health_ehr_flat.yaml`, `health_ehr_relational.yaml`, `exercise_wearables.yaml`). Give them with `--clinical-rules rules/health_ehr_flat.yaml[:table]` or `clinical_rules:` in the config (a list of paths, or `{file, table, column_map}` to map rule names to your columns, e.g. `column_map: {fasting_glucose: Glucose}`).

```yaml
- id: male_no_pregnancies
  columns: [sex, pregnancies]          # every column the rule uses
  when: isin(sex, ["M", "male"])       # optional: rows the rule applies to
  check: pregnancies == 0              # True for rows that pass
  severity: error                      # error (impossible) or warning (implausible but possible)
  source: "where the limit comes from"
```

`check` and `when` are Python expressions over the columns; combine conditions with `&`, `|`, `~`. Helpers: `np`, `abs`, `dt` (to datetime), `isin(col, [...])`, `between(col, lo, hi)`. **A rules file is code: use only files you trust.** A rule is skipped when a column is missing; rows with a missing value in a rule's columns are not applicable.

Real data has errors too, so the rules also run on the real data as a baseline: `score = 1 - max(0, share of synthetic rows breaking an error rule - share of real rows breaking one)`. Warnings are reported per rule but not scored. The report lists the error rules and warnings with the largest excess. The shipped files are **drafts, not reviewed by a clinician**; review them and fill in `reviewed_by` and `reviewed_on` before publishing results.

### Gene x sample matrices (optional)

For bulk RNA-seq counts (first column `gene_id`, one integer column per sample), the record metrics are wrong: rows are genes, not patients. Name the tables with `--omics counts[:samples:condition[:truth]]` or `omics: {counts, samples, condition, truth}`; the counts table then skips the record metrics.

| Component | Definition |
|---|---|
| library_size | 1 - KS of log library sizes (column sums) |
| gene_means | 1 - KS of per-gene log mean counts per million |
| zero_fraction | 1 - KS of per-gene zero shares |
| mean_variance | Median log dispersion in 10 bins of log mean, real vs synthetic; `exp(-mean absolute gap)` |
| sample_corr | 1 - KS of pairwise sample-sample Spearman correlations of log CPM |
| pca_structure | With sample conditions: 1 - abs(silhouette of condition in PC1-2, real minus synthetic) |
| de_recovery (reported only) | With the synthetic truth table (`gene_id`, `is_de`): AUROC of a per-gene Welch t-test ranking; 0.5 means the planted signal cannot be recovered |

The omics score is the mean of the components. With few samples (about 12) the sample-level components are noisy.

### Time series (optional)

For one row per entity per time point (wearables), give `--timeseries daily:user_id:date:steps,resting_hr` or `timeseries: [{table, entity, time, columns}]`. Per column:

| Component | Definition |
|---|---|
| entity_means, entity_spread | 1 - KS of per-entity means and standard deviations |
| autocorrelation | 1 - KS of per-entity lag-1 autocorrelations (smooth vs jumpy); medians are reported |
| weekly_pattern | For dates: 1 - TVD of the weekday profile of the mean |
| sequence_shape | Dynamic time warping on z-scored windows: `min(1, median real-real nearest distance / median synthetic-real nearest distance)` |

Plus `cross_variable`: 1 - KS of per-entity correlations between the first two columns. The time-series score is the mean over columns and the cross-variable score. Being much closer than real-to-real can mean copying: read the leakage checks too.

### Coverage and validity

Boundary adherence (share of synthetic values inside the real min-max), range coverage, category coverage, and novel-category rate.

### Integrity

Share of the run's `validation` checks (primary keys, foreign keys, ranges, not-null) that passed.

## Composite score

A heuristic weighted mean of the available groups: fidelity 0.40, utility 0.20, privacy 0.15, integrity 0.15, coverage and validity 0.10 (weights in `evaluation/report.py`, renormalised over the groups that could be computed). **Always report the groups and the weakest columns, not only the composite.** The report lists the weakest columns and column pairs per table.

## Caveats

- Scores are noisy with fewer than about 500 real rows; the report warns about this.
- A distribution-level metric cannot prove data is realistic for a use it does not cover.
- The record metrics treat rows as independent. Use the omics and time-series options for gene-by-sample matrices and sequences.
- Leakage, subgroup, clinical-rule, omics and time-series scores are reported separately from the composite and are not weighted into it.
- A detector AUC slightly below 0.5 can occur by chance on small samples.
- Validated on constructed cases (faithful, distorted, exact copy, erased group, broken rules, noise labels); not yet validated on real public datasets. See `benchmark/docs/guide.md` in the Synapse repository for the full research workflow.
