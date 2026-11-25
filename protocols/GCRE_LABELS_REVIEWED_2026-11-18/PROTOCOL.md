# Reviewed declared labels (dataset release 0.16.1): cohort and test protocol

18 November 2026. Written before any score on this cohort was computed. Exploratory.

## Why

The dataset workspace produced a frozen export of group labels for GCRE after a review of the pending proposals:

`gcre_reviewed_groups.parquet` (IndicRecipeNutri release 0.16.1 reviewed-label export), sha256 `8c28f5faa1934e2c8c9b24f2df7db5d7b1ee37e06f5178ae9422f342fa2d7e3c`, 22,832 rows: 21,108 with `label_source = original` and 1,724 with `label_source = declared_v2`.

The earlier test (`docs/GCRE_LABELS_V22_2026-11-18/`) used the unreviewed proposals with my own exact-match rule. This protocol repeats that test on the reviewed labels.

## What the review was

Per the dataset release receipts: rule-assisted assistant recommendations, approved in bulk by the dataset owner. `independent_human_semantic_validation` is false. Of 4,989 recipes, 4,191 were accepted and 798 abstained. The labels are therefore reviewed by rule, not validated by a person reading each page.

## Known before scoring

- 1,388 of the 1,647 recipes in the earlier test cohort are in the export with the same label. **They were already scored once** (query seed 12093091). This test is not independent of the earlier one.
- 259 earlier-cohort recipes are not in the export. 336 export recipes were not in the earlier cohort; their eligibility is not yet known.
- No score of any kind has been computed on the 336.

## Inputs

- Labels: `group_label` of the export rows with `label_source = declared_v2`. No mapping of my own is applied.
- Recipes, ingredients, eligibility flags and duplicate keys: the frozen v21 snapshot and crosswalk used by `setup/gcre_partition_data.py`.

## Test cohort

Same rule as the earlier protocol. A recipe enters if it is not in the paper's cohort, is a recipe, is not reference-derived, does not take its ingredients from title evidence, and has at least four KG ingredients. Families are formed by exact ingredient set, `dup_family_id` and crosswalk cluster. A whole family is dropped if any member shares a key with a cohort recipe. Each cohort row records whether it was in the earlier test cohort.

## Scoring

`setup/gcre_indian_sites_test.py::one`, unchanged, for each of the five partitions; models trained on the paper's cohort only. Query seed **12093092**. Four ingredients in the partition vocabulary are needed; a group is scored with at least 30 such recipes.

Reported per partition: group-macro NDCG@20 of F_new, F_ctrl and F_blind; F_new − F_blind and F_new − F_ctrl with 99% family-bootstrap intervals (2,000 draws); the linear and set-model stage contrasts. No p-value, no gate.

Secondary, from the saved per-query arrays: the plain per-recipe mean of F_new − F_blind and F_new − F_ctrl, separately for recipes that were in the earlier cohort and recipes that were not, with counts. No interval; descriptive only.

## Limits fixed in advance

- Not independent of the earlier test (1,388 shared recipes).
- Labels are rule-reviewed, not human-validated.
- Publishers overlap with training.
- The corpus was inspected throughout the study; this is not a confirmation.
- Results are not added to any manuscript version by this protocol.
