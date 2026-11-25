# Reviewed declared labels (dataset release 0.16.1): results

18 November 2026. Protocol: `PROTOCOL.md`, written before scoring. Exploratory. Scripts: `setup/gcre_labels_reviewed_build.py` (cohort) and `setup/gcre_labels_reviewed_test.py` (scoring; `--verify` passed 106 checks). Outputs: `output/gcre_labels_reviewed_20261118/`.

Labels: `gcre_reviewed_groups.parquet` from the dataset workspace, sha256 `8c28f5fa…2d7e3c`. The review was rule-assisted and approved in bulk by the dataset owner; no person validated each label.

## Cohort

| Step | Recipes |
|---|---:|
| Export rows with a newly declared label | 1,724 |
| Dropped: not an eligible recipe | 33 |
| Dropped: under four KG ingredients | 145 |
| Dropped: family shares a key with a cohort recipe | 158 |
| **Cohort** | **1,388** (1,371 families, 88 sites) |

**The review added no new recipe.** All 1,388 were already in the earlier test cohort (`docs/GCRE_LABELS_V22_2026-11-18/`, 1,647 recipes), with the same label. The review removed 259 of the earlier recipes (abstained). The 336 export recipes that were not in the earlier cohort all fail an eligibility rule. The secondary split planned in the protocol is therefore empty.

By label: Tamil 564, Punjabi 397, Bengali 83, Andhra 69, Maharashtrian 60, Kerala 56, Gujarati 46, Rajasthani 45, Karnataka 37, Goan 31. One site contributes 305 recipes (subbuskitchen).

## Scores

Models trained on the paper's cohort only. 1,385 or 1,386 recipes scored per partition; all ten groups pass the 30-recipe rule. Query seed 12093092. Group-macro NDCG@20; 99% family-bootstrap intervals, 2,000 draws.

| Partition | F_new | F_ctrl | F_blind | F_new − F_blind | F_new − F_ctrl |
|---|---:|---:|---:|---|---|
| 12093021 | 0.7201 | 0.7179 | 0.6986 | +0.0215 [+0.0112, +0.0324] | +0.0021 [−0.0052, +0.0087] |
| 12093022 | 0.7168 | 0.7167 | 0.6908 | +0.0261 [+0.0160, +0.0361] | +0.0001 [−0.0071, +0.0071] |
| 12093023 | 0.7163 | 0.7140 | 0.6913 | +0.0250 [+0.0136, +0.0356] | +0.0023 [−0.0059, +0.0097] |
| 12093024 | 0.7211 | 0.7128 | 0.6968 | +0.0243 [+0.0134, +0.0342] | +0.0083 [+0.0017, +0.0144] |
| 12093025 | 0.7198 | 0.7178 | 0.6928 | +0.0270 [+0.0172, +0.0365] | +0.0019 [−0.0033, +0.0073] |
| Mean | 0.7188 | 0.7159 | 0.6940 | +0.0248 | +0.0030 |

- **Conditioning still helps on every partition.** F_new − F_blind is +0.0215 to +0.0270, every interval above zero. The earlier, unreviewed cohort gave +0.0211 to +0.0264.
- **Not every group is positive now.** Gujarati is slightly negative on three partitions (lowest −0.008) and Kerala on one (−0.006). These groups have 46 and 56 recipes. On the earlier cohort no group was negative.
- **Stages.** Linear: +0.0346 to +0.0392. Set model: +0.0155 to +0.0259. All intervals above zero.
- **The stronger linear model is again not established.** F_new − F_ctrl is +0.0001 to +0.0083, above zero on one of five partitions. Andhra is negative on four.

## Reading

Removing the 259 abstained recipes did not change the result. The label effect on recipes outside the paper's cohort is the same size with reviewed labels as with unreviewed ones, and the same size as inside the cohort (+0.0251 to +0.0281).

Limits:

- This is the same recipes scored a second time with a different query seed, not a new test.
- The review is rule-based. It is not independent evidence that the labels are right.
- Publishers overlap with training.
- Five partitions share one test cohort, so the rows are not independent.

## What the dataset update gives GCRE

- A citable public source for the labels (release 0.16.1) and a frozen export.
- 1,388 extra scorable recipes (6.6% of 21,108).
- No route to the large unlabelled part: the dataset's coverage report found that page cuisine fields were never stored separately, so labels for the other 194,898 recipes cannot be extracted without re-collection or paid labelling.

## Not done

- No manuscript version includes this result.
- No model was retrained with the new recipes in training.
