<div align="center">

# GCRE — Group-Conditioned Reconstruction Ensembles

**Ranking the missing ingredients of a partial recipe or dietary record, given the group it belongs to**

[![Code licence: Apache 2.0](https://img.shields.io/badge/code-Apache%202.0-blue.svg)](LICENSE)
[![Dataset DOI](https://img.shields.io/badge/dataset-10.5281%2Fzenodo.24242138-blue.svg)](https://doi.org/10.5281/zenodo.24242138)
[![Paper: under review](https://img.shields.io/badge/paper-under%20review-orange.svg)](#how-to-cite)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](#running-the-code)
[![Result files: JSON](https://img.shields.io/badge/results-aggregate%20JSON-2ea44f.svg)](results/)

[**Supplement (PDF)**](supplement/GCRE_supplement.pdf) ·
[**Results**](results/) ·
[**Code**](code/) ·
[**Protocols**](protocols/) ·
[**Data**](#data) ·
[**Cite**](#how-to-cite)

<br>

<img src="assets/fig1_gcre_overview.png" alt="GCRE and GCRE-E at inference" width="92%">

<sub><b>Figure 1.</b> GCRE and GCRE-E at inference for the recipe task. GCRE fuses three experts by fixed reciprocal-rank fusion, reranks the top 100 candidates with an out-of-fold boosted classifier and blends that order with the base order. GCRE-E fuses a group-shrunk EDLAE model and a conditioned attention model by validation-weighted fusion, with no reranker. Matrix tiles are schematic.</sub>

</div>

---

Supplement, aggregate result files and code for the paper

> **Group-Conditioned Reconstruction Ensembles for Dietary Intake and Recipe Ingredients**
> Hemprasad Y. Badgujar, Santosh P. Borde and Yogesh Gurav. Manuscript under review, 2026.

GCRE ranks the missing items of a partial recipe or dietary record when a **group label** (a regional cuisine, a state, a demographic group) is supplied with the query.

## Contents

- [Highlights](#highlights)
- [What GCRE is](#what-gcre-is)
- [Main results](#main-results)
- [Figures](#figures)
- [What is in this repository](#what-is-in-this-repository)
- [From a number in the paper to its result file](#from-a-number-in-the-paper-to-its-result-file)
- [Data](#data)
- [Running the code](#running-the-code)
- [Status of the results](#status-of-the-results)
- [How to cite](#how-to-cite)
- [Licence and provenance](#licence-and-provenance)

## Highlights

| | |
|---|---|
| **+0.0650** | GCRE over pooled EASE in group-macro NDCG@20; the 99% interval is above zero on all five partitions |
| **+0.0269** | GCRE with the supplied label over GCRE without it |
| **4 / 4** | frozen external tests where the conditioned model beats the label-blind one (Yummly, Food.com ×2, CulinaryDB) |
| **0.6939** | GCRE-E, the strongest system, with no reranker |

## What GCRE is

**Linear stage.** For each group $g$, a zero-diagonal linear model is fitted on that group's rows $X_g$ and shrunk toward the pooled model $B_0$:

$$\min_{B_g}\ \lVert X_g - X_g B_g\rVert_F^2 + \lambda \lVert B_g\rVert_F^2 + \mu \lVert B_g - B_0\rVert_F^2 ,\qquad \mathrm{diag}(B_g)=0 .$$

It has a closed form. If no shrinkage value helps a group on validation, the pooled model is used for that group.

**Experts and fusion.** The linear model is fused with two masked-set experts (one with a group bias, one group-conditioned) by reciprocal-rank fusion with weights 0.5 / 0.25 / 0.25. An out-of-fold boosted classifier reranks the top 100 candidates using 31 features, and a validation-selected blend combines its order with the base order.

**GCRE-E.** A variant that replaces the ridge term by the frequency-dependent penalty of EDLAE, $\Lambda_g = \lambda I + \tfrac{p}{1-p}\mathrm{diag}(X_g^\top X_g)$, and fuses that linear model with one conditioned set model by constant weights, with no reranker. Code: [`code/setup/gcre_linear_upgrades.py`](code/setup/gcre_linear_upgrades.py) (`solve`).

<details>
<summary><b>Detailed training and inference pipeline (supplement Fig. S1)</b></summary>
<br>
<p align="center"><img src="assets/figS1_pipeline_detail.png" alt="Detailed GCRE training and inference pipeline" width="95%"></p>
<sub>Learning and validation (top) and candidate ranking (bottom) for the ten-cuisine recipe pipeline. Solid arrows are data flow; dashed arrows pass a trained model or selected settings. Schematic, not measured predictions.</sub>
</details>

Full definitions are in Section 3 of the paper and in supplement sections S1 and S2.

## Main results

Group-macro NDCG@20 on five family-disjoint partitions of IndicRecipeNutri (21,108 recipes, ten cuisine labels declared by the source corpus). These partitions are exploratory; see [Status of the results](#status-of-the-results).

| System | NDCG@20 | Recall@20 |
|---|---:|---:|
| Pooled EASE | 0.6238 | 0.7240 |
| SVD-AE, pooled | 0.6172 | 0.7132 |
| SVD-AE, per group | 0.6541 | 0.7550 |
| Set model, label-blind | 0.6694 | 0.7684 |
| Set model, conditioned | 0.6874 | 0.7920 |
| GCRE without the label | 0.6618 | 0.7612 |
| **GCRE** | **0.6887** | **0.7941** |
| **GCRE-E** | **0.6939** | **0.7993** |

<p align="center"><img src="assets/fig2_paired_effects.png" alt="Paired effects across the five recipe partitions" width="95%"></p>
<p align="center"><sub><b>Figure 2.</b> Paired effects across the five recipe partitions (P1–P5 are seeds 12093021–12093025). Points are macro NDCG@20 differences; lines are conditional 99% family-bootstrap intervals.</sub></p>

Paired differences, each with a 99% family-bootstrap interval above zero on all five partitions:

| Comparison | Difference |
|---|---:|
| GCRE-E − pooled EASE | +0.0702 |
| GCRE − pooled EASE | +0.0650 |
| GCRE − per-group SVD-AE | +0.0347 |
| GCRE − label-blind set model | +0.0193 |
| GCRE − GCRE without the label | +0.0269 |

The gain from the supplied label also holds where no model was tuned on the test data:

| Test, frozen before scoring and scored once | Conditioned − blind, 99% interval |
|---|---|
| Yummly "What's Cooking", 20 cuisines (linear stage) | +0.0407 [+0.0357, +0.0458] |
| Food.com, 14 cuisines (linear stage) | +0.0259 [+0.0209, +0.0307] |
| Food.com, 14 cuisines (set model) | +0.0202 [+0.0148, +0.0259] |
| CulinaryDB, 14 cuisines (group-shrunk EDLAE in place of EASE, inside the fusion) | +0.0058 [+0.0026, +0.0091] |

It also holds on four held-out publisher panels, two dietary surveys (NNMB, NHANES) and 14 state-level regions.

<details>
<summary><b>What the ablation shows (and the limits)</b></summary>

- The gain comes from the supplied label. Group ingredient frequencies alone carry about 61% of it.
- A label predicted from the observed ingredients (48% accuracy) does not substitute for the supplied one.
- One conditioned set model scores within 0.0013 of GCRE, and the reranker adds only 0.0025 on average and nothing on the surveys.
- In IndicRecipeNutri the cuisine label partly encodes the publishing source.
- The external tests use a linear-stage analogue and the set model, not the complete pipeline.
- The ranker is not constraint-aware. The allergen-class figures in the paper are descriptive rates, not a safety evaluation.

</details>

## Figures

All figures are from the paper and its supplement. Quantitative plots are drawn from the result files in [`results/`](results/).

<table>
<tr>
<td width="50%" valign="top">
<img src="assets/figS2_evaluation_design.png" alt="Evaluation design">
<br><sub><b>Fig. S2.</b> Fitting, selection and evaluation are kept separate. The matrix gives each study's evaluation unit, overlap and evidence scope.</sub>
</td>
<td width="50%" valign="top">
<img src="assets/figS3_cuisine_heatmap.png" alt="Within-cuisine gain heatmap">
<br><sub><b>Fig. S3.</b> Within-cuisine GCRE minus label-blind NDCG@20 for each partition. Every cuisine gains on every partition.</sub>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="assets/figS4_beyond_accuracy.png" alt="Coverage, rare-item recall and typical-ingredient share">
<br><sub><b>Fig. S4.</b> Catalogue coverage, rare-item Recall@20 and typical-ingredient share, label-blind against GCRE. Coverage and rare-item recall rise; suggestions tilt toward each cuisine's most frequent ingredients.</sub>
</td>
<td width="50%" valign="top">
<img src="assets/figS5_observed_share.png" alt="Sensitivity to observed ingredient share">
<br><sub><b>Fig. S5.</b> Sensitivity to the share of a recipe revealed: (a) macro NDCG@20 and (b) difference from GCRE at 25%, 50% and 75% observed.</sub>
</td>
</tr>
</table>

## What is in this repository

```
.
├── supplement/      GCRE_supplement.pdf and .docx (sections S1–S11)
├── results/         aggregate JSON result files, one folder per study
├── code/
│   ├── code/        model code: linear models, masked-set experts, fusion, reranker, metrics
│   └── setup/       experiment scripts that wrote the result files, and their verifiers
├── protocols/       protocol and results notes of the reviewed-label check (supplement S9)
├── assets/          figures used in this README, taken from the paper and supplement
├── MANIFEST.json    SHA-256 of every file
├── LICENSE          Apache 2.0 (code)
└── NOTICE           provenance and data terms
```

No dataset, processed table, per-query score array or model checkpoint is included.

## From a number in the paper to its result file

Supplement Table S1 is the experiment map; its paths are relative to [`results/`](results/).

| Paper | Result folders under [`results/`](results/) |
|---|---|
| §5.1, Table 1, Supplement S10: five partitions, baselines | [`gcre_partitions_20261115`](results/gcre_partitions_20261115), [`_docs/GCRE_PARTITIONS_2026-11-15`](results/_docs/GCRE_PARTITIONS_2026-11-15), [`gcre_set_transformer_20261115`](results/gcre_set_transformer_20261115), [`gcre_table1_alignment_20261119`](results/gcre_table1_alignment_20261119), [`gcre_crossfit_20261116`](results/gcre_crossfit_20261116) |
| §5.2, Supplement S6: frequency control, common pool, predicted label, language-model reranking | [`gcre_common_pool_20261115`](results/gcre_common_pool_20261115), [`gcre_inferred_label_20261115`](results/gcre_inferred_label_20261115), [`gcre_frequency_retrieval_20261030`](results/gcre_frequency_retrieval_20261030), [`gcre_refresh_20261028`](results/gcre_refresh_20261028), [`gcre_llm_baseline_20261116`](results/gcre_llm_baseline_20261116) |
| §5.3, Table 2, Supplement S8: held-out publisher panels H1–H4 | [`gcre_source_20261029`](results/gcre_source_20261029), [`gcre_repeat_20261029`](results/gcre_repeat_20261029), [`gcre_additional_source_20261029`](results/gcre_additional_source_20261029), [`gcre_source_panels_20261115`](results/gcre_source_panels_20261115), [`gcre_publisher_confound_20261116`](results/gcre_publisher_confound_20261116) |
| §5.3, Table 3: 14 regions, Yummly, Food.com | [`gcre_axis_external_20261115`](results/gcre_axis_external_20261115), [`gcre_foodcom_external_20261116`](results/gcre_foodcom_external_20261116) |
| §5.3, Supplement S9: reviewed labels of dataset release 0.16.1 | [`gcre_labels_reviewed_20261118`](results/gcre_labels_reviewed_20261118), [`protocols/`](protocols/GCRE_LABELS_REVIEWED_2026-11-18) |
| §5.4, Supplement S7, Table S2: dietary surveys | [`gcre_survey_controls_20261115`](results/gcre_survey_controls_20261115), [`gcre_survey_weighted_20261116`](results/gcre_survey_weighted_20261116), [`gcre_nhanes_pool_20261116`](results/gcre_nhanes_pool_20261116), [`_docs/GCRE_SURVEY_CONTROLS_2026-11-15`](results/_docs/GCRE_SURVEY_CONTROLS_2026-11-15), [`_docs/GCRE_SURVEY_DIAGNOSIS_2026-11-15`](results/_docs/GCRE_SURVEY_DIAGNOSIS_2026-11-15) |
| §5.5, Supplement S5, S11: reranker, shrinkage target, set-model extensions | [`gcre_ridge_standardised_20261115_r2`](results/gcre_ridge_standardised_20261115_r2), [`gcre_linear_extensions_20261115`](results/gcre_linear_extensions_20261115), [`gcre_tuned_base_20261115`](results/gcre_tuned_base_20261115), [`gcre_sensitivity_20261115`](results/gcre_sensitivity_20261115), [`gcre_set_extensions_20261116`](results/gcre_set_extensions_20261116) |
| §3.1, §5.5: GCRE-E and its CulinaryDB test | [`gcre_linear_upgrades_20261116`](results/gcre_linear_upgrades_20261116), [`gcre_dlae_followup_20261116`](results/gcre_dlae_followup_20261116), [`gcre2_partitions_20261116`](results/gcre2_partitions_20261116), [`gcre2_axes_20261116`](results/gcre2_axes_20261116), [`gcre_confirm_culinarydb_20261116`](results/gcre_confirm_culinarydb_20261116) |
| §5.6, Supplement S4: allergen classes, attribution, coverage | [`gcre_constraints_20261115`](results/gcre_constraints_20261115), [`gcre_explanations_20261115`](results/gcre_explanations_20261115), [`gcre_beyond_accuracy_20261116`](results/gcre_beyond_accuracy_20261116) |

[`gcre_vs_pooled_ease_20261118`](results/gcre_vs_pooled_ease_20261118) is superseded by `gcre_table1_alignment_20261119`, which uses the same pooled EASE fit as Table 3; it is kept for the record.

## Data

Nothing here redistributes data. To rerun an experiment, obtain each source from its provider.

| Source | Used for | Where to get it |
|---|---|---|
| IndicRecipeNutri 0.15.1 | Main cohort, publisher panels, 14 regions | [doi.org/10.5281/zenodo.24242138](https://doi.org/10.5281/zenodo.24242138) · [dataset repository](https://github.com/Poshaka-Research/IndicRecipeNutri-dataset) |
| IndicRecipeNutri 0.16.1 | Reviewed cuisine declarations (supplement S9) | [doi.org/10.5281/zenodo.24333566](https://doi.org/10.5281/zenodo.24333566) |
| Yummly "What's Cooking" | External test | [Kaggle competition](https://www.kaggle.com/competitions/whats-cooking) |
| Food.com | External test | Majumder et al., EMNLP-IJCNLP 2019, [doi.org/10.18653/v1/D19-1613](https://doi.org/10.18653/v1/D19-1613) |
| CulinaryDB | External test of the EDLAE replacement | [cosylab.iiitd.edu.in/culinarydb](https://cosylab.iiitd.edu.in/culinarydb/) |
| NHANES | Dietary survey | [NCHS](https://wwwn.cdc.gov/nchs/nhanes/) |
| NNMB rural survey, 2009–2012 | Dietary survey | Through FAO/WHO GIFT, under its terms; not redistributed here |

IndicRecipeNutri data are under CC BY-NC-SA 4.0. The Apache licence of this repository covers code only.

## Running the code

The scripts are published so that each reported number can be traced to the code that produced it. They read their inputs from a `datasets/` folder relative to the working directory (for example `datasets/foodcom/foodcom.zip`, `datasets/IndicRecipeNutri-dataset/`) and will not run without them.

- Python 3.11 or later with NumPy, PyTorch, scikit-learn, SciPy, pandas and pyarrow; PyTorch Geometric only for the inherited modules named in `NOTICE`.
- Run experiment scripts from `code/setup/` with `code/code/` on `PYTHONPATH`:

  ```bash
  cd code/setup
  PYTHONPATH=../code python gcre_table1_alignment.py
  ```

- Experiment scripts name their inputs, seeds and output folder at the top and refuse to overwrite an existing output; most have a matching `verify_*.py` or a `--verify` option.
- Partition seeds are 12093021 to 12093025; survey split seeds are 42 to 51.

## Status of the results

- **Exploratory:** everything on the IndicRecipeNutri partitions, because that corpus was inspected during the study. Their test sets overlap across partitions.
- **Frozen before scoring and scored once:** the tests on Yummly, Food.com and CulinaryDB.
- The paper and the supplement mark which is which for every result.

## How to cite

The paper is under review. Until it is published, please cite it as:

```bibtex
@unpublished{badgujar2026gcre,
  author = {Badgujar, Hemprasad Y. and Borde, Santosh P. and Gurav, Yogesh},
  title  = {Group-Conditioned Reconstruction Ensembles for Dietary Intake and Recipe Ingredients},
  year   = {2026},
  note   = {Manuscript under review. Code and supplement: https://github.com/Poshaka-Research/Group_Conditioned_Reconstruction}
}
```

Please also cite the dataset version you use (DOIs above).

## Licence and provenance

Code is under the [Apache License 2.0](LICENSE). [`NOTICE`](NOTICE) states which parts began from an earlier public implementation and which third-party material is excluded. The licence does not cover any dataset.

Questions and corrections are welcome through the repository's issue tracker.
