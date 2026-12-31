# Sources of the tables and figures

Table and figure numbers refer to the article. All knowledge tracing scores are on the test responses of each dataset, as means over seeds 42, 123 and 456 unless stated otherwise.

## Conventions

- **Four models from the main result files.** DKVMN, AKT, GIKT and LPKT use the columns `test_auc`, `test_accuracy` and `test_rmse` of [`experiment_result/{eedi,xes}_{baseline,direct,reflective}.csv`](../experiment_result/). [`all_results_master.csv`](../experiment_result/all_results_master.csv) contains the same 450 runs in one file.
- **DKVMN-KAPS from the Stage-2 file.** All reported DKVMN-KAPS results use the trained Stage-2 components (variant T1) in [`results_kaps_stage2_trained/all_scores.csv`](../results_kaps_stage2_trained/all_scores.csv): `T1_warm_auc`, `T1_warm_accuracy` and `T1_warm_rmse` for warm-start evaluation and `T1_cold_*` for cold-start evaluation. `S1_*` is Stage 1 alone and `T0_*` is Stage 2 with untrained components. The DKVMN-KAPS rows of the main result files are the untrained Stage-2 version and are not reported in the main tables.
- **Differences.** A Bloom effect is the mean score with labels minus the mean baseline score of the same model and Q-matrix completeness. Standard deviations are over seeds with `ddof=1`.

## Tables

| Table | Content | Source and calculation |
|---|---|---|
| 1, 2 | Reviews of knowledge tracing architectures and of automated Bloom classification | Literature cited in the article |
| 3 | Datasets and shared training settings | [`kt_experiment/config.py`](../kt_experiment/config.py) and the dataset descriptions in [DATA.md](DATA.md) |
| 4, 5 | Baseline AUC (mean ± SD), accuracy and RMSE by Q-matrix completeness | `{eedi,xes}_baseline.csv`; DKVMN-KAPS from `all_scores.csv` (phase `baseline`, T1 warm) |
| 6 | Unique skills relative to the 50 memory slots | [`paper_figures/table_skill_memory_ratio.tex`](../paper_figures/table_skill_memory_ratio.tex); ratio = unique skills / 50 |
| 7 | Inter-model Cohen's κ, direct and reflective | [`bloom_labels/{eedi,xes}/{direct,reflective}_kappa_matrix.csv`](../bloom_labels/): mean over the nine run pairs of each pair of models |
| 8 | Self-consistency and mean inter-model κ | Self-consistency: share of items on which the three runs of a model agree, computed from the raw annotation outputs, which are not distributed. Mean κ: mean of the three model pairs of Table 7 |
| 9 | Full, partial and no agreement across three runs (XES3G5M) | Raw annotation outputs (not distributed) |
| 10 | Per-model plurality distribution (XES3G5M) | Raw annotation outputs (not distributed); the level given by at least two of the three runs, otherwise the level of the first run |
| 11 | Final nine-vote distribution (XES3G5M) | Counts of `bloom_level` in [`bloom_labels/xes/{direct,reflective}_majority.csv`](../bloom_labels/xes/) |
| 12, 13 | Bloom effect on AUC by Q-matrix completeness | `{eedi,xes}_{baseline,direct,reflective}.csv`; DKVMN-KAPS from `all_scores.csv` (T1 warm) |
| 14, 15 | Bloom effect on accuracy and RMSE, averaged over completeness | As Tables 12 and 13, using accuracy and RMSE |
| 16 | AUC on the Bloom-labelled subset of XES3G5M | [`experiment_result/kt3_R3_baseline_labeled/`](../experiment_result/kt3_R3_baseline_labeled/) for the baseline and `test_auc_labeled` of `xes_{direct,reflective}.csv` for the labelled conditions; DKVMN-KAPS from `T1_auc_labeled` of [`results_kaps_stage2_trained/kaps_labeled_subset.csv`](../results_kaps_stage2_trained/kaps_labeled_subset.csv) |
| 17 | Statistical analysis of the Bloom effect on full-test-set AUC | The 75 paired differences (5 models × 5 completeness levels × 3 seeds) per dataset and prompting strategy, with DKVMN-KAPS from `all_scores.csv` (T1 warm). Mean difference; one-sample t-test and Wilcoxon signed-rank test over the five model means; cluster-robust test of the mean with models as clusters (CR1, normal reference); share of models with a positive mean |
| 18 | DKVMN-KAPS with untrained and trained Stage-2 components | `all_scores.csv`, phase `baseline`: `S1_*`, `T0_*` and `T1_*`, warm and cold AUC; range = maximum minus minimum of the five completeness means, before rounding. [`make_replacement_table.py`](../kaps_stage2_trained_vm/make_replacement_table.py) writes the related comparison files `kaps_new_vs_old.csv` and `kaps_new_vs_old_mean.csv` |

## Figures

| Figure | File in the submitted manuscript | Source |
|---|---|---|
| 1 | `fig01_workflow.jpg` | Workflow diagram; no numerical input |
| 2, 3, 5–9 | `fig02`, `fig03`, `fig05`–`fig09` | Distributions and agreement of the raw annotation outputs of Eedi-2020 (not distributed), drawn by [`paper_figures/generate_llm_figures.py`](../paper_figures/generate_llm_figures.py) |
| 4 | `fig04_direct_majority.jpg` | Final direct labels of Eedi-2020, [`bloom_labels/eedi/direct_majority.csv`](../bloom_labels/eedi/direct_majority.csv), drawn by `generate_llm_figures.py` |
| 10 | `fig11_reflective_majority.jpg` | Final reflective labels of Eedi-2020, [`bloom_labels/eedi/reflective_majority.csv`](../bloom_labels/eedi/reflective_majority.csv), drawn by `generate_llm_figures.py` |
| 11–13 | `fig12_ablation_auc.jpg`, `fig13_ablation_accuracy.jpg`, `fig14_ablation_rmse.jpg` | [`experiment_result/{eedi,xes}_ablation_results.csv`](../experiment_result/), drawn by [`paper_figures/generate_figures.py`](../paper_figures/generate_figures.py) |
| 14–16 | `fig15_kaps_cold_auc.jpg`, `fig16_kaps_cold_accuracy.jpg`, `fig17_kaps_cold_rmse.jpg` | `all_scores.csv`, phase `baseline`: `S1_cold_*`, `T1_cold_*` and `T1_warm_*`, drawn by [`paper_figures/kaps_figures.py`](../paper_figures/kaps_figures.py) |

## Notes

- [`paper_figures/generate_tables.py`](../paper_figures/generate_tables.py) writes the baseline and Bloom tables from the main result files only, so its DKVMN-KAPS rows are the untrained Stage-2 version. The reported DKVMN-KAPS rows were replaced with the T1 values as described above.
- The plotting and table scripts read their inputs from paths of the original working directory. Point their input paths to the folders of this repository before running them.
- Some result files of the Stage-2 analysis have column names and values in Chinese, kept as they were written. In `gates.csv`: `第一階段相同_warm`/`_cold`, Stage-1 scores equal to those of the main experiment; `T0差_*`, difference between T0 and the main-experiment DKVMN-KAPS score; `T0可接受_*`, that difference within 0.005 AUC; `重新訓練`, Stage 1 retrained; `切分相同`, same data split; `訓練檢查`, training checks passed; `第一階段差`, Stage-1 difference of retrained runs. In `kaps_new_vs_old*.csv` and `all_scores.csv`: `第一階段` is the Stage-1 weights used (`R3 原本的權重`, original weights of the main experiment; `重新訓練`, retrained); `T0重現檢查` is the T0 reproduction check (`通過`, passed; `沒過`, not passed; `重新訓練（PLAN 8.6）`, retrained run); `舊_*` are the main-experiment scores with untrained Stage-2 components and `新_*` the T1 scores; `重新訓練的組數` is the number of retrained seeds. `sensitivity.csv` repeats the XES3G5M direct comparison with (`包含`) and without (`排除`) the run that did not pass the T0 check.
- All values in Tables 4–18 were recomputed from the files of this repository (Tables 8–10 from the raw annotation outputs) and agree with the article.
