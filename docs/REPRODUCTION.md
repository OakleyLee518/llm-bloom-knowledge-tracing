# Reproduction

This page lists the runs behind the reported results in the order in which they depend on each other. Prepare the inputs as described in [DATA.md](DATA.md) and the environment as described in [INSTALLATION.md](INSTALLATION.md). All commands below are run from [`kt_experiment/`](../kt_experiment/) with `KT_PLATFORM=hyperstack` unless stated otherwise. The scripts used to start the runs on the cloud machines are in [`launch/`](../launch/).

## 1. Bloom annotation (optional)

The labels used in the study are provided in [`bloom_labels/`](../bloom_labels/), so this step is needed only to repeat the annotation. The scripts in [`annotation_pipeline/`](../annotation_pipeline/) send each item to `gpt-4o`, `gemini-3.5-flash` and `claude-sonnet-4-6` (model identifiers as configured in the scripts), three runs per model, with temperature 0.3. The direct scripts use [`prompts/DIRECT_PROMPT.md`](../prompts/DIRECT_PROMPT.md); the reflective scripts use [`prompts/REFLECT_PROMPT.md`](../prompts/REFLECT_PROMPT.md) and the direct output of the same model and run. [`majority_vote.py`](../annotation_pipeline/majority_vote.py) combines the nine labels of each item into the final label; a tie is resolved towards the lower level. Repeated annotation can differ from the reported labels because the language models are not deterministic and their versions change.

## 2. Main experiment

```sh
python run_all_hyperstack.py --stages eedi_baseline,xes_baseline,eedi_bloom,xes_bloom
```

The runner trains the five models for every combination of condition (baseline, direct, reflective), Q-matrix completeness (0, 25, 50, 75, 100%) and seed (42, 123, 456), that is, 225 runs per dataset. Training settings are in [`config.py`](../kt_experiment/config.py): batch size 64 (256 for XES3G5M), maximum sequence length 200, at most 100 epochs, early stopping with patience 10, learning rate 1.4 × 10⁻³ and weight decay 10⁻⁵. The masking of the Q-matrix follows the seed, so that all models and conditions with the same seed see the same masked Q-matrix. Completed runs are skipped when the runner is started again. The results correspond to [`experiment_result/all_results_master.csv`](../experiment_result/all_results_master.csv) and the per-condition files `{eedi,xes}_{baseline,direct,reflective}.csv`.

## 3. Item-embedding ablation

```sh
python run_ablation.py --platform hyperstack --stages eedi_ablation,xes_ablation
```

Results: [`experiment_result/eedi_ablation_results.csv`](../experiment_result/eedi_ablation_results.csv) and [`xes_ablation_results.csv`](../experiment_result/xes_ablation_results.csv).

## 4. Evaluation on the Bloom-labelled subset of XES3G5M

```sh
python eval_kt3_baseline_labeled.py --ckpt_dir <checkpoint directory of step 2> --out <output directory>
```

The script reloads the trained baseline checkpoints without retraining and scores the test responses whose items carry a Bloom label under either prompting strategy. Results: [`experiment_result/kt3_R3_baseline_labeled/`](../experiment_result/kt3_R3_baseline_labeled/). The scores of DKVMN-KAPS with trained Stage-2 components on the same subset are in [`results_kaps_stage2_trained/kaps_labeled_subset.csv`](../results_kaps_stage2_trained/kaps_labeled_subset.csv), computed by [`analysis/kaps_labeled_subset.py`](../analysis/kaps_labeled_subset.py) from the predictions of step 5.

## 5. Stage-2 training of DKVMN-KAPS

The reported DKVMN-KAPS results use Stage-2 components trained with Stage 1 frozen. The production version is in [`kaps_stage2_trained_vm/`](../kaps_stage2_trained_vm/); [`kaps_stage2_trained/`](../kaps_stage2_trained/) is the pilot version. The Stage-1 checkpoints of the DKVMN-KAPS runs of step 2 are required as inputs.

```sh
cd kaps_stage2_trained_vm
python train_stage2.py --runs eedi:baseline:100:42 --out <output directory>   # one or more dataset:condition:completeness:seed entries
python compare.py --out <output directory> --gates                            # checks before scoring
python compare.py --out <output directory>                                    # scores T1 and T2 after all runs pass
python make_replacement_table.py
```

Variants: S1 is Stage 1 alone; T0 keeps the Stage-2 components at their initial weights and refits the XGBoost layer; T1 trains all Stage-2 components (the version reported in the main tables); T2 trains part of them. Eleven Stage-1 checkpoints that were missing were retrained with [`retrain_stage1.py`](../kaps_stage2_trained_vm/retrain_stage1.py); the affected runs are identified by `retrained` in their `meta.json`. Results: [`results_kaps_stage2_trained/`](../results_kaps_stage2_trained/), in particular `all_scores.csv` (warm-start and cold-start scores of S1, T0, T1 and T2 for 90 runs) and `gates.csv`.

## 6. Cold-start evaluation

```sh
python run_kaps_cold.py --platform hyperstack --datasets eedi,xes3g5m
```

The script evaluates the trained baseline checkpoints of DKVMN-KAPS under cold start. Results with untrained Stage-2 components: [`experiment_result/eedi_kaps_cold_results.csv`](../experiment_result/eedi_kaps_cold_results.csv) and [`xes_kaps_cold_results.csv`](../experiment_result/xes_kaps_cold_results.csv). The reported cold-start results use the trained Stage-2 components from step 5 (`*_cold_*` columns of `all_scores.csv`).

## 7. Tables and figures

[docs/RESULTS_MAP.md](RESULTS_MAP.md) lists, for each table and figure, the result file and the aggregation used. The drawing and table scripts are in [`paper_figures/`](../paper_figures/).

## Limits of reproduction

- Exact retraining requires the original datasets, the preprocessed XES3G5M files described in [DATA.md](DATA.md) and the Bloom labels. GPU training is not bitwise deterministic, so retrained models can differ slightly from the reported runs.
- The package versions of the main experiment were not recorded (see [INSTALLATION.md](INSTALLATION.md)).
- The scripts are kept as they were used. Some contain absolute paths of the original working directory or of the cloud machines; adjust them to your environment.
- For some displays, the exact command that produced the final table was not preserved. In those cases [RESULTS_MAP.md](RESULTS_MAP.md) states the aggregation, and the reported values can be recomputed from the result files.
