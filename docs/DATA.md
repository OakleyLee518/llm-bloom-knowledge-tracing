# Data

The original datasets are not redistributed. Obtain them from their providers and use them under the providers' terms.

## Eedi-2020

- Source: NeurIPS 2020 Education Challenge, https://eedischool.com/projects/neurips-education-challenge (terms: CC BY-NC-ND 4.0).
- Files used (Tasks 3 and 4): `train_data/train_task_3_4.csv`, `metadata/answer_metadata_task_3_4.csv`, `metadata/question_metadata_task_3_4.csv` (Q-matrix), `metadata/subject_metadata.csv`, and the item images in `images/`, which are used only by the annotation scripts.
- Citation: Wang, Z., Lamb, A., Saveliev, E., Cameron, P., Zaykov, Y., Hernández-Lobato, J. M., Turner, R. E., Baraniuk, R. G., Barton, C., Peyton Jones, S., Woodhead, S., & Zhang, C. (2020). *Instructions and Guide for Diagnostic Questions: The NeurIPS 2020 Education Challenge.* arXiv:2007.12061.

## XES3G5M

- Source: https://github.com/ai4ed/XES3G5M (MIT License; the upstream notice is reproduced in [`licenses/XES3G5M-LICENSE.txt`](../licenses/XES3G5M-LICENSE.txt)).
- Files used: `metadata/questions.json`, `metadata/kc_routes_map.json`, and the preprocessed interaction files `train.csv`, `val.csv` and `test.csv` described below.
- Citation: Liu, Z., Liu, Q., Guo, T., Chen, J., Huang, S., Zhao, X., Tang, J., Luo, W., & Weng, J. (2023). *XES3G5M: A Knowledge Tracing Benchmark Dataset with Auxiliary Information.* Advances in Neural Information Processing Systems 36, Datasets and Benchmarks Track.

**Preprocessed XES3G5M inputs.** The script that prepared the three preprocessed files from the released sequences is no longer available to the authors, and the files are not distributed here. They contain 5,549,184 interactions, 451 fewer than the total reported for the original dataset; the source of this difference could not be determined. Files prepared independently from the released sequences may therefore differ from the inputs used in the study. The digests of the files used in the experiments are:

| File | Bytes | SHA-256 |
|---|---|---|
| train.csv | 107356174 | `c14b8e2d044a82b6d9c31071364bc5d120f744383ca1d926bb2915451b5acfc0` |
| val.csv | 11962451 | `2a49f7b494c53e208e47eb2543b0800a62fe0240e3406aa1062a1c89fcce90af` |
| test.csv | 30442068 | `cbf478e00c17893eb7f7f8a3dca259994999d08453160e046e38751373591008` |

## Bloom labels

The final labels used in the experiments are in [`bloom_labels/`](../bloom_labels/): one file per dataset and prompting strategy, with the item ID, the Bloom level (1 to 6) and the name of the level. Eedi-2020 has labels for all 948 items; XES3G5M has labels for 2,221 items. No item text, image or student response is included. See [`bloom_labels/README.md`](../bloom_labels/README.md).

## Directory layout for the experiments

The reported runs used the layout selected by `KT_PLATFORM=hyperstack` in [`kt_experiment/config.py`](../kt_experiment/config.py), with all inputs under `/workspace`:

```
/workspace/data/train_data/train_task_3_4.csv
/workspace/data/metadata/answer_metadata_task_3_4.csv
/workspace/data/metadata/question_metadata_task_3_4.csv
/workspace/data/metadata/subject_metadata.csv
/workspace/xes_data/XES3G5M_processed/{train,val,test}.csv
/workspace/xes_data/XES3G5M/XES3G5M/metadata/{questions.json,kc_routes_map.json}
/workspace/bloom_labels/{direct,reflective}_majority.csv        # from bloom_labels/eedi/
/workspace/bloom_labels_xes/{direct,reflective}_majority.csv    # from bloom_labels/xes/
```

Results are written to `/workspace/results/` and checkpoints to `/workspace/checkpoints/`. On the machines used, `/workspace` was a symbolic link to the home directory; see [`launch/smoke_test.sh`](../launch/smoke_test.sh).
