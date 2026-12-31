# Bloom labels: XES3G5M

| File | Content |
|---|---|
| `direct_majority.csv` | `item_id` (XES3G5M question ID), `bloom_level`, `bloom_label` for 2,221 items, direct prompting |
| `reflective_majority.csv` | The same for reflective prompting |
| `direct_kappa_matrix.csv`, `reflective_kappa_matrix.csv` | Pairwise Cohen's κ between the nine annotation runs |

Each level is the plurality of nine annotations (three models × three runs) of the item content with its images; see [`../README.md`](../README.md). The labelled items are the 2,221 of the 7,652 XES3G5M items that were annotated in the study.

## Licence

MIT License with the upstream XES3G5M notice; see [`LICENSE`](LICENSE).

## Original dataset

Obtain the data from https://github.com/ai4ed/XES3G5M and cite:

Liu, Z., Liu, Q., Guo, T., Chen, J., Huang, S., Zhao, X., Tang, J., Luo, W., & Weng, J. (2023). *XES3G5M: A Knowledge Tracing Benchmark Dataset with Auxiliary Information.* Advances in Neural Information Processing Systems 36, Datasets and Benchmarks Track.
