# Bloom labels: Eedi-2020

| File | Content |
|---|---|
| `direct_majority.csv` | `item_id` (Eedi `QuestionId`), `bloom_level`, `bloom_label` for 948 items, direct prompting |
| `reflective_majority.csv` | The same for reflective prompting |
| `direct_kappa_matrix.csv`, `reflective_kappa_matrix.csv` | Pairwise Cohen's κ between the nine annotation runs |

Each level is the plurality of nine annotations (three models × three runs) of the item image; see [`../README.md`](../README.md).

## Licence

Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0), shared with the permission of Eedi; see [`LICENSE`](LICENSE). The original dataset remains under its own licence (CC BY-NC-ND 4.0).

## Original dataset

Obtain the data from https://eedischool.com/projects/neurips-education-challenge and cite:

Wang, Z., Lamb, A., Saveliev, E., Cameron, P., Zaykov, Y., Hernández-Lobato, J. M., Turner, R. E., Baraniuk, R. G., Barton, C., Peyton Jones, S., Woodhead, S., & Zhang, C. (2020). *Instructions and Guide for Diagnostic Questions: The NeurIPS 2020 Education Challenge.* arXiv:2007.12061.
