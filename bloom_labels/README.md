# Bloom labels

Final item-level Bloom labels used in the knowledge tracing experiments, and the agreement matrices between annotation runs. No language model was called again for this repository.

| Folder | Items | Licence |
|---|---|---|
| [`eedi/`](eedi/) | 948 Eedi-2020 items (Tasks 3 and 4) | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0), with the permission of Eedi; see [`eedi/LICENSE`](eedi/LICENSE) |
| [`xes/`](xes/) | 2,221 XES3G5M items | MIT License with the upstream XES3G5M notice; see [`xes/LICENSE`](xes/LICENSE) |

## Files

| File | Content |
|---|---|
| `direct_majority.csv`, `reflective_majority.csv` | `item_id` (item ID of the dataset), `bloom_level` (1 to 6) and `bloom_label` (name of the level) for the direct and the reflective prompting strategy. These files can be read directly by [`kt_experiment/utils/bloom_utils.py`](../kt_experiment/utils/bloom_utils.py) |
| `direct_kappa_matrix.csv`, `reflective_kappa_matrix.csv` | Pairwise Cohen's κ between the nine annotation runs (three models × three runs) |

Levels: 1 Remember, 2 Understand, 3 Apply, 4 Analyze, 5 Evaluate, 6 Create.

## Procedure

| Item | Setting |
|---|---|
| Models (identifiers as configured in [`annotation_pipeline/`](../annotation_pipeline/)) | `gpt-4o`, `gemini-3.5-flash`, `claude-sonnet-4-6`; temperature 0.3 |
| Runs | Three runs per model, nine labels per item |
| Final label | Plurality of the nine labels; a tie is resolved towards the lower level ([`majority_vote.py`](../annotation_pipeline/majority_vote.py)) |
| Prompts | [`prompts/DIRECT_PROMPT.md`](../prompts/DIRECT_PROMPT.md) and [`prompts/REFLECT_PROMPT.md`](../prompts/REFLECT_PROMPT.md) |

The label files contain only the columns above. They are derived from the label files used in the experiments by removing the vote counts and flags; the item IDs and levels are unchanged.

## Not included

Item text, item images, answers, student responses and the raw responses of the language models. The raw responses contain descriptions of the item images and are therefore not distributed.
