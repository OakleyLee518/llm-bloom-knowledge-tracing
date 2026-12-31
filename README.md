# LLM-Based Bloom Annotation for Knowledge Tracing

Code, experiment results and item-level Bloom labels for the article

> Lee, L. C., Arakawa, Y., & Mine, T. (2026). Integrating Bloom's Taxonomy into Knowledge Tracing: An Empirical Study of LLM-Based Cognitive Demand Annotation. *Cogent Education*. https://doi.org/10.1080/2331186X.2026.2785874

## Overview

The study uses three large language models to assign a level of Bloom's taxonomy (1 Remember to 6 Create) to each item, under a direct and a reflective prompting strategy. It then examines whether these labels improve the prediction of the next response in five knowledge tracing models as the completeness of the skill annotation (Q-matrix) varies.

| Component | Setting |
|---|---|
| Datasets | Eedi-2020 (NeurIPS 2020 Education Challenge, Tasks 3 and 4; 948 items) and XES3G5M (7,652 items, of which 2,221 carry Bloom labels) |
| Annotation | GPT-4o, Gemini Flash and Claude Sonnet, three runs each; final label by nine-vote plurality |
| Knowledge tracing models | DKVMN, AKT, GIKT, LPKT and DKVMN-KAPS |
| Experimental grid | No Bloom labels (baseline), direct labels and reflective labels; Q-matrix completeness of 0, 25, 50, 75 and 100%; seeds 42, 123 and 456 |
| Further analyses | Item-embedding ablation, cold-start evaluation and Stage-2 training of DKVMN-KAPS, and evaluation on the Bloom-labelled subset of XES3G5M |

## Repository contents

| Path | Content |
|---|---|
| [`prompts/`](prompts/) | Direct and reflective prompt templates |
| [`annotation_pipeline/`](annotation_pipeline/) | Annotation scripts for both datasets and the majority-vote aggregation |
| [`bloom_labels/`](bloom_labels/) | Final item-level Bloom labels (item ID and level only) and inter-run agreement matrices |
| [`kt_experiment/`](kt_experiment/) | Model implementations, training, evaluation and experiment runners |
| [`kaps_stage2_trained/`](kaps_stage2_trained/), [`kaps_stage2_trained_vm/`](kaps_stage2_trained_vm/) | Stage-2 training of DKVMN-KAPS with Stage 1 frozen (pilot and production versions) |
| [`experiment_result/`](experiment_result/) | Result files of the main experiment, the ablation, the cold-start evaluation and the labelled-subset evaluation |
| [`results_kaps_stage2_trained/`](results_kaps_stage2_trained/) | Scores of DKVMN-KAPS with untrained and trained Stage-2 components, per-run metadata and labelled-subset scores |
| [`analysis/`](analysis/), [`paper_figures/`](paper_figures/) | Scripts that compute derived scores and draw the figures and tables |
| [`launch/`](launch/) | Shell scripts used to launch the runs on cloud GPU machines |
| [`licenses/`](licenses/) | Licence notice of the XES3G5M dataset |
| [`docs/`](docs/) | Installation, data access, reproduction and the source of every table and figure |
| [`MANIFEST.csv`](MANIFEST.csv) | Size and SHA-256 digest of every file |

## Getting started

- **Checking reported values.** The result files need no dataset. [docs/RESULTS_MAP.md](docs/RESULTS_MAP.md) gives the file and the aggregation behind each table and figure of the article.
- **Installation.** See [docs/INSTALLATION.md](docs/INSTALLATION.md).
- **Data.** See [docs/DATA.md](docs/DATA.md) for obtaining the datasets and for the expected directory layout.
- **Reproduction.** See [docs/REPRODUCTION.md](docs/REPRODUCTION.md) for the order of the runs and the limits of reproduction.

## Not included

- The original datasets (student responses, item text and item images). They are available from their providers under their own terms; see [docs/DATA.md](docs/DATA.md).
- The raw responses of the language models, which contain descriptions of the item images.
- Trained model weights and per-response predictions.

## Licences

| Material | Licence |
|---|---|
| Code, documentation and result files | MIT License, see [LICENSE](LICENSE) |
| Eedi-2020 Bloom labels ([`bloom_labels/eedi/`](bloom_labels/eedi/)) | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0), with the permission of Eedi; see [the folder licence](bloom_labels/eedi/LICENSE) |
| XES3G5M Bloom labels ([`bloom_labels/xes/`](bloom_labels/xes/)) | MIT License, with the upstream XES3G5M notice; see [the folder licence](bloom_labels/xes/LICENSE) |
| Original datasets | Terms of their providers. Eedi-2020: CC BY-NC-ND 4.0. XES3G5M: MIT License ([notice](licenses/XES3G5M-LICENSE.txt)) |

The repository-level MIT License does not apply to the Eedi-2020 labels, and it does not change the terms of the original datasets.

## Citation

If you use this repository, please cite the article:

```bibtex
@article{lee2026bloomkt,
  author  = {Lee, Liu Cheng and Arakawa, Yutaka and Mine, Tsunenori},
  title   = {Integrating {Bloom's} Taxonomy into Knowledge Tracing: An Empirical Study of {LLM}-Based Cognitive Demand Annotation},
  journal = {Cogent Education},
  year    = {2026},
  doi     = {10.1080/2331186X.2026.2785874}
}
```

Citation metadata is also available in [CITATION.cff](CITATION.cff).

## Contact

Liu Cheng Lee, Department of Information Science and Technology, Graduate School of Information Science and Electrical Engineering, Kyushu University, Japan. Please use the corresponding-author address given in the article.
