# Installation

## Requirements

- Python 3 and PyTorch. The experiments were run on NVIDIA GPUs.
- The packages listed in [`annotation_pipeline/requirements.txt`](../annotation_pipeline/requirements.txt), which cover the annotation pipeline and the knowledge tracing experiments.
- For the Stage-2 training of DKVMN-KAPS, the pinned versions in [`kaps_stage2_trained_vm/requirements.txt`](../kaps_stage2_trained_vm/requirements.txt).

The exact package versions of the main experiment were not recorded. The Stage-2 runs of DKVMN-KAPS recorded their environment in each `meta.json` file under [`results_kaps_stage2_trained/`](../results_kaps_stage2_trained/): Python 3.12.3, PyTorch 2.7.1 (CUDA 12.6), NumPy 2.2.6, XGBoost 3.4.1 and scikit-learn 1.7.0 on an NVIDIA L40 GPU.

## Setup

```sh
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install torch                      # choose the build that matches your CUDA version
pip install -r annotation_pipeline/requirements.txt
pip install -r kaps_stage2_trained_vm/requirements.txt   # only for the Stage-2 training of DKVMN-KAPS
```

## API keys for annotation

The annotation scripts read the API keys from the environment variables `OPENAI_API_KEY`, `GOOGLE_API_KEY` and `ANTHROPIC_API_KEY`. No key is stored in this repository. The knowledge tracing experiments do not call any language model and need no key. Re-running the annotation incurs API costs, and the providers may change or retire the model versions; the labels used in the study are provided in [`bloom_labels/`](../bloom_labels/).

## Notes

- The source files are kept as they were used in the study. Some comments and log messages in the source are written in Chinese.
- The configuration selects the directory layout through the environment variable `KT_PLATFORM`. The layout used for the reported runs is described in [DATA.md](DATA.md).
