# Sidewalk Scanner

Code and saved predictions for **Sidewalk Scanner**, the MLiP final report by Team YOLO (Prateik Sinha, JS Dandurand, Aditya Katkuri and Giridhar Vadhul). The system ranks sidewalk images for human review; hazard types are four overlapping binary attributes.

## Install and reproduce the analysis

Use Python 3.11 on Linux/macOS. From the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/reproduce.py
python -m uncertainty_analysis.run_all --output outputs/uncertainty --k 46
```

For the pilot, initialize a separate output directory and run:

```bash
mkdir -p outputs/pilot
cp uncertainty_analysis/pilot/results/raw_predictions.csv uncertainty_analysis/pilot/results/raw_probabilities.npz uncertainty_analysis/pilot/results/inference_metadata.json uncertainty_analysis/pilot/results/inference_status.json outputs/pilot/
python -m uncertainty_analysis.pilot.analyze --results outputs/pilot --labels data/pilot/review/mlip-pilot-labels.csv
```

These analyses use bundled predictions and labels: **no server access, image download, GPU, paid API or Google account is needed**. Outputs go under `outputs/`; bundled evidence stays intact. The exact consensus optimization can take several minutes. [Reproduction guide](docs/REPRODUCING.md) maps report sections to inputs and commands, and describes the evaluation settings.

## Download data and models for training/inference

The exact prepared dataset is public; these helpers download it and the pinned model weights:

```bash
python -m pip install -r requirements-models.txt -r requirements-download.txt
python scripts/fetch_dataset.py
python scripts/sidewalk_data_3/verify_dataset.py data/sidewalk-data-3
# Accept the DINOv3 terms on Hugging Face and authenticate first:
python scripts/fetch_backbone.py
# Only needed for the CLIP baseline:
python scripts/fetch_clip.py
```

[Download instructions](docs/DATA_AND_MODELS.md) include the public links, checksums, Hugging Face authentication, Colab setup and optional historical assets. Then follow [training and inference](docs/RUNNING.md). The selected DINO/ensemble heads and all analysis predictions are already bundled. Pilot images are omitted; their saved predictions support the complete pilot analysis.

## Repository map

- `src/baseline/`: dataset-3 VLM, CLIP and SIFT implementations and shared evaluation contract.
- `notebooks/`: DINO sweep, bootstrap ensemble, and historical experiments mentioned in the report; outputs stripped. Python support code is alongside them.
- `scripts/`: dataset building/verification, model setup and report-table reproduction.
- `data/`: exact manifests, label schema, pilot labels and compact held-out ensemble export; no street imagery.
- `models/`: selected lightweight heads, with separate download of licensed pretrained backbone.
- `evidence/`: per-image baseline/DINO predictions, selections and supporting sweep results.
- `uncertainty_analysis/`: uncertainty algorithms, solver, field-pilot extension, tests and saved numerical outputs.
- `docs/`: code reference, reproduction guide, data setup and provenance.

[Code documentation](docs/CODE.md) · [Reproduction guide](docs/REPRODUCING.md) · [Data and models](docs/DATA_AND_MODELS.md)

Official repository: [Prateik-11/MLiP](https://github.com/Prateik-11/MLiP). Required training images and pretrained weights have public download instructions; numerical analysis is self-contained.
