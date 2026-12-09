# Training, baseline runs and inference

Install `requirements-models.txt`. Use the exact image splits described in DATA_AND_MODELS. Run from the repo root and use new output directories for new experiments.

## DINO

Open `notebooks/dino_sidewalk_data_3.ipynb` in Colab with a T4. Configure dataset access in its first settings cells: `DATA_SOURCE='existing'` uses an extracted `/content/sidewalk-data-3`. Drive saving is part of this original sweep notebook; choose your own output location. Accept DINOv3 access and supply `HF_TOKEN` through environment or Colab secrets. The notebook embeds its support code, executes 84 trials and exports chosen weights, validation sweeps, test predictions and provenance.

For the 128-head experiment use `notebooks/dino_hazard_bootstrap.ipynb`; it defaults to the verified public Drive file link and checks the original archive checksum. You can alternatively upload `/content/sidewalk-data-3.tar` and select `local_archive`. It requires no Google Drive authorization. Download the final ZIP before the runtime expires. This notebook only exports predictions; ranking analysis runs separately on CPU.

Historical `scratch_classifiers_A.ipynb` and `dino_ft_A_report_rerun.ipynb` use the earlier dataset/task. Their configuration and Drive output locations must be supplied by the person running them. They are included because the final report mentions earlier experiments, not as interchangeable training entry points.

New-image inference:

```bash
python notebooks/sidewalk_data_3_support/sidewalk_inference.py --bundle models/dino --images /path/image1.jpg /path/image2.png --output outputs/predictions.csv
```

This returns hazard and overlapping type probabilities. Sort descending by `p_hazard` (stable sample-ID tie-break) for a review queue; do not filter by a decision threshold before ranking. The four type probabilities need not sum to one.

## SIFT and CLIP

```bash
python src/baseline/sift_baseline_data3.py --data-root data/sidewalk-data-3 --out outputs/sift --workers 8
python scripts/fetch_clip.py
python src/baseline/clip_zero_shot_data3.py --data-root data/sidewalk-data-3 --model-path models/clip --out outputs/clip
```

Both support `--dry-run` and `--resume`; resume verifies the data/settings binding. SIFT depends on `scripts/sift_tagger_baseline.py`, retained as a shared implementation dependency. Selection uses validation, then applies chosen settings to test.

## VLM (paid API calls)

Export `OPENAI_API_KEY` in the shell. The original data-3 prompt provides the four conditional subtype scores; the revised prompt provides hazard scores. Prompt selection uses validation P@46, with hazard balanced accuracy breaking ties. The frozen revised-test runner checks the saved validation selection hash. Recompute saved results with `python scripts/evaluate_vlm.py`.

```bash
python src/baseline/openai_baseline_data3.py --help
python src/baseline/openai_hazard_validation_data3.py --data-root data/sidewalk-data-3 --baseline-val evidence/vlm_original/pitt-val_predictions.csv --out outputs/vlm-validation --dry-run
python src/baseline/openai_hazard_test_data3.py --data-root data/sidewalk-data-3 --selected evidence/vlm_validation/selected_hazard_model.json --original-run evidence/vlm_original --out outputs/vlm-test --dry-run
```

Remove `--dry-run` only when intending to make billable calls. Use `--help` for the original runner's output/resume options. The historical hosted model identifier is preserved for provenance; confirm account availability before rerunning it. Saved predictions allow all report analyses even if that hosted model is no longer available.

## Pilot

Pilot images are omitted from the public setup. Use the bundled raw predictions, labels and review mapping with the analysis commands in README; no image or full Colab ZIP download is needed. The original `pilot/run_inference.py` remains as provenance for how those predictions were produced, but it is not required to reproduce the reported pilot results.

Labels join by stretch and review number. B/D numbers reflect the original model order, not geographic order. Use 0 as non-hazard, 1–4 as hazard; exclude blanks.
