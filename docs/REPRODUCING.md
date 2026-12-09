# Reproducing the final report

Run commands from the repository root. `README.md` provides the minimal environment. Percentages are stored as fractions in newly generated CSVs.

| Report item | Evidence and execution |
|---|---|
| Table 2; Appendix D | `data/metadata/*split*.csv` / split CSVs, `statistics/`, label schema, preprocessing documentation; exact sample IDs and original metadata retained. |
| DINO sweep and selected models, Tables 3 and 8 | `evidence/dino/validation_configurations.csv`, `selection.json`, selected-seed metrics, `config.json`; rerun `notebooks/dino_sidewalk_data_3.ipynb` on a T4 to train again. |
| Tables 4–5, per-type appendix | `python scripts/reproduce.py` writes `outputs/report/model_comparison.csv` and `per_type_metrics.csv` directly from per-image saved predictions. VLM hazard scores are revised; subtype scores are the original prompt's outputs. |
| Test bootstrap intervals and SD/error diagnostics (§5.3) | Same command writes `bootstrap_intervals.json` and `disagreement_diagnostics.csv`; see the evaluation settings below. |
| Table 6, validation/test; rank intervals and heatmaps | `python -m uncertainty_analysis.run_all --output outputs/uncertainty --k 46`; independently verified automatically by `verify_results`. Original-head reference is in `uncertainty_analysis/inputs/original_dino/`; the combined frozen selection is in `uncertainty_analysis/latex/combined_selection.json`. |
| Tables 6–7, pilot | Initialize `outputs/pilot/` as in README, then `python -m uncertainty_analysis.pilot.analyze --results outputs/pilot --labels data/pilot/review/mlip-pilot-labels.csv`. Uses 12 eligible images per street and the original validation choices. |
| Pilot audit | `python -m uncertainty_analysis.pilot.verify --results outputs/pilot` independently recounts all 36 ranked lists. |
| Appendix B power | `outputs/report/power_sensitivity.csv` recomputes the report's normal-approximation formula, `ceil(15.68*sd**2/effect**2)`. Assumptions are planning inputs, not measured outcomes. |
| From-scratch experiment | `notebooks/scratch_classifiers_A.ipynb`, `evidence/scratch/`. Historical task, one-seed time-limited experiment, not a dataset-3 baseline. |

## VLM prompt comparison

```bash
python scripts/evaluate_vlm.py
```

This recomputes the validation candidate comparison at P@46, selects the prompt using validation data, and evaluates its saved test scores. Outputs are written to `outputs/vlm/`. The selected prompt achieves 24/46 on validation and 30/46 on test. Binary decision thresholds are selected separately by validation balanced accuracy; subtype scores use the original prompt.

## Evaluation settings

Saved predictions permit exact recomputation of P@46, class metrics, rank distributions and pilot selections without repeated inference. Tests assert the report's main hit counts. The compact ensemble archive preserves the original selected members byte-for-byte, with their original integrity manifest; its outer ZIP hash differs from the full training export. `data/ensemble_subset_provenance.json` records that transformation. Historical provenance hashes continue to identify the original export.

`scripts/reproduce.py` uses 4,000 paired bootstrap resamples of the evaluation images, re-ranking each sample, with random seed 20261209. The output records the seed and resample count. Percentile endpoints can vary with the bootstrap seed. The same script computes the SD/error diagnostics and the power-sensitivity table.

A new GPU training run or API call may differ because of hardware, library versions, floating-point arithmetic, or hosted-model changes. Saved checkpoints and scores are the reproducibility reference. Archived environment package versions are in the evidence and `docs/environment-*.txt`; clean installation uses compatible dependency ranges.

## Tests

```bash
python -m pytest tests uncertainty_analysis/tests uncertainty_analysis/pilot/test_pilot.py -q
```

Install `requirements-models.txt` for the full suite; analysis-only users can run `python -m pytest uncertainty_analysis/tests uncertainty_analysis/pilot/test_pilot.py -q`. Tests do not call the OpenAI API. Do not tune settings on test or pilot labels.
