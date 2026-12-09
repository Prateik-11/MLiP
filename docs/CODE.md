# Code reference

| Module | Responsibility / contract |
|---|---|
| `scripts/sidewalk_data_3/build_dataset.py` | Reads prior curated manifests and manual collections; EXIF/RGB/bicubic preprocessing; maps tags to overlapping groups; writes provenance and split CSVs. |
| `scripts/sidewalk_data_3/verify_dataset.py` | Independently validates image hashes, tags, groups, metadata and split counts. |
| `notebooks/sidewalk_data_3_support/sidewalk_dino_core.py` | Frozen feature extraction/training support, validation sweeps, metric calculation, selection and saved heads. |
| `sidewalk_inference.py` | `SidewalkPredictor(bundle).predict(paths)` loads frozen backbone and both selected heads; probabilities and thresholded outputs. |
| `hazard_bootstrap_core.py`, `hazard_bootstrap_io.py` | Duplicate-group stratified resampling, independent seed schedules, training/export and resumable storage. |
| `src/baseline/openai_baseline_data3.py` | Shared data schema and metrics plus original VLM prompt/JSON output runner. CLIP and SIFT import its task contract. |
| `openai_hazard_validation_data3.py`, `openai_hazard_test_data3.py` | Validation prompt candidates and frozen hazard evaluation; subtype scores reused from original prompt. |
| `clip_zero_shot_data3.py` | Pinned CLIP image/text embeddings, prompt-polarity scoring and validation thresholds. |
| `sift_baseline_data3.py` | Descriptor sampling, bag-of-words/prototypes, validation training-pool choice and scores. |
| `uncertainty_analysis/common.py` | Integrity-checked ensemble archive reader, stable ranking, pairwise counts and output helpers. |
| `point_2_adjusted_scores.py` | Validation lambda sweep and lower-quantile comparator. |
| `point_3_rank_distributions.py` | Rank intervals, expected rank, top-k frequency, pairwise probabilities. |
| `consensus_solver.py`, `point_4_pairwise_consensus.py` | SCC-decomposed integer optimization of pairwise agreement, certificates and heatmaps. |
| `uncertainty_analysis/pilot/` | Pixel/mapping-checked inference, label join, frozen ranking methods and independent audit. |
| `scripts/reproduce.py` | Recounts final-report baseline tables and computes paired bootstrap / SD diagnostics / power sensitivity from saved predictions. |

Image manifests retain `sample_id`, split, current binary label, overlapping `group_*` targets, original class/tags and hashes. `p_*` fields are scores; `pred_*` fields are stored validation-threshold decisions. The subtype evaluation cohort is all true hazards, not only detected hazards. Archive probability columns retain the same head order on every split. Historical absolute paths in evidence are provenance, not installation requirements.


Download helpers: `fetch_dataset.py` retrieves the exact public Drive archive without cookies and verifies SHA-256 before extraction; `fetch_backbone.py` and `fetch_clip.py` use pinned revisions from `docs/public_assets.json`. `requirements-download.txt` supplies their lightweight dependencies. Ensemble preprocessing/source metadata is bundled with the heads.

`scripts/evaluate_vlm.py` selects the VLM prompt on validation P@46 and recomputes test metrics from saved predictions, using the same evaluation helpers as the API runners.
