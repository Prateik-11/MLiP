# Sidewalk dataset 3

24,950 labeled image records from Project Sidewalk and manually collected ordinary Pittsburgh sidewalks.
Existing city splits are preserved: Pittsburgh only in `pitt-*`; all other cities
in `other-cities-train`. All images are 224 x 224 RGB PNG.

| Split | Hazard | Non-hazard | Total |
|---|---:|---:|---:|
| other-cities-train | 11,554 | 11,358 | 22,912 |
| pitt-train | 527 | 749 | 1,276 |
| pitt-val | 157 | 225 | 382 |
| pitt-test | 174 | 206 | 380 |

| Tag group | Other-cities train | Pitt train | Pitt val | Pitt test |
|---|---:|---:|---:|---:|
| Surface and level problems | 5,989 | 245 | 85 | 81 |
| Restricted passage / maneuvering space | 3,114 | 106 | 23 | 33 |
| Missing tactile warning | 3,907 | 194 | 58 | 66 |
| Ramp points into traffic | 1,250 | 85 | 25 | 24 |

Group counts overlap. Multiple-group images in Pitt train/val/test:
97, 32, 30.
All 377 hand-collected null images are non-hazard (277 train, 50 val, 50 test).

## Using the dataset

Images: `<split>/hazard/*.png` and `<split>/non_hazard/*.png`.
`<split>.csv` and `manifest.csv` contain one row per image. Paths are relative to
this directory; `class` is the current binary class and `hazard_label` is 0/1.
For the second model use the four `group_*` columns, in the order in
`label_schema.json`; `tag_groups` also stores the positive names as a JSON list.
Do not use original feature classes as binary ground truth or force one group
on images with several labels. See `LABELING_RULES.md` for the exact mapping.

## Metadata and documentation

- Original classes, filenames, paths, raw 46 tag fields, coordinates, prior reviews,
  collection batch/city, source-CSV membership and label basis are in each row.
- File/pixel SHA-256 hashes, input/output dimensions, modes, formats, EXIF orientation
  and crop rectangles allow tracing and checking preprocessing.
- `DATA_DICTIONARY.md`, `LABELING_RULES.md`, `PREPROCESSING.md`, `label_schema.json`,
  and `tag_mapping.csv` define the data contract.
- `statistics/` contains binary/group/tag counts, original-class transitions,
  city distributions and overlap counts. `histograms/` contains PNG/PDF/SVG plots.
- `provenance/source_metadata/` snapshots the source CSVs, review files, README,
  split configuration, and prior processed configuration. Original row metadata
  is also embedded in `original_metadata_json` / `source_provenance_json`.
- `audit/` records newly added images, missing tags, label-review candidates,
  duplicates across and within splits, input metadata hashes and verification.
- `scripts/build_dataset.py` reproduces the build, and `scripts/verify_dataset.py`
  independently validates it. `build_config.json` records software and settings.

There are 85 tagless records whose old class was Obstacle or SurfaceProblem;
they are non-hazard under the agreed tag-only rule and flagged for optional review.
No deduplication or split reassignment was applied. Duplicate counts and cross-split
memberships are provided rather than silently changing the existing dataset.
Use the current `statistics/` for this dataset version.

Use the CSV's explicit hazard_label encoding (non_hazard=0, hazard=1).
An unconfigured torchvision ImageFolder sorts folder names alphabetically and
would assign hazard=0; do not confuse those automatic indices with these targets.

For image download, preprocessing and verification commands, see [Data and models](../../docs/DATA_AND_MODELS.md). The downloaded archive includes the complete image payload and build provenance.

## Audit findings

All 24,950 output images were fully decoded and validated; all preserved tags
and new targets passed independent checks. A 400-image sample matched the prior
processed images pixel-for-pixel. No exact duplicate image pixels occur across
splits. Within splits, 403 groups of identical images have conflicting binary
labels, and 517 groups have conflicting four-group targets, inherited from
different source annotation records. These records are retained and listed in
`audit/duplicate_label_conflicts.csv`; no majority vote or union of tags across
records was applied. The 85 tagless old Obstacle/SurfaceProblem records are a
separate review concern in `audit/label_review_candidates.csv`.
