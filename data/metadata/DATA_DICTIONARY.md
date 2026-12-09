# Manifest fields

All manifests use the same header. Numeric group/binary targets contain 0 or 1;
empty tag values remain unknown/not annotated rather than being rewritten as 0.
Lists and nested objects are JSON-encoded inside CSV cells; use `json.loads`.

| Fields | Meaning |
|---|---|
| sample_id | Deterministic identity from the source-relative path, not content |
| filename, image_path, split | Current output name, root-relative path, unchanged split |
| class, hazard_label | Current label: non_hazard=0, hazard=1 |
| group_* | Four independent 0/1 memberships, ordered by label_schema.json |
| tag_groups, num_tag_groups | JSON list of positive group IDs and count |
| label_basis, label_rule_version | Why this label was assigned; rule version |
| original_class, original_filename | Class/name immediately before this build, from sidewalk-data-2 |
| source_dataset, source_path, source_image_path | Absolute source root/file and source-root-relative path |
| source_manifest, source_manifest_csv_line, source_manifest_present | Exact prior CSV record; line includes header; blank/0 for newly discovered files |
| metadata_origin | source_split_csv or discovered_manual_collection |
| is_manual_collection, collection_batch | Ordinary-sidewalk collection indicator and nested batch folder |
| city, city_basis, source_label_id | City/label ID parsed from source filename, or explicitly supplied Pittsburgh collection |
| pre_review_class, pre_review_image_path, applied_manual_class, manual_label_updated_at | Applied historical no_obstacles review, when available |
| positive_tags, positive_hazard_tags | Original positive tags and subset that triggers the new rule |
| annotation_status, num_observed_tag_fields | Distinguish missing annotations, annotated zeros, positive tags and manual nulls |
| normalized_x, normalized_y | Unmodified coordinates in original source-image orientation, not normalized output coordinates |
| 46 original tag columns | Verbatim strings from the source CSV, including blanks |
| source_file_sha256, source_rgb_pixel_sha256 | File hash and hash of `RGB:WIDTHxHEIGHT:` + EXIF-oriented RGB bytes |
| source_bytes, source_mtime_ns | Source size and modification time captured during inventory |
| source_width, source_height, source_mode, source_format, source_exif_orientation, source_alpha_min | Original image properties; alpha_min <255 flags transparency |
| oriented_width, oriented_height | Dimensions after applying EXIF orientation |
| crop_left, crop_top, crop_right, crop_bottom | Full-image rectangle after orientation; right/bottom exclusive |
| preprocess_policy | Versioned preprocessing identifier |
| output_width, output_height, output_mode, output_format, output_bytes | Output image properties |
| output_file_sha256, output_rgb_pixel_sha256 | Encoded output and RGB pixel hashes |
| quality_flags | JSON list of audit flags, not automatic exclusions |
| original_metadata_json | Complete original source split-CSV row; {} for files absent from source CSV |
| source_provenance_json | Related source CSV/review records including source filenames and CSV line numbers |

Manifests contain all images, including non-hazards, and no duplicated rows for
multi-label membership. Count a group as the union of its constituent tag positives.
Do not add tag counts to estimate unique images. Archived manual reviews are provenance,
not training targets under the current tag rule. No image content was auto-annotated.
