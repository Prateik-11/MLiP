# Downloading data and pretrained models

Run from the repository root after creating a Python 3.11 environment. Saved-prediction analysis needs **none of these downloads**. For training or new-image inference:

```bash
python -m pip install -r requirements-models.txt
python -m pip install -r requirements-download.txt
```

If only downloading files, `requirements-download.txt` is sufficient. Exact URLs, revisions and archive hashes are recorded in [public_assets.json](public_assets.json).

## Final dataset: sidewalk-data-3

The exact prepared dataset used for training is publicly available as [sidewalk-data-3.tar on Google Drive](https://drive.google.com/file/d/1w0fxV5KfTeYWMiPPOnKcnN9NYE56SMzD/view). It contains the curated images, final train/validation/test splits, manual collections, metadata and labeling rules. No Google account, Drive mount or Google authorization is required.

```bash
python scripts/fetch_dataset.py
python scripts/sidewalk_data_3/verify_dataset.py data/sidewalk-data-3
```

The first command downloads to `data/downloads/sidewalk-data-3.tar`, checks SHA-256 and extracts to `data/sidewalk-data-3/`. It refuses to overwrite an existing dataset. The archive is 2,466,887,680 bytes (about 2.47 GB); allow roughly 6 GB free for archive plus extracted files. The second command verifies every image and manifest against the saved provenance.

Expected archive SHA-256:

```text
d6c88a2b770baefd9ee34b7c846fe8be573258ba6d6ec7cac27e90e2d9eabbbd
```

If Drive reports a temporary download quota, download through the same file link when available, save it at the archive path, and rerun the command for verification/extraction. Google’s large-file virus-scan confirmation is handled by gdown. For an archive-only download, use `--archive-only`; `--archive PATH` chooses another local tar location.

The notebooks expect the archive hash above. The two largest metadata CSVs in Git are gzip-compressed; the downloaded dataset contains their original uncompressed versions.

### Colab

Download the same public file from a Colab cell:

```python
import gdown
gdown.download(id='1w0fxV5KfTeYWMiPPOnKcnN9NYE56SMzD',
               output='/content/sidewalk-data-3.tar', use_cookies=False)
```

The ensemble notebook defaults to this public link and checks its checksum automatically. Alternatively, upload the tar and set `DATA_SOURCE='local_archive'` with `LOCAL_ARCHIVE=Path('/content/sidewalk-data-3.tar')`. For the original DINO sweep notebook, extract the tar under `/content`, set `DATA_SOURCE='existing'` and keep `DATA_ROOT=Path('/content/sidewalk-data-3')`. That sweep notebook's Drive mount is for saving results to your own Drive; it is not needed to access the public dataset. Download/save outputs before the runtime resets.

## DINOv3 backbone

Public model: [facebook/dinov3-vitb16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m).

1. Sign in to Hugging Face and accept the model's access conditions on that page.
2. Export a read token authorized for that model as `HF_TOKEN`, or authenticate using `hf auth login`. Do not put the token in a notebook or Git.
3. Download the pinned weights:

```bash
python scripts/fetch_backbone.py
```

Revision: `5931719e67bbdb9737e363e781fb0c67687896bc`. Files go to `models/dino/backbone/`. This is the pretrained backbone; the selected hazard and type heads, thresholds and preprocessing metadata are already bundled in `models/dino/`.

Then [run inference](RUNNING.md#dino) with `--bundle models/dino`. Model access is gated by the publisher's terms even though its model page and instructions are public.

## CLIP weights

Public, ungated model: [openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16).

```bash
python scripts/fetch_clip.py
python src/baseline/clip_zero_shot_data3.py --data-root data/sidewalk-data-3 --model-path models/clip --out outputs/clip
```

Revision: `57c216476eefef5ab752ec549e440a49ae4ae5f3`. No token is needed. The helper downloads into `models/clip/`.

## Other large files

- **128 bootstrap heads:** already bundled in `models/ensemble/ensemble.pt`, with preprocessing and source-configuration metadata. For new-image ensemble inference, download the same DINO backbone into that bundle, then run:

  ```bash
  python scripts/fetch_backbone.py --destination models/ensemble/backbone
  python notebooks/sidewalk_data_3_support/hazard_bootstrap_inference.py --bundle models/ensemble --images /path/image.jpg --output outputs/ensemble_predictions.csv
  ```

  Saved validation/test predictions are in `data/ensemble_predictions.zip`. The full Colab training ZIP, feature caches and optimizer logs are not required for these analyses or for new-image inference. Retraining exports a new complete ZIP.
- **Historical from-scratch / earlier DINO dataset:** [gvadhul/sidewalk-proc-A-naive-merged-nulls](https://huggingface.co/datasets/gvadhul/sidewalk-proc-A-naive-merged-nulls), public without authentication. Only needed for the older notebooks, not the main dataset-3 experiments:

  ```bash
  hf download gvadhul/sidewalk-proc-A-naive-merged-nulls proc-sidewalk-data-naive-merged-nulls.tar --repo-type dataset --revision c3739705ad62d85f651f94f4269bf115cf397546 --local-dir data/downloads/legacy
  ```

  Use the 224-pixel archive named above, not the separate `-448` variant. The historical notebooks retain their original dataset configuration and additionally require DINO model access where applicable.
- **Original upstream images:** [Project Sidewalk validated dataset](https://huggingface.co/datasets/projectsidewalk/sidewalk-tagger-ai-validated). Optional source inspection only; these do not include our manual changes or final splits:

  ```bash
  hf download projectsidewalk/sidewalk-tagger-ai-validated --repo-type dataset --revision 6e3a116a3c228dd35bcd72f6e5fb921f6ebb6a50 --include 'Validated/*' --local-dir data/downloads/upstream
  ```

  This is much larger than the prepared dataset and unnecessary for ordinary reproduction.
- **Pilot images:** intentionally omitted. The bundled labels, raw model scores and review mapping suffice to reproduce every reported pilot ranking and metric.
- **VLM:** no downloadable weights; new calls require `OPENAI_API_KEY`. Saved report predictions are already bundled.

The download paths are ignored by Git. Original dataset/model licenses and attribution continue to apply.
