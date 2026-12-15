# Upload UIT-ADrone from Kaggle to a Hugging Face Bucket

The Kaggle dataset [UIT-ADrone-Yolo](https://www.kaggle.com/datasets/sepehrhonarparvar/uit-adrone-yolo) is approximately 187.8 GB and is licensed **CC BY-NC-SA 4.0**. The Google Drive source contains `train`, `test`, `videos`, `train.json`, and `test.json`. Keep the dataset attribution and license in the bucket.

The upload script reads the Kaggle input mount directly, writes only a manifest and sync plan to `/kaggle/working`, and can be resumed after interruption. It automatically reads `HF_TOKEN` from Kaggle Secrets (`Add-ons → Secrets → HF_TOKEN`) or `os.environ["HF_TOKEN"]`, works both via `!python scripts/kaggle_upload_uit_adrone.py` and when pasted directly into a Kaggle Notebook cell, upgrades `huggingface_hub` and `hf-xet` automatically, and excludes `kaggle.json` from the source dataset.

1. Create a Kaggle Notebook with GPU or CPU enabled.
2. Add `sepehrhonarparvar/uit-adrone-yolo` under **Input → Add data**.
3. Add a Kaggle Secret named `HF_TOKEN`. The token needs write access to the Hugging Face account or organization that owns the bucket.
4. Run:

```python
!git clone --depth 1 https://github.com/tothanhdat2006/TrafficIntersect-EdgeAI.git /kaggle/working/TrafficIntersect-EdgeAI
%cd /kaggle/working/TrafficIntersect-EdgeAI
!pip install -q -U huggingface_hub
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["HF_BUCKET"] = "bibocat/uit-adrone-yolo"
os.environ["HF_UPLOAD_APPLY"] = "yes"
!python scripts/kaggle_upload_uit_adrone.py --prefix uit-adrone-yolo
```

For a first check, create a plan only:

```python
!HF_UPLOAD_APPLY=no python scripts/kaggle_upload_uit_adrone.py --dry-run
```

The script creates `/kaggle/working/uit-adrone-manifest.json` and `/kaggle/working/uit-adrone-sync-plan.jsonl`. It creates the destination bucket if it does not exist, then applies the reviewed sync plan. Re-running the same command skips files already matching the remote path and size/time metadata. Use `--ignore-times` when Kaggle rewrites timestamps but file contents are unchanged.

The bucket path is configurable:

```python
os.environ["HF_BUCKET"] = "bibocat/uit-adrone-yolo"
```

The source owner asks users to cite UIT-ADrone:

```text
T. M. Tran, T. N. Vu, T. V. Nguyen and K. Nguyen,
"UIT-ADrone: A Novel Drone Dataset for Traffic Anomaly Detection,"
IEEE JSTARS, doi: 10.1109/JSTARS.2023.3285905.
```

Keep this citation and the CC BY-NC-SA 4.0 notice in the bucket README. A public bucket is suitable for noncommercial sharing only when the dataset terms and the source owner's requirements are followed.
