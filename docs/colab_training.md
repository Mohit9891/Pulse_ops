# Training on Google Colab (GPU)

**Ready-to-run notebook:** `notebooks/02_colab_training.ipynb`

Open directly in Colab:
https://colab.research.google.com/github/Mohit9891/Pulse_ops/blob/main/notebooks/02_colab_training.ipynb

The local setup is CPU-only (`torch==2.15.0+cpu`). Colab gives a free T4 GPU
and is a good fit for this project: the model is small, but 5 epochs on CPU
take ~20–25 minutes, versus a few minutes on GPU.

**Important:** do not install `requirements.lock.txt` on Colab — it pins the
CPU-only torch wheel and would disable the GPU. Install the normal
dependencies instead (see below).

## 1. Open Colab and select a GPU

1. Go to https://colab.research.google.com
2. `Runtime` → `Change runtime type` → Hardware accelerator: **T4 GPU**
3. Save.

Check the GPU:

```python
!nvidia-smi
```

## 2. Clone the repository

```python
%cd /content
!git clone https://github.com/Mohit9891/Pulse_ops.git
%cd Pulse_ops
```

If the repo is already cloned in this session:

```python
%cd /content/Pulse_ops
!git pull
```

## 3. Install dependencies

Colab already has CUDA torch, pandas, numpy, matplotlib and scikit-learn.
Install only what is missing:

```python
!pip install -q drain3==0.9.11 pyyaml tqdm scikit-learn pytest pyarrow
```

Verify GPU visibility:

```python
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

The training script automatically uses CUDA when available; no `--device`
flag is needed.

## 4. Download and prepare HDFS_v1

The dataset is not committed to the repo. Download the official 186 MB zip:

```python
!mkdir -p data/raw
!wget -q --show-progress -O /content/HDFS_v1.zip \
  "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"
!unzip -q -o /content/HDFS_v1.zip -d data/raw
!ls data/raw/HDFS_v1/preprocessed
```

You should see `Event_traces.csv`, `anomaly_label.csv` and the template files.
If the zip extracted into a different folder name, check:

```python
!find data/raw -maxdepth 2 -type d
```

and adjust `configs/data.yaml` if necessary.

Build the processed artefacts:

```python
!python -m src.data.preprocess
```

Expected: ~575,000 sessions, ~1.3M windows, ~30–60 seconds on Colab.

## 5. Train the main Transformer

```python
!python -m src.training.train_transformer \
  --epochs 5 \
  --batch-size 256 \
  --train-windows 200000 \
  --val-windows 20000
```

Expected on GPU: roughly a few minutes for all 5 epochs. The best checkpoint
by validation loss is saved to `artifacts/model/transformer_v1.pt`.

If the GPU is not detected, check `torch.cuda.is_available()` again and make
sure you did **not** install `requirements.lock.txt`.

## 6. Evaluate anomaly detection

```python
!python -m src.training.evaluate_transformer
```

Outputs:

- `artifacts/metrics/transformer_eval.json`
- `artifacts/model/anomaly_threshold.json`
- `artifacts/metrics/transformer_val_blocks.parquet`
- `artifacts/metrics/transformer_test_blocks.parquet`

## 7. Synthetic incidents and incident classifier

```python
!python -m simulator.build_dataset
!python -m src.training.train_incident_classifier
```

Outputs:

- `artifacts/model/incident_classifier.pt`
- `artifacts/metrics/incident_classification.json`
- `artifacts/metrics/incident_test_predictions.parquet`

## 8. Root-cause ranking

```python
!python -m src.root_cause.evaluate
```

Output: `artifacts/metrics/root_cause_eval.json`

## 9. Run the test suite

```python
!python -m pytest tests -q
```

## 10. Save or download the results

Download the metrics JSONs:

```python
from google.colab import files
for name in (
    "transformer_training.json",
    "transformer_eval.json",
    "incident_classification.json",
    "root_cause_eval.json",
):
    files.download(f"artifacts/metrics/{name}")
```

Or zip everything:

```python
import shutil
shutil.make_archive("/content/pulseops_artifacts", "zip", "artifacts")
files.download("/content/pulseops_artifacts.zip")
```

To keep results across Colab restarts, mount Drive and copy them:

```python
from google.colab import drive
drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/pulseops
!cp -r artifacts/model artifacts/metrics /content/drive/MyDrive/pulseops/
```

## Notes

- Free Colab sessions can disconnect. Each run is short enough to finish
  within a normal session; if it disconnects, re-clone and re-download data.
- `/content` is temporary. Use Google Drive for anything you want to keep.
- The GPU change keeps masked-event construction on CPU and transfers only
  the masked batch to the GPU. This avoids one GPU→CPU synchronization per
  sequence row.
- The local CPU command remains the same and still works.
