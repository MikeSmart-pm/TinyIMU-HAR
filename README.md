# TinyIMU-HAR (INT8)

Compact 1D-CNN human activity recognition from 6-axis IMU windows, compressed
with structured pruning and full INT8 TFLite quantization for a
Mikronix MotionLite-style edge target.

The notebook is a complete 10-cell pipeline:

- Cells 0-7: synthetic-data walkthrough (data → CNN → pruning → PTQ → TFLite)
- Cell 8: the real UCI HAR run (download/load, train, prune, fine-tune,
  convert to INT8, benchmark)
- Cell 9: per-class FP32 vs INT8 precision / recall / F1 report

## Contents

| Path | Size | Tracked | Description |
| --- | ---: | :---: | --- |
| `TinyIMU-HAR_int8.ipynb` | 97 KB | yes | Full 10-cell pipeline notebook |
| `real_mikronix_motionlite_int8.tflite` | 7.79 KB | yes | Final INT8 model (real UCI HAR data) |
| `real_fp32_baseline.keras` | 81 KB | no | FP32 baseline checkpoint (real UCI HAR data) |
| `real_pruned_ft_fp32.keras` | 48 KB | no | Pruned + fine-tuned FP32 checkpoint (real UCI HAR data) |
| `UCI_HAR_Dataset.zip` | 59 MB | no | Original UCI HAR download |
| `uci_har_extracted/` | 270 MB | no | Extracted UCI HAR dataset |
| `archive/synthetic_run/` | 136 KB | no | Earlier models trained on synthetic data |
| `archive/setup_only_notebook.ipynb` | 18 KB | no | Stale 2-cell save made before the full notebook was restored |

`archive/` is not versioned; it exists only so nothing was lost during cleanup.

## Model

- Input: `int8[1, 128, 6]` (3-axis body acceleration + 3-axis body gyroscope, 128 samples)
- Output: `int8[1, 6]` (WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING)
- Input quantization: scale `0.07538881`, zero point `-13`
- Output quantization: scale `0.00390625` (1/256), zero point `-128`
- Graph operators: `CONV_2D`, `FULLY_CONNECTED`, `MEAN`, `RESHAPE`, `EXPAND_DIMS`, `SOFTMAX`

## Real-data results (cell 8)

| Stage | Size | Accuracy | Macro-F1 | Peak SRAM | Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 baseline | 80.74 KB | 0.9030 | 0.9057 | 24.00 KB | 5.650 ms |
| Pruned + fine-tuned FP32 | 47.98 KB | 0.9080 | 0.9113 | 12.00 KB | 4.455 ms |
| Pruned + INT8 TFLite | 7.79 KB | 0.8731 | 0.8786 | 7.87 KB | 0.008 ms |

- Compression: **10.37×** smaller (80.74 KB → 7.79 KB)
- INT8 delta vs FP32: accuracy **−0.0299**, macro-F1 **−0.0270**

## Dataset

[UCI HAR Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones):
`train/Inertial Signals/body_acc_{x,y,z}_train.txt` and
`body_gyro_{x,y,z}_train.txt` (plus the `test/` split), stacked to
`(N, 128, 6)` with 0-indexed labels. The notebook standardizes per channel
using training-set statistics only.

The notebook loads it from these relative paths, so run Jupyter from this
directory:

```text
UCI_HAR_Dataset.zip
uci_har_extracted/UCI HAR Dataset/
```

## Environment

- Kernel: `jupyter-3.12` (`Python 3.12`)
- TensorFlow 2.22 / Keras 3.15 / scikit-learn 1.9 / NumPy 2.5
  (installed in `~/.venvs/jupyter-3.12`)

## Notes

- `*.keras` checkpoints, the dataset, and `archive/` are git-ignored by
  design; the compact `.tflite` model is the artifact worth committing.
- The notebook's real-data cell saves `real_fp32_baseline.keras`,
  `real_pruned_ft_fp32.keras`, and `real_mikronix_motionlite_int8.tflite`,
  which are the three files kept at the project root.
