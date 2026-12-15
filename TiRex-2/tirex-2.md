# GlucoFM-Bench - TiRex-2 Evaluation

Run zero-shot, few-shot and full-shot TiRex-2 on the HuggingFace CGM benchmark dataset.

Dataset used:
byluuu/gluco-tsfm-benchmark

## Model

| Property | Value |
|---|---|
| Checkpoint | `NX-AI/TiRex-2` (HuggingFace), loaded with `tirex2.load_model` |
| Size | 82.5 M parameters, fp32 (`model.safetensors`, 330 MB) |
| Backbone | xLSTM: 12 blocks alternating bi-mLSTM / bi-sLSTM time mixers, each followed by an attention variate mixer (so one model handles univariate and multivariate inputs) |
| Context | up to 2048 steps (~170 h at 5 min); shorter contexts are left-padded with NaN |
| Output | 9 quantiles, 0.1 to 0.9; up to 320 future steps |
| Scaling | arcsinh squashing after normalization (zero-shot; see section 3 for the finetuned models) |
| Test-time augmentation | Zero-shot: differencing off, sign flip on (the checkpoint defaults are differencing on, sign flip off) |

---

## 1. Setup

Requires Python >= 3.11.

Create environment:

```bash
python3.11 -m venv venv
source venv/bin/activate
```

Install packages:
```bash
pip install -r TiRex-2/requirements.txt
```

This installs `tirex-2==0.4.0` (with `torch`, `numpy`, `flashrnn`, `mlstm_kernels`, `huggingface-hub`, `safetensors`), `datasets`, `pandas` and `matplotlib`.

- On an NVIDIA GPU (`--device cuda`), the sLSTM CUDA kernel is compiled on the first run. This needs a CUDA toolkit with `nvcc`, and the first run is slower.
- On Apple silicon (`--device mps`) or CPU, no compiler is needed.
- The checkpoint `NX-AI/TiRex-2` is downloaded from HuggingFace on the first run.

## 2. Zero-shot

Run from the repository root. First export the dataset once to the local CSV cache `hf_cache/` (see "Prepare Dataset" in the main README):
```bash
python prepare_dataset.py --hf-name byluuu/gluco-tsfm-benchmark --output-dir ./hf_cache
```

Then run the evaluation, which reads `hf_cache/test/`:
```bash
python TiRex-2/predict_glucose_multiwindow_tirex-2_zeroshot.py
```

To load the dataset directly from HuggingFace instead of the local cache, add `--data-source hf`.

To recompute only the metrics from saved raw predictions (no inference):
```bash
python TiRex-2/predict_glucose_multiwindow_tirex-2_zeroshot.py --data-source hf --metrics-only
```

## 3. Few-shot and full-shot

These scripts evaluate a TiRex-2 model that was already finetuned on the training split. **The finetuned weights and the training code are not public.** To ask for access to the finetuned checkpoints, contact Maria Elena Zuliani ([@uruthia](https://github.com/uruthia) on GitHub).

### Run a finetuned checkpoint

The test data are the same as for zero-shot: export them once to `hf_cache/` as in section 2, or add `--data-source hf`. No other preparation is needed. Then pass the directory of the checkpoint (`config.json` and `model.safetensors`):

```bash
python TiRex-2/predict_glucose_multiwindow_tirex-2_fullshot.py --model-name <finetuned_model_dir>
python TiRex-2/predict_glucose_multiwindow_tirex-2_fewshot.py --model-name <finetuned_model_dir>
```

- The global glucose scale (see below) is applied by the scripts, because the checkpoint does not store it. The default is the one of our models; change it with `--glucose-scale LOC SCALE`.
- Finished results are reused and are not tied to a checkpoint. Add `--overwrite` when you change the checkpoint or the scale.

Windows, metrics and point forecast are the same as in the zero-shot script. These settings differ:

| Setting | Zero-shot | Few-shot / full-shot |
|---|---|---|
| Normalization | per window, then arcsinh | global, `(x - 150) / 56` mg/dL, no arcsinh |
| Test-time sign flip | on | off |
| Default context | 1 to 24 h | 12 h |

### How the models were finetuned

**Normalization.** The released model standardizes each window on its own, so a flat trace at 65 mg/dL and one at 220 mg/dL look the same to it. The finetuned models use one scale for every glucose window, `(x - 150) / 56`, which keeps the absolute glucose level. The two values are the rounded mean and standard deviation of the training readings, in mg/dL.

**Preprocessing of the training data.** For each subject of the training split:

1. The readings are placed on a regular 5-minute grid. TiRex-2 accepts missing values (NaN), so gaps are not interpolated.
2. Sensor artefacts become NaN: readings below 20 mg/dL, and readings reached with a change faster than 20 mg/dL per minute.
3. The last 10% in time is held out as validation.
4. Full-shot uses all the remaining readings. Gaps up to 60 minutes stay in the series as NaN, longer gaps split it.
5. Few-shot uses only windows of 12 h + 90 min, one every 240 steps (20 h, the few-shot stride of the benchmark). Windows of the same subject stay on one timeline with NaN between them, so earlier windows can serve as longer context.

Colas2019 was left out of the training data. UCHTT1DM, which is not in the HuggingFace dataset, was included. The test split is not preprocessed.

**Training.** All the weights of `NX-AI/TiRex-2` are finetuned with the quantile loss. The checkpoint of each model is the training step with the lowest validation RMSE at 30 min.

### Results

12 h context, mean over the participants of the 10 HuggingFace datasets with test windows at this context (314 participants at 30 min; no controlled-access data, no UCHTT1DM):

| Model | RMSE 15 min | RMSE 30 min | RMSE 60 min | RMSE 90 min | MAE 30 min |
|---|---|---|---|---|---|
| Zero-shot | 7.63 | 15.05 | 25.68 | 32.47 | 10.27 |
| Few-shot | 7.36 | 14.34 | 24.09 | 29.90 | 9.87 |
| Full-shot | 7.34 | 14.28 | 23.93 | 29.65 | 9.87 |

## 4. Default attributes (zero-shot)

| Argument | Default | Meaning |
|---|---|---|
| `--data-source` | `csv` | `csv` reads `hf_cache/test/`; `hf` loads the dataset from HuggingFace |
| `--hf-name` | `byluuu/gluco-tsfm-benchmark` | HuggingFace dataset (with `--data-source hf`) |
| `--data-root-test` | `hf_cache/test` | CSV folder (with `--data-source csv`) |
| `--datasets` | all except `mixed` | Datasets to run, e.g. `--datasets AZT1D D1NAMO` |
| `--context-hours` | `1 4 8 12 16 24` | Context windows, in hours |
| `--horizons-minutes` | `15 30 60 90` | Forecast horizons, in minutes |
| `--device` | `mps`, else `cuda`, else `cpu` | Device for TiRex-2 |
| `--batch-size` | `256` | Windows per forecast call |
| `--workers` | `4` | Datasets scored in parallel in the metrics stage |
| `--overwrite` | off | Recompute forecasts instead of reusing cached rows. Each dataset's files are rewritten with only this run's contexts and horizons, so use it with the full grid |
| `--metrics-only` | off | Skip inference; score the saved raw predictions |

Fixed settings (not exposed as arguments):
- test split, sliding windows with stride 1 step (5 min);
- each window is scored at the last step of the horizon (`metric_mode final`);
- point forecast = weighted mean of the 9 quantiles (weight 0.15 for q0.1 and q0.9, 0.1 for the others), an estimate of the predictive mean; prediction intervals PI80 (q0.1–q0.9) and PI60 (q0.2–q0.8);
- test-time differencing off, test-time sign flip on.

## 5. Output

Zero-shot results are saved to:
```css
TiRex-2/multi_horizon_results_tirex2_zeroshot/
  <dataset_name>_test_metrics.csv
  raw_predictions/
    <dataset_name>_test_raw_predictions.csv
  quantile_predictions/
    <dataset_name>_test_quantile_predictions.csv
  full_metrics/
    tirex2_zeroshot_per_participant.csv
    tirex2_zeroshot_summary.csv
    tirex2_zeroshot_overall.csv
  predict_glucose_multiwindow_tirex2_zeroshot_<timestamp>.log
```

- `quantile_predictions`: the same scored points as `raw_predictions`, with one extra column for each of the 9 quantiles of the model (`q10`, `q20`, ..., `q90`). `prediction` is their weighted mean, so it differs from the median `q50`.
- `per_participant`: all metrics for each participant, context and horizon.
- `summary`: mean and std over participants, for each dataset, "Overall (Open)" and "Overall (Total)".
- `overall`: compact "Overall (Total)" table, `mean (std)` for each context and horizon.

For few-shot and full-shot, the results go to `TiRex-2/multi_horizon_results_tirex2_fewshot/` and `TiRex-2/multi_horizon_results_tirex2_fullshot/`. They hold one `<dataset_name>_test_metrics.csv` per dataset (RMSE, MAE, PI80 and PI60 for each participant and horizon) and, with `--save-raw-predictions`, a `raw_predictions/` folder. With `--save-quantile-predictions`, they also hold a `quantile_predictions/` folder.
