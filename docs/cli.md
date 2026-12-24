# Command-Line Interface (CLI)

Installing HyperBench registers the `hyperbench` command-line executable with three
subcommands supporting both single-stage execution and zero-waste cloud CPU/GPU splits:

- `hyperbench prepare` — Pre-generate degraded input caches on CPU (`0` GPU usage)
- `hyperbench run` — Execute a benchmark sweep for any Python model pipeline
- `hyperbench score` — Compute full-reference v0.2 (and optional v0.1 bridge) metrics on CPU from saved `.npz` predictions

Check version and help at any time:

```bash
hyperbench --version
hyperbench --help
```

---

## 1. `hyperbench run`

Executes a benchmark from a YAML or JSON configuration file and a user pipeline module.

```bash
hyperbench run \
  --config examples/SpectraLift/spectralift_config_explicit_degradations.yaml \
  --pipeline-module examples/SpectraLift/spectralift_hyperbench_pipeline.py \
  --method-name SpectraLift \
  --input-backend numpy \
  --output-backend numpy \
  --device auto
```

### Arguments

| Flag | Required | Default | Description |
| :--- | :---: | :--- | :--- |
| `--config` | Yes | — | Path to benchmark config file (`.yaml`, `.yml`, or `.json`). |
| `--pipeline-module` | Yes | — | Path to a Python `.py` file exposing `run_pipeline(...)`, `PIPELINE`, `pipeline`, or `--pipeline-name`. |
| `--pipeline-name` | No | `None` | Explicit attribute name inside `--pipeline-module` to use as the pipeline object. |
| `--method-name` | No | `"pipeline_model"` | Method label written to the `method_name` CSV column. |
| `--input-backend` | No | `"numpy"` | Input tensor type passed to the pipeline (`numpy`, `tensorflow`, `torch`). |
| `--output-backend` | No | *(same as input)* | Expected output tensor type (`numpy`, `tensorflow`, `torch`). |
| `--device` | No | `"auto"` | Device policy (`auto`, `cpu`, `cuda`, `/GPU:0`). |
| `--shape-policy` | No | `"strict"` | Spatial alignment policy (`strict`, `crop`, `pad`). |
| `--hr-multiple` | No | `1` | Required HR spatial divisibility multiple. |
| `--lr-multiple` | No | `1` | Required LR spatial divisibility multiple. |
| `--add-batch-dim` | No | `False` | Pass 4D batched inputs `(1, H, W, C)` or `(1, C, H, W)` to the pipeline. |
| `--no-device-summary` | No | `False` | Suppress printing the PyTorch/TensorFlow device summary before execution. |

---

## 2. `hyperbench prepare` (CPU Stage)

Pre-computes `gt_hsi.npz`, `manifest.json`, and all valid `case_*.npz` degraded inputs
on CPU so GPU runtimes never spend compute on spatial convolution or SRF synthesis:

```bash
hyperbench prepare \
  --config config.yaml \
  --cache-dir ./cache/dc_mall
```

- `--config` *(required)*: Path to YAML/JSON benchmark config.
- `--cache-dir` *(optional)*: Output directory (falls back to `config.cache_dir` or `./hyperbench_cache`).

---

## 3. `hyperbench score` (CPU Stage)

Scores saved `case_*.npz` predictions on CPU and merges raw GPU timing/VRAM telemetry:

```bash
hyperbench score \
  --config config.yaml \
  --predictions-dir ./predictions/dc_mall/MyMethod \
  --timing-csv ./results/raw_dc_mall__MyMethod.csv \
  --output-csv ./results/scored_dc_mall__MyMethod.csv \
  --include-legacy-v1-metrics
```

| Flag | Required | Description |
| :--- | :---: | :--- |
| `--config` | Yes | Path to YAML/JSON benchmark config (used to load GT scene / cache and case ratios). |
| `--predictions-dir` | Yes | Directory containing `case_*.npz` files written via `save_predictions_dir`. |
| `--output-csv` | Yes | Destination path for the scored CSV table. |
| `--timing-csv` | No | Optional GPU run CSV (`training_time_sec`, `gpu_peak_memory_mb`, etc.) to merge by `case_id`. |
| `--include-legacy-v1-metrics` | No | Also append `V1_PSNR`, `V1_SSIM`, `V1_ERGAS`, and `V1_SAM` bridge columns. |

---

## Exit Codes

| Code | Meaning |
| :---: | :--- |
| `0` | Success (all executed cases succeeded) |
| `1` | Benchmark completed with one or more failed cases |
| `2` | Expected `HyperBenchError` (configuration, I/O, shape, or unsupported PSF/SRF) |
| `3` | Unexpected runtime exception |

---

## Standalone Demo Script (`cli/run_demo.py`)

For a minimal self-contained Python template demonstrating config loading,
`PipelineAdapter`, and `run_benchmark`, see [cli/cli_README.md](../cli/cli_README.md):

```bash
python cli/run_demo.py cli/configs/config_explicit_degradation_specs.yaml
```
