# CLI: Running HyperBench from the Command Line & Scripts

HyperBench v0.2.0 supports two reproducible, notebook-free execution pathways:

1. **The installed `hyperbench` CLI (`prepare`, `run`, `score`)** — recommended for
   production benchmarks and zero-waste cloud CPU/GPU splits.
2. **The standalone demo runner (`cli/run_demo.py`)** — a minimal, pure-NumPy Python
   template demonstrating config loading, `PipelineAdapter`, and `run_benchmark`.

---

## Folder Structure

```text
cli/
├── cli_README.md
├── run_demo.py
└── configs/
    ├── config_explicit_degradation_specs.yaml
    ├── config_explicit_degradation_specs.json
    ├── config_sweep.yaml
    └── config_sweep.json
```

---

## Option 1: Installed `hyperbench` CLI (Recommended)

After installing the package (`pip install hyperbench` or `pip install -e .`):

### Run a benchmark directly

```bash
hyperbench run \
  --config cli/configs/config_explicit_degradation_specs.yaml \
  --pipeline-module cli/run_demo.py \
  --method-name DemoNearestBaseline \
  --input-backend numpy \
  --output-backend numpy
```

### Cloud CPU / GPU Split Workflow

```bash
# Stage 1 (CPU): pre-generate degraded input cache once
hyperbench prepare \
  --config cli/configs/config_explicit_degradation_specs.yaml \
  --cache-dir ./hyperbench_cache/dc_mall

# Stage 2 (GPU): run model on cached inputs with compute_metrics: false
hyperbench run \
  --config path/to/gpu_config.yaml \
  --pipeline-module examples/SpectraLift/spectralift_hyperbench_pipeline.py \
  --method-name SpectraLift

# Stage 3 (CPU): score saved .npz predictions and merge GPU timings
hyperbench score \
  --config cli/configs/config_explicit_degradation_specs.yaml \
  --predictions-dir ./predictions/dc_mall/SpectraLift \
  --timing-csv ./outputs/raw_timings.csv \
  --output-csv ./outputs/scored_results.csv
```

See [docs/cli.md](../docs/cli.md) for all flags and exit codes.

---

## Option 2: Standalone Demo Script (`cli/run_demo.py`)

Run from the **repository root** (requires a downloaded `.mat` scene in `data/`, see
[data/README.md](../data/README.md)):

```bash
# Explicit degradation list (YAML or JSON)
python cli/run_demo.py cli/configs/config_explicit_degradation_specs.yaml
python cli/run_demo.py cli/configs/config_explicit_degradation_specs.json

# Parameter sweep (both YAML and JSON are fully supported in v0.2.0)
python cli/run_demo.py cli/configs/config_sweep.yaml
python cli/run_demo.py cli/configs/config_sweep.json
```

> **Note:** `cli/run_demo.py` uses a trivial pure-NumPy nearest-neighbor upsampling
> baseline solely to verify end-to-end execution without GPU or deep learning
> dependencies. For real research models (`SpectraLift`, `SpectraMorph`, `MIAE`,
> `C2FF`, `SDP`, `SSSR`), see [examples/examples_README.md](../examples/examples_README.md).

---

## Explicit Mode vs. Sweep Mode

- **Explicit mode (`degradation_specs` present):** Executes the exact list of
  `(downsample_ratio, msi_band_count, spatial_snr_db, spectral_snr_db)` tuples for
  every PSF in `psf_names`.
- **Sweep mode (`degradation_specs` omitted):** Expands the Cartesian product of
  `psf_names × psf_sigmas × psf_kernel_radii × downsample_ratio_to_spatial_snr_db × msi_band_counts × spectral_snr_dbs`.
  In v0.2.0, string ratio keys in JSON (`{"4": 35.0, "8": 30.0}`) are automatically
  coerced to integers, so YAML and JSON sweep configs behave identically.
