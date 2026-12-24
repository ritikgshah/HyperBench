# Tutorial Notebooks Overview (HyperBench v0.2.0)

Work through these seven notebooks in order to learn every part of HyperBench — from
loading MATLAB scenes to orchestrating reproducible multi-condition benchmarks.

> **Prerequisites:** `pip install "hyperbench[notebooks]"` (and download at least one
> `.mat` scene into `data/`; see [data/README.md](../data/README.md)).

---

### Notebook Sequence

1. **[01_hyperbench_quickstart.ipynb](./01_hyperbench_quickstart.ipynb)** —
   Minimal end-to-end HyperBench workflow: load and align a scene, generate LR-HSI and
   HR-MSI degradations, run a simple baseline, and compute full-reference metrics.

2. **[02_loading_and_visualization.ipynb](./02_loading_and_visualization.ipynb)** —
   Loading MATLAB v5/v7.3 `.mat` cubes, 32-aligned cropping, percentile normalization,
   printing cube statistics, and visualizing single bands, RGB composites, and pixel spectra.

3. **[03_degradations_tutorial.ipynb](./03_degradations_tutorial.ipynb)** —
   Deep dive into the synthetic degradation pipeline: all 10 optical PSF families,
   detector-integrated system PSF composition ($K = P_{\text{optics}} \circledast B_r$),
   physical scene wavelengths, Gaussian SRFs (`c = 3, 4, 8, 16`), 80% coverage gating,
   and band-wise AWGN.

4. **[04_metrics_and_evaluation.ipynb](./04_metrics_and_evaluation.ipynb)** —
   Native float64 evaluation metrics (`RMSE`, `PSNR`, `SSIM`, `UIQI`, exact-ratio
   `ERGAS`, and zero-norm-masked `SAM` in degrees), clipping diagnostics, and legacy
   v0.1 bridge comparisons (`legacy_v1=True`).

5. **[05_model_interface_and_adapters_final.ipynb](./05_model_interface_and_adapters_final.ipynb)** —
   Implementing `run_pipeline(HR_MSI, LR_HSI, srf, psf=None, metadata=None)`, returning
   optional hardware/efficiency `stats`, and connecting models via `PipelineAdapter`,
   `CallableAdapter`, `TorchModelAdapter`, and `TensorFlowModelAdapter`.

6. **[06_framework_conversion_tutorial.ipynb](./06_framework_conversion_tutorial.ipynb)** —
   Converting cubes and PSF/SRF matrices cleanly between NumPy, TensorFlow, and PyTorch
   (`HWC` vs. `CHW`, optional batch dimensions, and automatic CPU/GPU device selection).

7. **[07_end_to_end_benchmark_pipeline.ipynb](./07_end_to_end_benchmark_pipeline.ipynb)** —
   Full experiment orchestration with `DegradationSpec` explicit configs, YAML/JSON
   parameter sweeps, `run_benchmark(...)`, incremental schema-safe CSV logging,
   crash-safe `resume=True`, and CPU/GPU split (`prepare_benchmark_cache` /
   `score_saved_predictions`).

---

### Next Steps

After completing Notebook 07:
- Try the command-line workflow in [cli/cli_README.md](../cli/cli_README.md).
- Explore all **6 real research-model integrations** in [examples/examples_README.md](../examples/examples_README.md).
