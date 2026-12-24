# Examples: Research-Model Integrations in HyperBench v0.2.0

The `examples/` directory provides **six complete, publication-faithful unsupervised
hyperspectral super-resolution (HSR) integrations** across TensorFlow and PyTorch,
together with the multi-scene study orchestration scripts used for the HyperBench v0.2
cross-method evaluation.

---

## Included Methods (6 Unsupervised / Self-Supervised HSR Methods)

| Method | Venue | Framework | Uses SRF? | Uses PSF? | Pipeline Module |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **SpectraLift** | IEEE WHISPERS 2025 | TensorFlow | Yes | No (blind) | `examples/SpectraLift/spectralift_hyperbench_pipeline.py` |
| **SpectraMorph** | IEEE ICASSP 2026 | TensorFlow | Yes | No (blind) | `examples/SpectraMorph/spectramorph_hyperbench_pipeline.py` |
| **SSSR** | Scientific Reports 2024 | TensorFlow | No | Yes (`system_psf`) | `examples/baselines/sssr_hyperbench_pipeline.py` |
| **C2FF (UMC2FF)** | IEEE GRSL 2023 | PyTorch | Yes | Yes (`system_psf`) | `examples/baselines/c2ff_hyperbench_pipeline.py` |
| **MIAE** | IEEE TGRS 2022 | PyTorch | Yes | Yes (`system_psf`) | `examples/baselines/miae_hyperbench_pipeline.py` |
| **SDP** | IEEE TGRS 2024 | PyTorch | Yes | Yes (`system_psf`) | `examples/baselines/sdp_hyperbench_pipeline.py` |

See [NOTICE](../NOTICE) for full paper references, official upstream repository URLs,
and licensing notices for the four third-party baseline integrations (`SSSR`, `C2FF`,
`MIAE`, `SDP`).

---

## Directory Structure

```text
examples/
├── examples_README.md
├── SpectraLift/
│   ├── spectralift_hyperbench_integration.ipynb
│   ├── spectralift_hyperbench_pipeline.py
│   ├── spectralift_config_explicit_degradations.yaml
│   ├── spectralift_sweep_config.yaml
│   └── outputs/
├── SpectraMorph/
│   ├── spectramorph_hyperbench_integration.ipynb
│   ├── spectramorph_hyperbench_pipeline.py
│   ├── spectramorph_config_explicit_degradations.yaml
│   ├── spectramorph_sweep_config.yaml
│   └── outputs/
└── baselines/
    ├── sssr_hyperbench_pipeline.py      # SSSR (TensorFlow)
    ├── c2ff_hyperbench_pipeline.py      # C2FF / UMC2FF (PyTorch)
    ├── miae_hyperbench_pipeline.py      # MIAE (PyTorch)
    ├── sdp_hyperbench_pipeline.py       # SDP (PyTorch)
    ├── configs/
    │   ├── sssr_explicit_config.yaml
    │   ├── c2ff_explicit_config.yaml
    │   ├── miae_explicit_config.yaml
    │   └── sdp_explicit_config.yaml
    ├── study_protocol.py                # 5-scene × 10-PSF × 7-(r,c) protocol & 6-method sharding
    ├── run_shard_job.py                 # Single (scene, method) subprocess worker
    ├── run_colab_study.py               # Disconnect-proof multi-shard CLI orchestrator
    └── score_and_plot_study.py          # CPU metric scorer, summary tables & paper plots
```

---

## Running Any of the 6 Methods via `hyperbench run`

Install HyperBench with baseline extras (`pip install -e ".[baselines]"`) plus
TensorFlow (for `SpectraLift`, `SpectraMorph`, `SSSR`) and/or PyTorch (for `C2FF`,
`MIAE`, `SDP`), and place the `.mat` scenes in `data/` (see [data/README.md](../data/README.md)).

Run from the **repository root**:

```bash
# SpectraLift (TensorFlow)
hyperbench run \
  --config examples/SpectraLift/spectralift_config_explicit_degradations.yaml \
  --pipeline-module examples/SpectraLift/spectralift_hyperbench_pipeline.py \
  --method-name SpectraLift

# SpectraMorph (TensorFlow)
hyperbench run \
  --config examples/SpectraMorph/spectramorph_config_explicit_degradations.yaml \
  --pipeline-module examples/SpectraMorph/spectramorph_hyperbench_pipeline.py \
  --method-name SpectraMorph

# SSSR (TensorFlow)
hyperbench run \
  --config examples/baselines/configs/sssr_explicit_config.yaml \
  --pipeline-module examples/baselines/sssr_hyperbench_pipeline.py \
  --method-name SSSR

# C2FF / UMC2FF (PyTorch)
hyperbench run \
  --config examples/baselines/configs/c2ff_explicit_config.yaml \
  --pipeline-module examples/baselines/c2ff_hyperbench_pipeline.py \
  --method-name C2FF

# MIAE (PyTorch)
hyperbench run \
  --config examples/baselines/configs/miae_explicit_config.yaml \
  --pipeline-module examples/baselines/miae_hyperbench_pipeline.py \
  --method-name MIAE

# SDP (PyTorch)
hyperbench run \
  --config examples/baselines/configs/sdp_explicit_config.yaml \
  --pipeline-module examples/baselines/sdp_hyperbench_pipeline.py \
  --method-name SDP
```

Every pipeline file also supports standalone execution directly as a Python script, e.g.:

```bash
python examples/baselines/miae_hyperbench_pipeline.py examples/baselines/configs/miae_explicit_config.yaml
```

---

## Reproducing the Full 5-Scene × 10-PSF × 6-Method Study (`1,740` Runs)

`examples/baselines/study_protocol.py` defines the canonical HyperBench v0.2
cross-method benchmark protocol:

- **5 Scenes:** Washington DC Mall (`70` cases), Kennedy Space Center (`70` cases),
  Pavia University (`50` cases), Pavia Centre (`50` cases), Botswana (`50` cases) $\to$
  `290` valid cases per method (`1,740` reconstructions across all 6 methods).
- **10 Corrected Optical PSFs** (`sigma=3.4`, `kernel_radius=7`), composed into
  system PSFs $K = P_{\text{optics}} \circledast B_r$ with symmetric padding and
  detector-center sampling phase `offset = r // 2`.
- **7 `(r, c)` Operating Points** with physical wavelengths and `min_srf_coverage=0.80`.
- **6 Clean Method Shards (`1 Method = 1 Shard`):** Orchestrated via
  `examples/baselines/run_colab_study.py` with fresh per-job OS subprocess isolation,
  clean pre-case GPU VRAM resets (`gpu_baseline_memory_mb = 0.0 MB`), and crash-safe
  per-case resume.
- **Decoupled CPU Scoring & Paper Artifact Generation:** Performed on CPU via
  `examples/baselines/score_and_plot_study.py`, which computes native float64 metrics,
  optional `V1_*` bridge metrics, summary CSVs, LaTeX tables, and publication-ready
  robustness figures.
