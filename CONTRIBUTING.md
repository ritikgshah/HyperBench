# Contributing to HyperBench

We welcome contributions that expand HyperBench's physical realism, sensor coverage,
evaluation metrics, and open-source baseline integrations.

---

## Development Setup

```bash
git clone https://github.com/ritikgshah/HyperBench.git
cd HyperBench
pip install -e ".[dev,viz]"
```

Run the core test suite and linter before opening a pull request:

```bash
pytest -k "not official_method_fidelity_contracts"
ruff check src/hyperbench tests
```

*(Running `test_official_method_fidelity_contracts` additionally requires PyTorch and
TensorFlow installed in your environment.)*

---

## Ways to Contribute

### 1. New Optical PSFs
- Add a pure NumPy/SciPy kernel generator in `src/hyperbench/degradations/psf.py`.
- All incoherent optical intensity PSFs must be 2D, finite, strictly non-negative,
  and normalized to unit sum (`_normalize_kernel(..., allow_signed=False)`).
- Register the kernel in `AVAILABLE_PSFS` and add unit tests in `tests/test_hyperbench_v02.py`.

### 2. New Sensor Wavelength Grids & SRFs
- Add verified physical band-center wavelengths (in nm) to `SCENE_WAVELENGTH_BUILDERS`
  and `resolve_scene_wavelengths` in `src/hyperbench/degradations/srf.py`, citing the
  sensor specification and any excised atmospheric absorption channels.
- Document the scene's provenance, `.mat` key, dimensions, and compatible MSI sensors
  in `data/README.md`.

### 3. New Evaluation Metrics
- Implement vectorized float64 functions in `src/hyperbench/metrics/` and register
  them in `AVAILABLE_METRICS`.
- Document units, range, monotonicity (higher/lower is better), and edge-case handling
  (zero-error, flat regions, zero-norm spectra) in `docs/metrics.md`.

### 4. New Baseline Method Integrations
- Place new method integrations under `examples/<MethodName>/` (or `examples/baselines/`)
  implementing the standard `run_pipeline(HR_MSI, LR_HSI, srf, psf=None, metadata=None)`
  contract.
- Match the published method's architecture, optimization schedule, and forward-operator
  handling (`metadata["system_psf"]`, `metadata["sampling_offset"]`,
  `metadata["downsample_mode"]`).
- Include explicit and sweep YAML configs plus citation/license attribution in `NOTICE`.
- Never commit large binary datasets (`.mat`), model checkpoints, or unverified metrics.

---

## Pull Request Checklist

- [ ] Code passes `pytest` and `ruff check src/hyperbench tests`.
- [ ] Public API changes are exported in `src/hyperbench/__init__.py` and documented
      in `docs/` and `CHANGELOG.md`.
- [ ] No dataset files (`.mat`), cache archives, or temporary logs are staged.
- [ ] All numerical and physical claims (wavelengths, kernel definitions, metric units)
      are verified by automated tests.
