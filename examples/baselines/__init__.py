# Author: Ritik Shah

"""Unified registry and HyperBench v0.2 PipelineAdapter factory for all 6 benchmark methods.

Imports TensorFlow or PyTorch pipelines lazily so single-framework GPU processes
never initialize both CUDA runtimes simultaneously.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from hyperbench import PipelineAdapter


AVAILABLE_METHODS = (
    "SpectraLift",
    "SpectraMorph",
    "MIAE",
    "C2FF",
    "SDP",
    "SSSR",
)

_METHOD_CANONICAL = {
    "spectralift": "SpectraLift",
    "spectramorph": "SpectraMorph",
    "miae": "MIAE",
    "c2ff": "C2FF",
    "sdp": "SDP",
    "sssr": "SSSR",
}


def canonical_method_name(method_name: str) -> str:
    """Normalize a method name to its canonical benchmark identifier."""
    key = str(method_name).strip().lower().replace("-", "").replace("_", "")
    if key not in _METHOD_CANONICAL:
        raise ValueError(
            f"Unknown method {method_name!r}. Available methods: {list(AVAILABLE_METHODS)}"
        )
    return _METHOD_CANONICAL[key]


def _ensure_examples_on_path() -> None:
    examples_dir = Path(__file__).resolve().parents[1]
    examples_str = str(examples_dir)
    if examples_str not in sys.path:
        sys.path.insert(0, examples_str)


def build_method_pipeline(method_name: str, **pipeline_kwargs: Any):
    """Instantiate one of the 6 HSR pipelines with optional hyperparameter overrides."""
    canonical = canonical_method_name(method_name)
    _ensure_examples_on_path()

    if canonical == "SpectraLift":
        from SpectraLift.spectralift_hyperbench_pipeline import SpectraLiftPipeline

        return SpectraLiftPipeline(**pipeline_kwargs)

    if canonical == "SpectraMorph":
        from SpectraMorph.spectramorph_hyperbench_pipeline import SpectraMorphPipeline

        return SpectraMorphPipeline(**pipeline_kwargs)

    if canonical == "MIAE":
        from baselines.miae_hyperbench_pipeline import MIAEPipeline

        return MIAEPipeline(**pipeline_kwargs)

    if canonical == "C2FF":
        from baselines.c2ff_hyperbench_pipeline import C2FFPipeline

        return C2FFPipeline(**pipeline_kwargs)

    if canonical == "SDP":
        from baselines.sdp_hyperbench_pipeline import SDPPipeline

        return SDPPipeline(**pipeline_kwargs)

    if canonical == "SSSR":
        from baselines.sssr_hyperbench_pipeline import SSSRPipeline

        return SSSRPipeline(**pipeline_kwargs)

    raise AssertionError(f"Unhandled canonical method: {canonical}")


def build_method_adapter(
    method_name: str,
    *,
    adapter_name: str | None = None,
    **pipeline_kwargs: Any,
) -> PipelineAdapter:
    """Wrap any of the 6 HSR methods in a HyperBench ``PipelineAdapter``."""
    canonical = canonical_method_name(method_name)
    pipeline = build_method_pipeline(canonical, **pipeline_kwargs)
    return PipelineAdapter(
        pipeline=pipeline,
        name=adapter_name or canonical,
        input_backend="numpy",
        output_backend="numpy",
        add_batch_dim=False,
        device="auto",
    )


__all__ = [
    "AVAILABLE_METHODS",
    "build_method_adapter",
    "build_method_pipeline",
    "canonical_method_name",
]
