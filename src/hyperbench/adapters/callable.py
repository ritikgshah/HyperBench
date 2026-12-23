# Author: Ritik Shah

"""Callable adapter for HyperBench."""

from __future__ import annotations

import inspect
from typing import Any, Callable

import numpy as np

from hyperbench.utils import numpy_prediction_to_hwc

from .base import BaseAdapter, ReconstructionInputs, ShapePolicy


Array = np.ndarray


class CallableAdapter(BaseAdapter):
    """Wrap a plain Python callable as a HyperBench adapter.

    Supports both ``fn(lr_hsi, hr_msi, srf=..., psf=..., metadata=...)`` and
    keyword-named ``fn(HR_MSI=..., LR_HSI=..., srf=..., psf=..., metadata=...)``
    signatures automatically.
    """

    def __init__(
        self,
        fn: Callable,
        name: str = "callable_model",
        shape_policy: ShapePolicy = "strict",
        hr_multiple: int = 1,
        lr_multiple: int = 1,
    ) -> None:
        super().__init__(
            name=name,
            shape_policy=shape_policy,
            hr_multiple=hr_multiple,
            lr_multiple=lr_multiple,
        )
        self.fn = fn

    def _invoke(self, prepared: ReconstructionInputs) -> Any:
        try:
            sig = inspect.signature(self.fn)
            param_names = list(sig.parameters.keys())
        except (TypeError, ValueError):
            param_names = []

        if param_names[:2] == ["HR_MSI", "LR_HSI"]:
            return self.fn(
                HR_MSI=prepared.hr_msi,
                LR_HSI=prepared.lr_hsi,
                srf=prepared.srf,
                psf=prepared.psf,
                metadata=prepared.metadata,
            )

        if "lr_hsi" in param_names and "hr_msi" in param_names:
            return self.fn(
                lr_hsi=prepared.lr_hsi,
                hr_msi=prepared.hr_msi,
                srf=prepared.srf,
                psf=prepared.psf,
                metadata=prepared.metadata,
            )

        return self.fn(
            prepared.lr_hsi,
            prepared.hr_msi,
            srf=prepared.srf,
            psf=prepared.psf,
            metadata=prepared.metadata,
        )

    def predict(self, inputs: ReconstructionInputs) -> Any:
        prepared = self.prepare_inputs(inputs)
        result = self._invoke(prepared)

        if isinstance(result, tuple):
            if len(result) != 2 or not isinstance(result[1], dict):
                raise ValueError(
                    "CallableAdapter functions may return either prediction or "
                    "(prediction, stats_dict)."
                )
            prediction, stats = result
            prediction = numpy_prediction_to_hwc(prediction, remove_batch_dim=True)
            prediction = self._restore_output_shape(prediction, prepared)
            return prediction.astype(np.float32), stats

        prediction = numpy_prediction_to_hwc(result, remove_batch_dim=True)
        prediction = self._restore_output_shape(prediction, prepared)
        return prediction.astype(np.float32)
