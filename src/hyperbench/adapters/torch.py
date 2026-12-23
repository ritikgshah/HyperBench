# Author: Ritik Shah

"""PyTorch model adapter for HyperBench."""

from __future__ import annotations

import numpy as np

from .base import BaseAdapter, ReconstructionInputs, ShapePolicy


Array = np.ndarray


class TorchModelAdapter(BaseAdapter):
    """Adapter for PyTorch models honoring ``input_layout`` and ``output_layout``."""

    def __init__(
        self,
        model,
        device: str = "cpu",
        name: str = "torch_model",
        shape_policy: ShapePolicy = "strict",
        hr_multiple: int = 1,
        lr_multiple: int = 1,
        input_layout: str = "chw",
        output_layout: str = "chw",
        add_batch_dim: bool = True,
    ) -> None:
        super().__init__(
            name=name,
            shape_policy=shape_policy,
            hr_multiple=hr_multiple,
            lr_multiple=lr_multiple,
        )
        in_lay = input_layout.strip().lower()
        out_lay = output_layout.strip().lower()
        if in_lay not in {"hwc", "chw"}:
            raise ValueError(f"input_layout must be 'hwc' or 'chw', got {input_layout!r}")
        if out_lay not in {"hwc", "chw"}:
            raise ValueError(f"output_layout must be 'hwc' or 'chw', got {output_layout!r}")

        self.model = model
        self.device = device
        self.input_layout = in_lay
        self.output_layout = out_lay
        self.add_batch_dim = add_batch_dim

        self.config.update(
            {
                "device": self.device,
                "input_layout": self.input_layout,
                "output_layout": self.output_layout,
                "add_batch_dim": self.add_batch_dim,
            }
        )

    def _to_torch(self, array: Array, torch):
        arr = np.asarray(array, dtype=np.float32)
        if self.input_layout == "chw":
            arr = np.transpose(arr, (2, 0, 1))
        if self.add_batch_dim:
            arr = np.expand_dims(arr, axis=0)
        return torch.as_tensor(np.ascontiguousarray(arr), dtype=torch.float32, device=self.device)

    def _from_torch(self, tensor, torch) -> Array:
        if not isinstance(tensor, torch.Tensor):
            tensor = torch.as_tensor(tensor, dtype=torch.float32)
        arr = tensor.detach().to("cpu").float().numpy()
        if self.add_batch_dim:
            if arr.ndim != 4 or arr.shape[0] != 1:
                raise ValueError(f"Expected batched PyTorch tensor with batch=1, got {arr.shape}")
            arr = arr[0]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D PyTorch output tensor, got {arr.shape}")
        if self.output_layout == "chw":
            arr = np.transpose(arr, (1, 2, 0))
        return np.ascontiguousarray(arr, dtype=np.float32)

    def predict(self, inputs: ReconstructionInputs) -> Array:
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "PyTorch is not installed. Install it separately before using "
                "TorchModelAdapter."
            ) from exc

        from hyperbench.utils import numpy_to_torch_matrix

        prepared = self.prepare_inputs(inputs)

        if hasattr(self.model, "eval"):
            self.model.eval()
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)

        lr = self._to_torch(prepared.lr_hsi, torch)
        hr = self._to_torch(prepared.hr_msi, torch)

        srf = (
            numpy_to_torch_matrix(prepared.srf, device=self.device)
            if prepared.srf is not None
            else None
        )
        psf = (
            numpy_to_torch_matrix(prepared.psf, device=self.device)
            if prepared.psf is not None
            else None
        )

        with torch.no_grad():
            output = self.model(lr, hr, srf=srf, psf=psf)

        output_hwc = self._from_torch(output, torch)
        output_hwc = self._restore_output_shape(output_hwc, prepared)
        return output_hwc.astype(np.float32)
