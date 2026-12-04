"""3D sliding-window inference with the pretrained SegResNet.

Matches the bundle inferer: SlidingWindowInferer(roi_size=[240,240,160], sw_batch_size=1,
overlap=0.5) with constant blending and zero padding (MONAI defaults), AMP fp16 on CUDA,
followed by sigmoid. Volumes smaller than the ROI along an axis (e.g. 155 < 160 slices)
are zero-padded internally by ``sliding_window_inference`` and the output is cropped back
to the original size, so prediction geometry is unchanged.

CUDA OOM fallback: retry with output stitching on CPU (``device='cpu'``,
``sw_device=cuda``) which yields the same windows/blending; only if that also fails is a
smaller ROI tried, which is recorded as a deviation from the bundle configuration.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from monai.inferers import sliding_window_inference

from .model import LoadedModel
from .model_registry import inference_settings, read_bundle_configs


@dataclass
class InferenceSettings:
    roi_size: tuple[int, int, int] = (240, 240, 160)
    sw_batch_size: int = 1
    overlap: float = 0.5
    amp: bool = True
    mode: str = "constant"

    @classmethod
    def from_bundle(cls, bundle_dir) -> "InferenceSettings":
        inf, _ = read_bundle_configs(bundle_dir)
        s = inference_settings(inf)
        return cls(roi_size=tuple(s["roi_size"]), sw_batch_size=int(s["sw_batch_size"]),
                   overlap=float(s["overlap"]), amp=bool(s["amp"]))


@dataclass
class InferenceResult:
    probabilities: np.ndarray          # [3, X, Y, Z] float32 sigmoid probabilities
    inference_time_s: float            # GPU forward (sliding window) incl. H2D, synchronized
    transfer_time_s: float             # D2H copy + sigmoid
    peak_vram_bytes: int | None
    peak_vram_reserved_bytes: int | None
    device: str
    gpu_name: str | None
    precision: str
    settings: dict
    fallback_used: str | None = None
    warnings: list[str] = field(default_factory=list)


def _run(model: LoadedModel, x: torch.Tensor, s: InferenceSettings, stitch_device) -> torch.Tensor:
    use_amp = s.amp and model.device.type == "cuda"
    with torch.inference_mode():
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            return sliding_window_inference(
                inputs=x, roi_size=s.roi_size, sw_batch_size=s.sw_batch_size, predictor=model.network,
                overlap=s.overlap, mode=s.mode, sw_device=model.device, device=stitch_device,
            )


def run_inference(model: LoadedModel, image: np.ndarray, settings: InferenceSettings | None = None,
                  allow_roi_fallback: bool = True) -> InferenceResult:
    """Run inference on a normalized [4, X, Y, Z] array."""
    s = settings or InferenceSettings()
    if image.ndim != 4 or image.shape[0] != int(model.network_def.get("in_channels", 4)):
        raise ValueError(f"expected [4, X, Y, Z] input, got {image.shape}")
    dev = model.device
    is_cuda = dev.type == "cuda"
    gpu_name = torch.cuda.get_device_name(dev) if is_cuda else None
    warnings: list[str] = []
    fallback = None
    attempts = [("default", s, dev)]
    if is_cuda:
        attempts.append(("cpu_stitching", s, torch.device("cpu")))
        if allow_roi_fallback:
            attempts.append(("cpu_stitching_roi160", InferenceSettings((160, 160, 160), s.sw_batch_size, s.overlap, s.amp, s.mode), torch.device("cpu")))

    x_cpu = torch.from_numpy(np.ascontiguousarray(image))[None]
    last_exc = None
    for name, st, stitch_dev in attempts:
        try:
            if is_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            x = x_cpu.to(dev, non_blocking=False)
            logits = _run(model, x, st, stitch_dev)
            if is_cuda:
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            probs = torch.sigmoid(logits.float())[0].cpu().numpy().astype(np.float32)
            if is_cuda:
                torch.cuda.synchronize(dev)
            t2 = time.perf_counter()
            peak = torch.cuda.max_memory_allocated(dev) if is_cuda else None
            peak_res = torch.cuda.max_memory_reserved(dev) if is_cuda else None
            del x, logits
            if name != "default":
                fallback = name
                warnings.append(f"CUDA OOM with bundle settings; used fallback '{name}' (roi={st.roi_size})")
            if not np.all(np.isfinite(probs)):
                raise FloatingPointError("non-finite values in model output")
            return InferenceResult(
                probabilities=probs, inference_time_s=t1 - t0, transfer_time_s=t2 - t1,
                peak_vram_bytes=peak, peak_vram_reserved_bytes=peak_res, device=str(dev), gpu_name=gpu_name,
                precision="amp-fp16" if (st.amp and is_cuda) else "fp32",
                settings={"roi_size": list(st.roi_size), "sw_batch_size": st.sw_batch_size, "overlap": st.overlap,
                          "blend_mode": st.mode, "padding": "constant 0", "stitch_device": str(stitch_dev),
                          "amp": bool(st.amp and is_cuda)},
                fallback_used=fallback, warnings=warnings,
            )
        except torch.cuda.OutOfMemoryError as exc:
            last_exc = exc
            warnings.append(f"CUDA out of memory during attempt '{name}': {str(exc).splitlines()[0]}")
            torch.cuda.empty_cache()
            continue
    raise RuntimeError("CUDA out of memory in all inference attempts: " + " | ".join(warnings)) from last_exc
