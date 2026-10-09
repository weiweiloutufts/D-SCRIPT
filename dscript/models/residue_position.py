"""Parameter-free positions for per-protein projected residue features."""

import math

import torch


def add_residue_position(values: torch.Tensor, mode: str = "none") -> torch.Tensor:
    """Add unit-scale sinusoidal positions, restarting at zero for each protein.

    Input is [batch, residues, channels]. Construct in float32 (float64 for
    float64 inputs), then cast to the feature dtype for mixed-precision runs.
    No buffers or parameters are added to checkpoints.
    """
    if mode == "none":
        return values
    if mode != "sinusoidal":
        raise ValueError("residue position encoding must be none or sinusoidal")
    length, width = values.shape[-2:]
    dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
    positions = torch.arange(length, device=values.device, dtype=dtype)[:, None]
    frequency = torch.exp(
        torch.arange(0, width, 2, device=values.device, dtype=dtype)
        * (-math.log(10000.0) / width)
    )
    angles = positions * frequency
    encoding = torch.empty(length, width, device=values.device, dtype=dtype)
    encoding[:, 0::2] = angles.sin()
    encoding[:, 1::2] = angles[:, :width // 2].cos()
    return values + encoding.to(dtype=values.dtype)
