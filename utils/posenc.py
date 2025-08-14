from typing import Optional

import torch
from torch import Tensor


def fourier_encode(
    x: Tensor,
    num_frequencies: int,
    include_input: bool = True,
    log_sampling: bool = True,
) -> Tensor:
    """Apply Fourier positional encoding to inputs in [-1, 1].

    Args:
        x: [B, D] input tensor.
        num_frequencies: number of frequency bands.
        include_input: if True, concatenate the original x.
        log_sampling: if True, frequencies are 2^k; else linearly spaced.

    Returns:
        [B, D * (include_input?1:0 + 2 * num_frequencies)] encoded tensor.
    """
    if x.dim() != 2:
        x = x.view(x.shape[0], -1)
    device = x.device
    dims = x.shape[-1]

    if log_sampling:
        freq_bands = 2.0 ** torch.linspace(0, num_frequencies - 1, num_frequencies, device=device)
    else:
        freq_bands = torch.linspace(1.0, 2.0 ** (num_frequencies - 1), num_frequencies, device=device)

    encodings = []
    if include_input:
        encodings.append(x)

    # scale inputs from [-1, 1] to [0, 1] for frequency stability (optional)
    # but here we keep as-is and rely on sin/cos periodicity
    for freq in freq_bands:
        for fn in (torch.sin, torch.cos):
            encodings.append(fn(x * freq * torch.pi))

    return torch.cat(encodings, dim=-1)
