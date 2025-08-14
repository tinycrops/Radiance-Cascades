import argparse
import math
import os
from typing import Tuple

import numpy as np
import torch
from torch import Tensor
from torch import nn
from torch.optim import Adam
from tqdm import trange

from cascades import CascadedField
from cascades.cascaded_field import multi_scale_residual_loss


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def synthetic_function(x: Tensor) -> Tensor:
    """A target with both low and high-frequency components."""
    # x in [-1, 1]
    # Low-frequency part
    low = (
        torch.sin(1.25 * math.pi * x[..., 0])
        + (torch.cos(1.0 * math.pi * x[..., 1]) if x.shape[-1] > 1 else 0.0)
        + (torch.sin(0.75 * math.pi * x[..., 2]) if x.shape[-1] > 2 else 0.0)
    )
    # High-frequency detail
    hi = torch.sin(8.0 * math.pi * (x[..., 0] + 0.5 * (x[..., 1] if x.shape[-1] > 1 else 0.0)))
    y = low + 0.33 * hi
    return y.unsqueeze(-1)


def sample_batch(batch_size: int, input_dim: int, device: torch.device) -> Tensor:
    x = torch.rand(batch_size, input_dim, device=device) * 2.0 - 1.0  # [-1, 1]
    return x


def train(
    input_dim: int,
    output_dim: int,
    num_levels: int,
    hidden_dim: int,
    layers_per_level: int,
    batch_size: int,
    epochs: int,
    lr: float,
    curriculum_warmup: float,
    early_exit_threshold: float,
    seed: int,
) -> None:
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    print(f"Using device: {device}")

    set_seed(seed)

    model = CascadedField(
        input_dim=input_dim,
        output_dim=output_dim,
        num_levels=num_levels,
        hidden_dim=hidden_dim,
        layers_per_level=layers_per_level,
        early_exit_threshold=early_exit_threshold,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=lr)

    # Determine how many epochs to allocate per level (simple linear curriculum)
    level_unlock_epochs = [
        int(curriculum_warmup * epochs * (i + 1) / num_levels) for i in range(num_levels)
    ]

    for epoch in trange(epochs, desc="training", ncols=100):
        # Determine enabled levels for this epoch
        enabled_levels = 1
        for i, e in enumerate(level_unlock_epochs):
            if epoch >= e:
                enabled_levels = i + 2  # levels are 1-indexed in this scheme
        enabled_levels = min(enabled_levels, num_levels)

        x = sample_batch(batch_size, input_dim, device)
        y = synthetic_function(x)

        model.train()
        outputs = model(x, return_per_level=True)
        residuals = outputs["residuals"]  # [B, L, D]
        cumulative = outputs["cumulative"]  # [B, L, D]
        final = outputs["final"]

        loss, logs = multi_scale_residual_loss(
            residuals=residuals,
            cumulative=cumulative,
            target=y,
            enabled_levels=enabled_levels,
            level_weights=None,
            consistency_weight=0.25,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % max(1, epochs // 20) == 0:
            with torch.no_grad():
                mse_final = (final - y).pow(2).mean().item()
                print(
                    f"epoch={epoch+1} enabled_levels={enabled_levels} "
                    f"loss={logs['total_loss'].item():.6f} final_mse={mse_final:.6f}"
                )

    # Demonstrate early-exit inference
    model.eval()
    with torch.no_grad():
        x = sample_batch(8192, input_dim, device)
        y = synthetic_function(x)
        pred, levels_used = model.inference_with_early_exit(x)
        mse = (pred - y).pow(2).mean().item()
        print(f"early-exit levels_used={levels_used} mse={mse:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dim", type=int, default=3)
    parser.add_argument("--output-dim", type=int, default=1)
    parser.add_argument("--num-levels", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--layers-per-level", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--curriculum-warmup", type=float, default=0.5, help="fraction of epochs spent enabling levels")
    parser.add_argument("--early-exit-threshold", type=float, default=1e-4, help="avg residual energy threshold for early exit")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # Honor user's preference to utilize GPU when available
    if not torch.cuda.is_available():
        print("CUDA not available; running on CPU.")

    train(
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        num_levels=args.num_levels,
        hidden_dim=args.hidden_dim,
        layers_per_level=args.layers_per_level,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        curriculum_warmup=args.curriculum_warmup,
        early_exit_threshold=args.early_exit_threshold,
        seed=args.seed,
    )
