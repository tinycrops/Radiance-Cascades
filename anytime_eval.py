import argparse
import math
import time

import numpy as np
import torch
from torch.optim import Adam
from tqdm import trange

from cascades import CascadedField
from cascades.cascaded_field import multi_scale_residual_loss


def set_seed(seed: int) -> None:
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


def synthetic_function(x: torch.Tensor) -> torch.Tensor:
	low = (
		torch.sin(1.25 * math.pi * x[..., 0])
		+ (torch.cos(1.0 * math.pi * x[..., 1]) if x.shape[-1] > 1 else 0.0)
	)
	hi = torch.sin(8.0 * math.pi * (x[..., 0] + 0.5 * (x[..., 1] if x.shape[-1] > 1 else 0.0)))
	return (low + 0.33 * hi).unsqueeze(-1)


def sample_batch(batch_size: int, input_dim: int, device: torch.device) -> torch.Tensor:
	return torch.rand(batch_size, input_dim, device=device) * 2.0 - 1.0


def train_teacher(
	input_dim: int,
	output_dim: int,
	num_levels: int,
	hidden_dim: int,
	layers_per_level: int,
	batch_size: int,
	epochs: int,
	lr: float,
	device: torch.device,
) -> CascadedField:
	model = CascadedField(
		input_dim=input_dim,
		output_dim=output_dim,
		num_levels=num_levels,
		hidden_dim=hidden_dim,
		layers_per_level=layers_per_level,
		early_exit_threshold=None,
	).to(device)
	opt = Adam(model.parameters(), lr=lr)
	for _ in trange(epochs, desc="train-teacher", ncols=100):
		x = sample_batch(batch_size, input_dim, device)
		y = synthetic_function(x)
		out = model(x, return_per_level=True)
		loss, _ = multi_scale_residual_loss(
			residuals=out["residuals"],
			cumulative=out["cumulative"],
			target=y,
			enabled_levels=num_levels,
			consistency_weight=0.25,
		)
		opt.zero_grad(set_to_none=True)
		loss.backward()
		opt.step()
	return model


def eval_anytime(model: CascadedField, input_dim: int, batch_size: int, device: torch.device) -> None:
	model.eval()
	x = sample_batch(batch_size, input_dim, device)
	y = synthetic_function(x)

	use_cuda = device.type == "cuda"
	def sync():
		if use_cuda:
			torch.cuda.synchronize()

	max_L = model.num_levels
	print("levels, mse, ms per batch")
	for L in range(1, max_L + 1):
		with torch.no_grad():
			sync()
			t0 = time.time()
			pred, used = model.inference_with_early_exit(x, max_levels=L)
			sync()
			ms = (time.time() - t0) * 1000.0
			mse = (pred - y).pow(2).mean().item()
			print(f"{L}, {mse:.6f}, {ms:.2f}")


def main():
	p = argparse.ArgumentParser()
	p.add_argument("--input-dim", type=int, default=2)
	p.add_argument("--output-dim", type=int, default=1)
	p.add_argument("--num-levels", type=int, default=5)
	p.add_argument("--hidden-dim", type=int, default=96)
	p.add_argument("--layers-per-level", type=int, default=2)
	p.add_argument("--batch-size", type=int, default=65536)
	p.add_argument("--epochs", type=int, default=800)
	p.add_argument("--lr", type=float, default=3e-4)
	p.add_argument("--seed", type=int, default=0)
	args = p.parse_args()

	use_cuda = torch.cuda.is_available()
	device = torch.device("cuda" if use_cuda else "cpu")
	print(f"Using device: {device}")
	set_seed(args.seed)

	model = train_teacher(
		input_dim=args.input_dim,
		output_dim=args.output_dim,
		num_levels=args.num_levels,
		hidden_dim=args.hidden_dim,
		layers_per_level=args.layers_per_level,
		batch_size=args.batch_size,
		epochs=args.epochs,
		lr=args.lr,
		device=device,
	)
	eval_anytime(model, args.input_dim, args.batch_size, device)


if __name__ == "__main__":
	main()
