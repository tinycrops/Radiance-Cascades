import argparse
import math
from typing import Tuple

import imageio
import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from tqdm import trange

from cascades import CascadedField
from cascades.cascaded_field import multi_scale_residual_loss
from utils.posenc import fourier_encode
from utils.grid_encoder import MultiResGridEncoder


def set_seed(seed: int) -> None:
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


def synthetic_rgb(xy: torch.Tensor, t: float) -> torch.Tensor:
	# xy in [-1,1]^2 → RGB in [-1,1]
	x, y = xy[..., 0], xy[..., 1]
	phase = 2 * math.pi * t
	phase_sin = math.sin(phase)
	# smoothly moving stripes and blobs in RGB
	r = torch.sin(2.0 * math.pi * (x * 1.2 + 0.3 * phase_sin) + 0.5 * phase_sin)
	g = torch.cos(2.5 * math.pi * (y * 1.1 + 0.25 * math.cos(phase + 1.0)))
	b = torch.sin(1.5 * math.pi * (x + y + 0.2 * math.sin(phase + 0.7)))
	return torch.stack([r, g, b], dim=-1)


def build_grid(side: int, device: torch.device) -> torch.Tensor:
	lin = torch.linspace(-1.0, 1.0, side, device=device)
	x, y = torch.meshgrid(lin, lin, indexing="ij")
	return torch.stack([x.reshape(-1), y.reshape(-1)], dim=-1)


def to_rgb_image(pred: torch.Tensor, target: torch.Tensor, side: int) -> np.ndarray:
	p = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
	t = (target - target.min()) / (target.max() - target.min() + 1e-8)
	pimg = (p.reshape(side, side, 3).clamp(0, 1).detach().cpu().numpy() * 255).astype(np.uint8)
	timg = (t.reshape(side, side, 3).clamp(0, 1).detach().cpu().numpy() * 255).astype(np.uint8)
	sep = np.full((side, 16, 3), 64, dtype=np.uint8)
	return np.concatenate([timg, sep, pimg], axis=1)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--side", type=int, default=192)
	parser.add_argument("--num-frames", type=int, default=90)
	parser.add_argument("--fps", type=int, default=30)
	parser.add_argument("--epochs", type=int, default=1500)
	parser.add_argument("--batch-size", type=int, default=8192)
	parser.add_argument("--ff-freqs", type=int, default=8)
	parser.add_argument("--use-grid-encoder", action="store_true")
	parser.add_argument("--grid-levels", type=int, default=8)
	parser.add_argument("--grid-base-res", type=int, default=32)
	parser.add_argument("--grid-scale", type=float, default=1.5)
	parser.add_argument("--grid-feats", type=int, default=8)
	parser.add_argument("--num-levels", type=int, default=5)
	parser.add_argument("--hidden-dim", type=int, default=128)
	parser.add_argument("--layers-per-level", type=int, default=2)
	parser.add_argument("--lr", type=float, default=3e-4)
	parser.add_argument("--output", type=str, default="cascades_st_rgb.mp4")
	parser.add_argument("--early-exit-threshold", type=float, default=1e-4)
	parser.add_argument("--early-exit-mode", type=str, default="residual")
	parser.add_argument("--predict-uncertainty", action="store_true")
	parser.add_argument("--seed", type=int, default=0)
	args = parser.parse_args()

	use_cuda = torch.cuda.is_available()
	device = torch.device("cuda" if use_cuda else "cpu")
	print(f"Using device: {device}")
	set_seed(args.seed)

	xy = build_grid(args.side, device)
	n = xy.shape[0]
	all_t = torch.linspace(0.0, 1.0, args.num_frames, device=device)

	targets = []
	with torch.no_grad():
		for i, t in enumerate(all_t):
			rgb = synthetic_rgb(xy, float(t))
			targets.append(rgb)

	if args.use_grid_encoder:
		encoder = MultiResGridEncoder(
			input_dim=2,
			num_levels=args.grid_levels,
			base_resolution=args.grid_base_res,
			per_level_scale=args.grid_scale,
			features_per_level=args.grid_feats,
		).to(device)
		enc_dim = encoder.output_dim + args.ff_freqs * 2 * 1 + (1 if True else 0)  # add t-Fourier features
	else:
		enc_dim = (3 if True else 0) + 2 * args.ff_freqs * 3  # include_input for (x,y,t)

	model = CascadedField(
		input_dim=enc_dim,
		output_dim=3,
		num_levels=args.num_levels,
		hidden_dim=args.hidden_dim,
		layers_per_level=args.layers_per_level,
		early_exit_threshold=args.early_exit_threshold,
		early_exit_mode=args.early_exit_mode,
		predict_logvar_per_level=args.predict_uncertainty,
	).to(device)
	optimizer = Adam(model.parameters(), lr=args.lr)

	def encode_batch(xy_b: torch.Tensor, t_scalar: float) -> torch.Tensor:
		t_b = torch.full((xy_b.shape[0], 1), t_scalar, device=device)
		if args.use_grid_encoder:
			xy_feat = encoder(xy_b)
			t_feat = fourier_encode(t_b, args.ff_freqs, include_input=True)
			return torch.cat([xy_feat, t_feat], dim=-1)
		else:
			inp = torch.cat([xy_b, t_b], dim=-1)
			return fourier_encode(inp, args.ff_freqs, include_input=True)

	# Train
	for step in trange(args.epochs, desc="train-st", ncols=100):
		tidx = np.random.randint(0, args.num_frames)
		perm = torch.randperm(n, device=device)[: args.batch_size]
		xy_b = xy[perm]
		enc = encode_batch(xy_b, float(all_t[tidx].item()))
		y = targets[tidx][perm]

		out = model(enc, return_per_level=True)
		loss, _ = multi_scale_residual_loss(
			residuals=out["residuals"],
			cumulative=out["cumulative"],
			target=y,
			enabled_levels=args.num_levels,
			level_weights=None,
			consistency_weight=0.25,
			residual_logvars=out.get("logvars"),
		)
		optimizer.zero_grad(set_to_none=True)
		loss.backward()
		optimizer.step()

	# Render
	writer = imageio.get_writer(args.output, fps=args.fps)
	try:
		for i, t in enumerate(all_t):
			with torch.no_grad():
				enc = encode_batch(xy, float(t.item()))
				pred, levels_used = model.inference_with_early_exit(enc)
				frame = to_rgb_image(pred, targets[i], args.side)
				writer.append_data(frame)
				if (i + 1) % 10 == 0:
					print(f"render frame {i+1}/{args.num_frames} levels_used={levels_used}")
	finally:
		writer.close()
	print(f"Wrote {args.output}")


if __name__ == "__main__":
	main()
