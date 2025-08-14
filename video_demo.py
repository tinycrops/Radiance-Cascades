import argparse
import math
from typing import List

import imageio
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


def make_synthetic_video(num_frames: int, num_points: int, input_dim: int, device: torch.device):
	# Sample a fixed grid of points for visualization
	grid_lin = torch.linspace(-1.0, 1.0, int(num_points ** (1.0 / input_dim)), device=device)
	coords: List[torch.Tensor] = []
	if input_dim == 2:
		x1, x2 = torch.meshgrid(grid_lin, grid_lin, indexing="ij")
		coords = [x1.reshape(-1), x2.reshape(-1)]
	elif input_dim == 3:
		x1, x2 = torch.meshgrid(grid_lin, grid_lin, indexing="ij")
		x3 = torch.zeros_like(x1)  # visualize a slice at z=0
		coords = [x1.reshape(-1), x2.reshape(-1), x3.reshape(-1)]
	else:
		raise ValueError("Only 2D or 3D inputs supported for synthetic video visualization")
	x_vis = torch.stack(coords, dim=-1)

	# Time-varying synthetic target function y_t(x)
	def f(x: torch.Tensor, t: float) -> torch.Tensor:
		low = (
			torch.sin(1.25 * math.pi * (x[..., 0] + 0.15 * math.sin(2 * math.pi * t)))
			+ (torch.cos(1.0 * math.pi * (x[..., 1] + 0.1 * math.cos(2 * math.pi * t))) if x.shape[-1] > 1 else 0.0)
		)
		hi = torch.sin(8.0 * math.pi * (x[..., 0] + 0.5 * (x[..., 1] if x.shape[-1] > 1 else 0.0)) + 4 * math.pi * t)
		return (low + 0.33 * hi).unsqueeze(-1)

	frames = []
	for i in range(num_frames):
		t = i / max(1, num_frames - 1)
		y = f(x_vis, t)
		frames.append((t, x_vis.clone(), y.clone()))
	return frames


def to_image(pred: torch.Tensor, target: torch.Tensor, side: int) -> np.ndarray:
	# pred/target: [N, 1] in arbitrary range; normalize per-frame
	p = pred.squeeze(-1)
	t = target.squeeze(-1)
	pm = (p - p.min()) / (p.max() - p.min() + 1e-8)
	tm = (t - t.min()) / (t.max() - t.min() + 1e-8)
	pimg = (pm.reshape(side, side).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
	timg = (tm.reshape(side, side).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
	# stack side-by-side with a separator
	sep = np.full((side, 16), 64, dtype=np.uint8)
	return np.concatenate([timg, sep, pimg], axis=1)


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--num-frames", type=int, default=60)
	parser.add_argument("--grid-side", type=int, default=128, help="visualization resolution per side")
	parser.add_argument("--input-dim", type=int, default=2)
	parser.add_argument("--output", type=str, default="cascades_demo.mp4")
	parser.add_argument("--num-levels", type=int, default=4)
	parser.add_argument("--hidden-dim", type=int, default=64)
	parser.add_argument("--layers-per-level", type=int, default=2)
	parser.add_argument("--epochs-per-frame", type=int, default=30)
	parser.add_argument("--lr", type=float, default=3e-4)
	parser.add_argument("--early-exit-threshold", type=float, default=1e-4)
	parser.add_argument("--seed", type=int, default=0)
	args = parser.parse_args()

	use_cuda = torch.cuda.is_available()
	device = torch.device("cuda" if use_cuda else "cpu")
	print(f"Using device: {device}")

	set_seed(args.seed)

	side = args.grid_side
	num_points = side * side
	frames = make_synthetic_video(args.num_frames, num_points, args.input_dim, device)

	model = CascadedField(
		input_dim=args.input_dim,
		output_dim=1,
		num_levels=args.num_levels,
		hidden_dim=args.hidden_dim,
		layers_per_level=args.layers_per_level,
		early_exit_threshold=args.early_exit_threshold,
	).to(device)
	optimizer = Adam(model.parameters(), lr=args.lr)

	writer = imageio.get_writer(args.output, fps=30)
	try:
		for idx, (t, x_vis, y) in enumerate(frames):
			# brief per-frame finetune on current target
			model.train()
			for _ in range(args.epochs_per_frame):
				out = model(x_vis, return_per_level=True)
				loss, _ = multi_scale_residual_loss(
					residuals=out["residuals"],
					cumulative=out["cumulative"],
					target=y,
					enabled_levels=args.num_levels,
					level_weights=None,
					consistency_weight=0.25,
				)
				optimizer.zero_grad(set_to_none=True)
				loss.backward()
				optimizer.step()

			# render visualization frame
			model.eval()
			with torch.no_grad():
				pred, levels_used = model.inference_with_early_exit(x_vis)
				frame_img = to_image(pred, y, side)
				writer.append_data(frame_img)
				if (idx + 1) % 10 == 0:
					print(f"frame {idx+1}/{len(frames)} levels_used={levels_used}")
	finally:
		writer.close()
	print(f"Wrote {args.output}")


if __name__ == "__main__":
	main()
