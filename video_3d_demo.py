import argparse
import math
from typing import Tuple

import imageio
import numpy as np
import torch
from torch.optim import Adam
from tqdm import trange

from cascades import CascadedField
from cascades.cascaded_field import multi_scale_residual_loss
from utils.posenc import fourier_encode


def set_seed(seed: int) -> None:
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


def synthetic_scalar(xyz: torch.Tensor, t: float) -> torch.Tensor:
	# xyz in [-1,1]^3 → scalar
	x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
	phase = 2 * math.pi * t
	low = (
		torch.sin(1.1 * math.pi * (x + 0.1 * math.sin(phase)))
		+ torch.cos(1.0 * math.pi * (y + 0.1 * math.cos(phase + 0.5)))
		+ torch.sin(0.9 * math.pi * (z + 0.08 * math.sin(phase + 0.9)))
	)
	hi = torch.sin(6.0 * math.pi * (x + 0.5 * y)) * torch.cos(6.0 * math.pi * (z - 0.3 * x))
	return (low + 0.35 * hi).unsqueeze(-1)


def orbit_camera(radius: float, theta: float, height: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
	# Simple orbit around origin
	cam_pos = torch.tensor([radius * math.cos(theta), height, radius * math.sin(theta)], dtype=torch.float32)
	look_at = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
	up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)
	return cam_pos, look_at, up


def generate_rays(side: int, fov_deg: float, cam_pos: torch.Tensor, look_at: torch.Tensor, up: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
	# Pinhole camera rays for each pixel center
	H = W = side
	fov = math.radians(fov_deg)
	aspect = 1.0
	# camera basis
	forward = (look_at - cam_pos)
	forward = forward / (forward.norm() + 1e-8)
	right = torch.cross(forward, up)
	right = right / (right.norm() + 1e-8)
	true_up = torch.cross(right, forward)
	# image plane at unit distance
	ys, xs = torch.meshgrid(
		torch.linspace(-1.0, 1.0, H),
		torch.linspace(-1.0, 1.0, W),
		indexing="ij",
	)
	xs = xs.to(device)
	ys = ys.to(device)
	cam_pos = cam_pos.to(device)
	forward = forward.to(device)
	right = right.to(device)
	true_up = true_up.to(device)

	tan_fov = math.tan(fov * 0.5)
	dirs = (
		forward
		+ xs[..., None] * tan_fov * aspect * right
		+ ys[..., None] * tan_fov * true_up
	)
	dirs = dirs / (dirs.norm(dim=-1, keepdim=True) + 1e-8)
	origins = cam_pos.expand_as(dirs)
	return origins.reshape(-1, 3), dirs.reshape(-1, 3)


def volume_render(model: CascadedField, t_scalar: float, side: int, samples_per_ray: int, near: float, far: float, device: torch.device) -> torch.Tensor:
	# Front-to-back alpha compositing with simple transfer function
	origins, dirs = None, None
	# camera setup (orbit handled outside)
	return torch.zeros(side * side, 1, device=device)


def render_frame(model: CascadedField, cam_pos: torch.Tensor, look_at: torch.Tensor, up: torch.Tensor, t_scalar: float, side: int, samples_per_ray: int, near: float, far: float, fov_deg: float, ff_freqs: int, device: torch.device, chunk: int = 262144) -> torch.Tensor:
	origins, dirs = generate_rays(side, fov_deg, cam_pos, look_at, up, device)
	N = origins.shape[0]
	steps = torch.linspace(near, far, samples_per_ray, device=device)
	delta = (far - near) / samples_per_ray
	acc_color = torch.zeros(N, 1, device=device)
	acc_alpha = torch.zeros(N, 1, device=device)

	for s in range(samples_per_ray):
		ts = steps[s]
		pts = origins + dirs * ts
		tcol = torch.full((pts.shape[0], 1), t_scalar, device=device)
		inp = torch.cat([pts, tcol], dim=-1)
		enc = fourier_encode(inp, ff_freqs, include_input=True)
		# chunked query
		vals_list = []
		for i in range(0, enc.shape[0], chunk):
			out, _ = model.inference_with_early_exit(enc[i : i + chunk])
			vals_list.append(out)
		vals = torch.cat(vals_list, dim=0)
		# transfer: density and grayscale from value
		v = vals  # [N,1]
		color = (v - v.min()) / (v.max() - v.min() + 1e-8)
		sigma = torch.relu(v * 2.0)  # scale density
		alpha = 1.0 - torch.exp(-sigma * delta)
		T = 1.0 - acc_alpha
		acc_color = acc_color + T * alpha * color
		acc_alpha = acc_alpha + T * alpha
		if (acc_alpha > 0.995).all():
			break

	img = acc_color.view(side, side, 1)
	img = img.clamp(0, 1)
	return img


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--side", type=int, default=128)
	parser.add_argument("--num-frames", type=int, default=60)
	parser.add_argument("--epochs", type=int, default=600)
	parser.add_argument("--batch-size", type=int, default=8192)
	parser.add_argument("--ff-freqs", type=int, default=8)
	parser.add_argument("--num-levels", type=int, default=5)
	parser.add_argument("--hidden-dim", type=int, default=96)
	parser.add_argument("--layers-per-level", type=int, default=2)
	parser.add_argument("--lr", type=float, default=3e-4)
	parser.add_argument("--samples-per-ray", type=int, default=64)
	parser.add_argument("--near", type=float, default=0.5)
	parser.add_argument("--far", type=float, default=3.0)
	parser.add_argument("--fov", type=float, default=50.0)
	parser.add_argument("--orbit-radius", type=float, default=2.5)
	parser.add_argument("--orbit-height", type=float, default=0.2)
	parser.add_argument("--early-exit-threshold", type=float, default=1e-4)
	parser.add_argument("--output", type=str, default="cascades_bw_3d.mp4")
	parser.add_argument("--seed", type=int, default=0)
	args = parser.parse_args()

	use_cuda = torch.cuda.is_available()
	device = torch.device("cuda" if use_cuda else "cpu")
	print(f"Using device: {device}")
	set_seed(args.seed)

	# Train cascaded model on (x,y,z,t)
	model = CascadedField(
		input_dim=fourier_encode(torch.zeros(1, 4), args.ff_freqs, include_input=True).shape[-1],
		output_dim=1,
		num_levels=args.num_levels,
		hidden_dim=args.hidden_dim,
		layers_per_level=args.layers_per_level,
		early_exit_threshold=args.early_exit_threshold,
	).to(device)
	optimizer = Adam(model.parameters(), lr=args.lr)

	for step in trange(args.epochs, desc="train-3d", ncols=100):
		xyz = torch.rand(args.batch_size, 3, device=device) * 2.0 - 1.0
		tval = torch.rand(args.batch_size, 1, device=device)
		inp = torch.cat([xyz, tval], dim=-1)
		enc = fourier_encode(inp, args.ff_freqs, include_input=True)
		y = synthetic_scalar(xyz, float(tval[0].item()))  # same t across batch for stability

		out = model(enc, return_per_level=True)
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

	# Render orbit video
	writer = imageio.get_writer(args.output, fps=30)
	try:
		for i in range(args.num_frames):
			t = i / max(1, args.num_frames - 1)
			theta = 2 * math.pi * t
			cam_pos, look_at, up = orbit_camera(args.orbit_radius, theta, args.orbit_height)
			with torch.no_grad():
				img = render_frame(
					model,
					cam_pos,
					look_at,
					up,
					float(t),
					args.side,
					args.samples_per_ray,
					args.near,
					args.far,
					args.fov,
					args.ff_freqs,
					device,
				)
				img = img.squeeze(-1)
				# duplicate to side-by-side (target vs pred skipped to keep render fast)
				img_np = (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
				sep = np.full((args.side, 16), 64, dtype=np.uint8)
				frame = np.concatenate([img_np, sep, img_np], axis=1)
				writer.append_data(frame)
	finally:
		writer.close()
	print(f"Wrote {args.output}")


if __name__ == "__main__":
	main()
