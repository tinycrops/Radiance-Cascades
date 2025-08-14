import argparse
import math

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from tqdm import trange

from cascades import CascadedField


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


class StudentMLP(nn.Module):
	def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128, depth: int = 3) -> None:
		super().__init__()
		layers = []
		last = input_dim
		for _ in range(depth):
			layers.append(nn.Linear(last, hidden_dim))
			layers.append(nn.SiLU())
			last = hidden_dim
		layers.append(nn.Linear(last, output_dim))
		self.net = nn.Sequential(*layers)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.net(x)


def train_teacher(input_dim: int, output_dim: int, device: torch.device) -> CascadedField:
	teacher = CascadedField(
		input_dim=input_dim,
		output_dim=output_dim,
		num_levels=6,
		hidden_dim=128,
		layers_per_level=2,
	)
	teacher.to(device)
	opt = Adam(teacher.parameters(), lr=3e-4)
	for _ in trange(1200, desc="train-teacher", ncols=100):
		x = sample_batch(65536, input_dim, device)
		y = synthetic_function(x)
		out = teacher(x, return_per_level=True)
		loss = ((out["final"] - y) ** 2).mean()
		opt.zero_grad(set_to_none=True)
		loss.backward()
		opt.step()
	return teacher


def distill(teacher: CascadedField, input_dim: int, output_dim: int, device: torch.device) -> StudentMLP:
	student = StudentMLP(input_dim, output_dim, hidden_dim=192, depth=4).to(device)
	opt = Adam(student.parameters(), lr=3e-4)
	teacher.eval()
	for _ in trange(2000, desc="distill", ncols=100):
		x = sample_batch(65536, input_dim, device)
		with torch.no_grad():
			max_levels = np.random.randint(1, teacher.num_levels + 1)
			teacher_pred, _ = teacher.inference_with_early_exit(x, max_levels=max_levels)
		pred = student(x)
		loss = ((pred - teacher_pred) ** 2).mean()
		opt.zero_grad(set_to_none=True)
		loss.backward()
		opt.step()
	return student


def benchmark(model: nn.Module, input_dim: int, device: torch.device) -> None:
	model.eval()
	x = sample_batch(131072, input_dim, device)
	use_cuda = device.type == "cuda"
	def sync():
		if use_cuda:
			torch.cuda.synchronize()
	with torch.no_grad():
		sync()
		t = torch.cuda.Event(enable_timing=True) if use_cuda else None
		if use_cuda:
			start = torch.cuda.Event(enable_timing=True)
			end = torch.cuda.Event(enable_timing=True)
			start.record()
			_ = model(x)
			end.record()
			torch.cuda.synchronize()
			print(f"ms per batch: {start.elapsed_time(end):.2f}")
		else:
			import time
			t0 = time.time()
			_ = model(x)
			print(f"ms per batch: {(time.time()-t0)*1000.0:.2f}")


def main():
	p = argparse.ArgumentParser()
	p.add_argument("--input-dim", type=int, default=2)
	p.add_argument("--output-dim", type=int, default=1)
	p.add_argument("--seed", type=int, default=0)
	args = p.parse_args()

	use_cuda = torch.cuda.is_available()
	device = torch.device("cuda" if use_cuda else "cpu")
	print(f"Using device: {device}")
	set_seed(args.seed)

	teacher = train_teacher(args.input_dim, args.output_dim, device)
	print("Teacher anytime curve (levels, mse, ms):")
	x = sample_batch(65536, args.input_dim, device)
	y = synthetic_function(x)
	for L in range(1, teacher.num_levels + 1):
		with torch.no_grad():
			pred, _ = teacher.inference_with_early_exit(x, max_levels=L)
			mse = (pred - y).pow(2).mean().item()
		print(f"{L}, {mse:.6f}, (timing see anytime_eval.py)")

	student = distill(teacher, args.input_dim, args.output_dim, device)
	print("Student throughput:")
	benchmark(student, args.input_dim, device)


if __name__ == "__main__":
	main()
