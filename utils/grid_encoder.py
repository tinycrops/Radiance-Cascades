from typing import List

import torch
from torch import nn, Tensor


class MultiResGridEncoder(nn.Module):
	"""Simple multi-resolution grid encoder for 2D/3D inputs.

	Each level has a learnable feature grid sampled with bilinear/trilinear interpolation.
	Outputs concatenated features across levels.
	"""

	def __init__(
		self,
		input_dim: int,
		num_levels: int = 8,
		base_resolution: int = 16,
		per_level_scale: float = 1.5,
		features_per_level: int = 8,
	) -> None:
		super().__init__()
		assert input_dim in (2, 3)
		self.input_dim = input_dim
		self.num_levels = num_levels
		self.base_resolution = base_resolution
		self.per_level_scale = per_level_scale
		self.features_per_level = features_per_level

		grids: List[nn.Parameter] = []
		for l in range(num_levels):
			res = int(round(base_resolution * (per_level_scale ** l)))
			shape = (features_per_level, res, res) if input_dim == 2 else (features_per_level, res, res, res)
			param = nn.Parameter(torch.randn(*shape) * 0.01)
			grids.append(param)
		self.grids = nn.ParameterList(grids)

	def forward(self, x: Tensor) -> Tensor:
		# x in [-1, 1]^D → map to [0, 1]
		x01 = (x + 1.0) * 0.5
		features: List[Tensor] = []
		for grid in self.grids:
			if self.input_dim == 2:
				C, H, W = grid.shape
				# grid_sample expects N,C,H,W and normalized coords [-1,1]
				grid_nchw = grid.unsqueeze(0)
				coords = x01.view(1, -1, 1, 2) * 2.0 - 1.0
				feat = torch.nn.functional.grid_sample(
					grid_nchw,
					coords,
					mode="bilinear",
					padding_mode="border",
					align_corners=True,
				)
				feat = feat.view(C, -1).transpose(0, 1)
				features.append(feat)
			else:
				C, D, H, W = grid.shape
				grid_ndhw = grid.unsqueeze(0)
				coords = x01.view(1, -1, 1, 1, 3) * 2.0 - 1.0
				feat = torch.nn.functional.grid_sample(
					grid_ndhw,
					coords,
					mode="bilinear",
					padding_mode="border",
					align_corners=True,
				)
				feat = feat.view(C, -1).transpose(0, 1)
				features.append(feat)
		return torch.cat(features, dim=-1)

	@property
	def output_dim(self) -> int:
		return self.num_levels * self.features_per_level
