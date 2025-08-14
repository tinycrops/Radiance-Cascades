from typing import List, Optional, Tuple, Dict

import torch
from torch import nn, Tensor


class MLP(nn.Module):
    """Simple MLP used per level to predict residuals (and optional uncertainty).

    The design intentionally favors clarity over micro-optimizations.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
        activation: Optional[nn.Module] = None,
        predict_logvar: bool = False,
    ) -> None:
        super().__init__()
        if activation is None:
            activation = nn.SiLU()

        head_dim = output_dim * (2 if predict_logvar else 1)

        layers: List[nn.Module] = []
        last_dim = input_dim
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(last_dim, hidden_dim))
            layers.append(activation)
            last_dim = hidden_dim
        layers.append(nn.Linear(last_dim, head_dim))
        self.net = nn.Sequential(*layers)
        self.output_dim = output_dim
        self.predict_logvar = predict_logvar

    def forward(self, x: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        y = self.net(x)
        if self.predict_logvar:
            mean = y[..., : self.output_dim]
            logvar = y[..., self.output_dim :]
            return mean, logvar
        return y, None


class CascadedField(nn.Module):
    """Coarse-to-fine cascaded field predictor with residual refinement.

    - Each level k predicts a residual r_k(x) and optionally log-variance s_k(x) = log sigma^2.
    - The cumulative prediction after level k is: y_k(x) = sum_{i=0..k} r_i(x).
    - Training can use multi-scale residual losses or Gaussian NLL with per-level uncertainties.
    - Inference supports optional early exit based on residual magnitude or uncertainty.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_levels: int,
        hidden_dim: int = 64,
        layers_per_level: int = 2,
        early_exit_threshold: Optional[float] = None,
        early_exit_mode: str = "residual",  # "residual" | "uncertainty" | "both"
        predict_logvar_per_level: bool = False,
    ) -> None:
        super().__init__()
        assert num_levels >= 1, "num_levels must be >= 1"
        assert early_exit_mode in {"residual", "uncertainty", "both"}

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_levels = num_levels
        self.early_exit_threshold = early_exit_threshold
        self.early_exit_mode = early_exit_mode
        self.predict_logvar_per_level = predict_logvar_per_level

        self.level_mlps = nn.ModuleList(
            [
                MLP(
                    input_dim=input_dim,
                    output_dim=output_dim,
                    hidden_dim=hidden_dim,
                    num_hidden_layers=layers_per_level,
                    predict_logvar=predict_logvar_per_level,
                )
                for _ in range(num_levels)
            ]
        )

    @torch.no_grad()
    def inference_with_early_exit(self, x: Tensor, max_levels: Optional[int] = None) -> Tuple[Tensor, int]:
        """Returns (prediction, levels_used).

        Early exit decisions:
          - residual: stop when average residual energy < threshold
          - uncertainty: stop when average predicted variance < threshold
          - both: stop when both are below threshold
        max_levels: if provided, cap the number of refinement levels (budgeted inference).
        """
        device = next(self.parameters()).device
        x = x.to(device)

        cumulative = torch.zeros(x.shape[0], self.output_dim, device=device)
        levels_used = 0
        limit = self.num_levels if max_levels is None else min(max_levels, self.num_levels)
        for level_idx, mlp in enumerate(self.level_mlps[:limit]):
            residual, logvar = mlp(x)
            cumulative = cumulative + residual
            levels_used = level_idx + 1

            if self.early_exit_threshold is not None:
                crits: List[bool] = []
                if self.early_exit_mode in ("residual", "both"):
                    residual_energy = residual.pow(2).mean()
                    crits.append(residual_energy.item() < self.early_exit_threshold)
                if self.early_exit_mode in ("uncertainty", "both") and logvar is not None:
                    var_mean = logvar.exp().mean()
                    crits.append(var_mean.item() < self.early_exit_threshold)

                if self.early_exit_mode == "both":
                    if len(crits) == 2 and all(crits):
                        break
                else:
                    if any(crits):
                        break

        return cumulative, levels_used

    def forward(
        self,
        x: Tensor,
        return_per_level: bool = False,
    ) -> Dict[str, Tensor]:
        """Compute per-level residuals and cumulative predictions.

        Returns a dict with:
          - 'residuals': Tensor [B, L, output_dim]
          - 'logvars': Optional Tensor [B, L, output_dim]
          - 'cumulative': Tensor [B, L, output_dim]
          - 'final': Tensor [B, output_dim]
        """
        device = next(self.parameters()).device
        x = x.to(device)

        batch_size = x.shape[0]
        residuals = torch.zeros(batch_size, self.num_levels, self.output_dim, device=device)
        logvars = (
            torch.zeros(batch_size, self.num_levels, self.output_dim, device=device)
            if self.predict_logvar_per_level
            else None
        )
        cumulative = torch.zeros(batch_size, self.num_levels, self.output_dim, device=device)

        running = torch.zeros(batch_size, self.output_dim, device=device)
        for level_idx, mlp in enumerate(self.level_mlps):
            residual, logvar = mlp(x)
            running = running + residual
            residuals[:, level_idx, :] = residual
            if logvars is not None and logvar is not None:
                logvars[:, level_idx, :] = logvar
            cumulative[:, level_idx, :] = running

        final = running
        return {
            "residuals": residuals if return_per_level else None,
            "logvars": logvars if return_per_level else None,
            "cumulative": cumulative if return_per_level else None,
            "final": final,
        }


def multi_scale_residual_loss(
    residuals: Tensor,
    cumulative: Tensor,
    target: Tensor,
    enabled_levels: int,
    level_weights: Optional[Tensor] = None,
    consistency_weight: float = 0.0,
    residual_logvars: Optional[Tensor] = None,
) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Compute multi-scale residual loss.

    If residual_logvars is provided, uses Gaussian NLL per level:
      0.5 * [ logvar + (error^2) / exp(logvar) ]
    Otherwise uses MSE on residuals.

    - residual target for level k matches target - cumulative_{k-1}
    - optional consistency loss aligns cumulative_k to target
    """
    assert residuals.dim() == 3 and cumulative.dim() == 3
    batch_size, num_levels, out_dim = residuals.shape
    assert enabled_levels >= 1 and enabled_levels <= num_levels

    device = residuals.device

    if level_weights is None:
        level_weights = torch.ones(enabled_levels, device=device)
        for i in range(enabled_levels):
            level_weights[i] = 1.0 / (1.0 + i * 0.25)

    total_residual_loss = torch.tensor(0.0, device=device)
    total_consistency_loss = torch.tensor(0.0, device=device)

    prev_cumulative = torch.zeros(batch_size, out_dim, device=device)
    for k in range(enabled_levels):
        residual_k = residuals[:, k, :]
        cumulative_k = cumulative[:, k, :]
        residual_target_k = target - prev_cumulative
        error_k = residual_k - residual_target_k

        if residual_logvars is not None:
            logvar_k = residual_logvars[:, k, :]
            nll = 0.5 * (logvar_k + error_k.pow(2) / (logvar_k.exp() + 1e-8))
            residual_term = nll.mean()
        else:
            residual_term = error_k.pow(2).mean()

        total_residual_loss = total_residual_loss + level_weights[k] * residual_term

        if consistency_weight > 0.0:
            consistency_mse = (cumulative_k - target).pow(2).mean()
            total_consistency_loss = total_consistency_loss + level_weights[k] * consistency_mse

        prev_cumulative = cumulative_k.detach()

    total_loss = total_residual_loss + consistency_weight * total_consistency_loss
    logs = {
        "residual_loss": total_residual_loss.detach(),
        "consistency_loss": total_consistency_loss.detach(),
        "total_loss": total_loss.detach(),
    }
    return total_loss, logs
