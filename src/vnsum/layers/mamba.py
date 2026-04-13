"""Mamba (selective state space model) in plain PyTorch, plus a two-way version.

The scan below is a readable loop over time steps. When the ``mamba-ssm`` package is
installed and the input is on a GPU, its compiled kernel does the same computation much
faster. Parameter names match ``mamba_ssm.Mamba``, so weights move freely between the two.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _cuda_scan
except ImportError:
    _cuda_scan = None


def selective_scan(u: Tensor, delta: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Tensor) -> Tensor:
    """Run the state space model over a sequence.

        x_t = exp(delta_t A) x_{t-1} + delta_t B_t u_t
        y_t = C_t x_t + D u_t

    Shapes: u and delta (batch, length, d_inner), A (d_inner, d_state),
    B and C (batch, length, d_state), D (d_inner,).
    """
    if _cuda_scan is not None and u.is_cuda:
        # The kernel wants (batch, channels, length).
        u, delta, B, C = (t.transpose(1, 2).contiguous() for t in (u, delta, B, C))
        return _cuda_scan(u, delta, A, B, C, D).transpose(1, 2)

    state = u.new_zeros(u.size(0), *A.shape)
    outputs = []
    for t in range(u.size(1)):
        step = delta[:, t, :, None]
        state = torch.exp(step * A) * state + step * u[:, t, :, None] * B[:, t, None, :]
        outputs.append((state * C[:, t, None, :]).sum(dim=-1))
    return torch.stack(outputs, dim=1) + D * u


class Mamba(nn.Module):
    """One-way Mamba mixer: (batch, length, d_model) -> same shape."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 1) -> None:
        super().__init__()
        self.d_state = d_state
        self.d_inner = expand * d_model
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        self.A_log = nn.Parameter(torch.arange(1, d_state + 1.0).log().repeat(self.d_inner, 1))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self._init_step_size()

    def _init_step_size(self, low: float = 1e-3, high: float = 0.1) -> None:
        """Start with softplus(dt_proj.bias) spread log-uniformly over [low, high]."""
        std = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -std, std)
        log_low, log_high = math.log(low), math.log(high)
        dt = torch.exp(torch.rand(self.d_inner) * (log_high - log_low) + log_low)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))  # inverse of softplus

    def forward(self, x: Tensor) -> Tensor:
        length = x.size(1)
        signal, gate = self.in_proj(x).chunk(2, dim=-1)
        # The convolution pads both sides; dropping the tail makes it causal.
        signal = self.conv1d(signal.transpose(1, 2))[..., :length].transpose(1, 2)
        signal = F.silu(signal)

        # The scan multiplies many small factors, so it always runs in float32.
        with torch.autocast(x.device.type, enabled=False):
            signal = signal.float()
            delta, B, C = self.x_proj(signal).split(
                [self.dt_rank, self.d_state, self.d_state], dim=-1
            )
            delta = F.softplus(self.dt_proj(delta))
            y = selective_scan(signal, delta, -self.A_log.exp(), B, C, self.D)
        return self.out_proj(y.to(gate.dtype) * F.silu(gate))


class BiMamba(nn.Module):
    """Two independent Mamba scans, one from each end of the sequence."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.forward_scan = Mamba(d_model)
        self.backward_scan = Mamba(d_model)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self.forward_scan(x), self.backward_scan(x.flip(1)).flip(1)
