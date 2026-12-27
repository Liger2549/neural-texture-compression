"""M3-M5: latent grid(s) + tiny MLP decoder, mip pyramid (see docs/milestones/M3-STEPS.md, M4-STEPS.md, M5-STEPS.md)."""
import torch
import torch.nn.functional as F
from torch import nn


class LatentGrid(nn.Module):
    """A learnable grid of codes, shape (1, channels, size, size). Each grid point holds `channels` numbers."""

    def __init__(self, channels: int = 8, size: int = 512):
        super().__init__()
        self.grid = nn.Parameter(torch.randn(1, channels, size, size) * 0.01)
        self.bits = 16      # target bit depth (16 = off, no quantization)
        self.mode = "off"   # "off", "noise" or "ste"
        self.range = None   # None = the grid's own min/max; r = fixed range [-r, r] (M4b C1)
        self.wrap = False   # False = clamp at the border; True = wrap around like a tiling GPU texture (M5 render)

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        """(N, 2) UVs in [0, 1] -> (N, channels) codes, bilinearly blended from the 4 nearest grid points."""

        g = self.grid
        if self.mode == "noise":
            g = quantize_noise(g, self.bits, self.range)
        elif self.mode == "ste":
            g = quantize_ste(g, self.bits, self.range)
        if self.wrap:
            # Copy the opposite edge around the grid (one point each side), then move the UVs onto the padded grid:
            # grid point j sits at (j + 0.5) / s before and at (j + 1.5) / (s + 2) after.
            s = g.shape[-1]
            g = F.pad(g, (1, 1, 1, 1), mode="circular")
            uv = (torch.remainder(uv, 1.0) * s + 1) / (s + 2)

        coords = (uv * 2 - 1).reshape(1, -1, 1, 2)
        out = F.grid_sample(g, coords, mode="bilinear", padding_mode="border", align_corners=False)
        return out.reshape(g.shape[1], -1).T
        
class TinyMLP(nn.Module):
    """(N, in_dim) codes -> (N, out_dim) values in [0, 1]."""
    
    def __init__(self, in_dim: int = 8, hidden: int = 64, out_dim: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
            nn.Sigmoid(),
        )
        
    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        return self.net(codes)
    
class NTCModel(nn.Module):
    """(N, 2) UVs -> (N, out_dim) values in [0, 1]: grid lookup, then the tiny MLP.

    mips=None: one grid pair, mip 0 only (M3-M4b).
    mips=n: a MipPyramid for an n-mip chain, and the MLP gets the normalized LOD mip / (n - 1) as one extra input (M5, D15).
    """

    def __init__(self, out_dim: int, channels: list[int] = [8], sizes: list[int] = [512], hidden: int = 64,
                 mips: int | None = None):
        super().__init__()
        self.mips = mips
        if mips is None:
            self.grid = MultiResGrid(channels, sizes)
            self.mlp = TinyMLP(sum(channels), hidden, out_dim)
        else:
            self.grid = MipPyramid(channels, sizes, mips)
            self.mlp = TinyMLP(sum(channels) + 1, hidden, out_dim)

    def forward(self, uv: torch.Tensor, mip: int | None = None) -> torch.Tensor:
        if self.mips is None:
            codes = self.grid(uv)
            return self.mlp(codes)
        codes = self.grid(uv, mip)
        lod = torch.full((uv.shape[0], 1), mip / (self.mips - 1), device=uv.device)
        codes = torch.cat([codes, lod], dim=1)
        return self.mlp(codes)
        
    
def weighted_l2(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """pred, target (N, C); weights (C,) -> one number: per-channel MSE, weighted average."""
        
    err = (pred - target) ** 2
    per_channel = err.mean(dim=0)                           # average down the columns
    loss = (per_channel * weights).sum() / weights.sum()
    return loss

def grid_bpt(size: int, channels: int, bits_per_value: int, tex_size: int) -> float:
    """Bits per texel of one (size × size × channels) grid, each value stored at `bits_per_value` bits,
    for a tex_size × tex_size texture."""

    # (size² · channels · bits_per_value) / tex_size²: size counts squared, channels and bits linearly
    return channels * bits_per_value * pow(size / tex_size, 2)

class MultiResGrid(nn.Module):
    """Several latent grids at different sizes. (N, 2) UVs -> (N, sum of channels) codes."""
    
    def __init__(self, channels: list[int], sizes: list[int]):
        super().__init__()
        self.grids = nn.ModuleList([LatentGrid(c, s) for c, s in zip(channels, sizes)]) # one LatentGrid per (channels, size) pair, in an nn.ModuleList
        self.out_dim = sum(channels)

    @property
    def all_grids(self) -> list[LatentGrid]:
        """Every LatentGrid (same name as MipPyramid.all_grids, so scripts can treat both alike)."""
        return list(self.grids)

    def forward(self, uv: torch.Tensor) -> torch.Tensor:
        codes = []
        for g in self.grids:
            codes.append(g(uv))
        return torch.cat(codes, dim=1)

def latent_mip(grid: torch.Tensor, n: int) -> torch.Tensor:
    """(1, C, S, S) latent grid -> the grid averaged 2×2 at a time until S <= n.

    This is what a GPU mip chain of the latent texture gives when the texture is drawn at mip size n × n:
    a grid never has more points per side than the mip has texels. S <= n already -> returned unchanged.
    """
    
    while grid.shape[-1] > n:
        grid = F.avg_pool2d(grid, 2)
    return grid


def level_of(mip: int, num_mips: int) -> int:
    """Which feature level serves mip `mip` (D15): F0 serves mips 0-2, every next level serves 2 mips,
    and the last level also takes whatever is left at the bottom of the chain.
    12 mips (2048²): mips 0..11 -> levels 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4."""
    
    return max(0, min((num_mips - 3) // 2, (mip - 1) // 2))


def level_sizes(sizes: list[int], level: int) -> list[int]:
    """Grid sizes of feature level `level`: F0's sizes shrunk 4× per side for every level, never below 1.
    [256, 1024] -> level 1: [64, 256], level 4: [1, 4]."""
    
    return [max(1, s // (4 ** level)) for s in sizes]
    

class MipPyramid(nn.Module):
    """Feature levels F0, F1, ...: one MultiResGrid per level (D15). (N, 2) UVs + a mip -> (N, sum of channels) codes."""

    def __init__(self, channels: list[int], sizes: list[int], num_mips: int):
        super().__init__()
        self.num_mips = num_mips
        num_levels = level_of(num_mips - 1, num_mips) + 1
        self.levels = nn.ModuleList([MultiResGrid(channels, level_sizes(sizes, j)) for j in range(num_levels)])
        self.out_dim = sum(channels)

    @property
    def all_grids(self) -> list[LatentGrid]:
        """Every LatentGrid of every level (to set bits / mode / range, clamp, or count values)."""
        return [g for level in self.levels for g in level.grids]

    def forward(self, uv: torch.Tensor, mip: int) -> torch.Tensor:
        j = level_of(mip, self.num_mips)
        level = self.levels[j]
        return level(uv)


def pyramid_bpt(pyramid: MipPyramid, bits_per_value: int, tex_size: int) -> float:
    """Bits per texel of all latent grids of all levels, for a tex_size × tex_size texture (mip 0)."""
    return sum(grid_bpt(g.grid.shape[-1], g.grid.shape[1], bits_per_value, tex_size) for g in pyramid.all_grids)


def quant_range(x: torch.Tensor, fixed: float | None):
    """The range the 2**bits levels are spread over: (lo, hi).

    fixed=None -> the grid's own min and max (M4, D10); fixed=r -> the fixed range [-r, r] (M4b C1).
    """
    
    if fixed is None:
        return x.min().detach(), x.max().detach()
    return -fixed, fixed

def quantize(x: torch.Tensor, bits: int, fixed: float | None = None) -> torch.Tensor:
    """Snap x onto 2**bits evenly spaced levels between lo and hi (see quant_range), returned as floats."""

    lo, hi = quant_range(x, fixed)
    levels = 2 ** bits - 1
    step = (hi - lo) / levels
    q = torch.clamp(torch.round((x - lo) / step), 0, levels)
    return q * step + lo
     
def quantize_noise(x: torch.Tensor, bits: int, fixed: float | None = None) -> torch.Tensor:
    """Training stand-in for quantize: add up to ±½ step of uniform noise instead of rounding."""

    lo, hi = quant_range(x, fixed)
    levels = 2 ** bits - 1
    step = (hi - lo) / levels
    q = torch.clamp((x - lo) / step + torch.rand_like(x) - 0.5, 0, levels)
    return q * step + lo
    
def quantize_ste(x: torch.Tensor, bits: int, fixed: float | None = None) -> torch.Tensor:
    """Training version of quantize: forward rounds onto the levels, backward passes the gradient straight through."""

    lo, hi = quant_range(x, fixed)
    levels = 2 ** bits - 1
    step = (hi - lo) / levels
    q = (x - lo) / step  
    
    q = q + (torch.round(q) - q).detach()
    
    # Clamp doesn't need, since its value is between min and max.    
    return  q * step + lo

    