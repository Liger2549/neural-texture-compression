"""M5: target mip chain for a material (see docs/milestones/M5-STEPS.md, D15).

Averaging is only correct in a "working" layout:
  - sRGB channels (albedo) are converted to linear light first, so mips don't come out too dark;
  - normal XY is rebuilt into a unit XYZ vector in [-1, 1], averaged, then renormalized to length 1;
  - linear channels (roughness, metalness) are averaged as they are.
"""
import numpy as np

from ntc.material import MaterialConfig, rebuild_normal_z

def downsample_2x(img: np.ndarray) -> np.ndarray:
    """(H, W, C) -> (H/2, W/2, C): each output texel is the average of a 2×2 block of input texels."""

    h, w, c = img.shape
    m = img.reshape(h // 2, 2, w // 2, 2, c)
    return m.mean(axis=(1, 3))


def normalize(v: np.ndarray) -> np.ndarray:
    """(..., 3) vectors -> same vectors scaled to length 1 (guard against length 0)."""
    
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(length, 1e-8)

def mip_probs(num_mips: int, uniform: float) -> np.ndarray:
    """Chance that a training step picks each mip (D15): (num_mips,) probabilities that sum to 1.

    A share (1 - uniform) is spread in proportion to each mip's area (mip m has 4**-m of mip 0's texels),
    the share `uniform` evenly over all mips, so the small mips still get trained.
    """
    
    areas = 4.0 ** -np.arange(num_mips)
    by_area = areas / areas.sum()
    return (1 - uniform) * by_area + uniform / num_mips


def lod_from_uv(uv: np.ndarray, tex_size: int) -> np.ndarray:
    """(H, W, 2) UV of every screen pixel -> (H, W) level of detail, the way a GPU picks the mip:
    log2 of how many texels one pixel step covers, taking the longer of the step to the right and the step down.
    Not clamped: below 0 means one texel covers several pixels (magnified)."""
    
    step_right = np.gradient(uv, axis=1)
    step_down = np.gradient(uv, axis=0)
    len_right = np.linalg.norm(step_right, axis=-1)
    len_down = np.linalg.norm(step_down, axis=-1)
    texels = np.maximum(len_right, len_down) * tex_size
    return np.log2(texels)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """sRGB-encoded values in [0, 1] -> linear light in [0, 1] (exact piecewise sRGB curve)."""
    
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """Linear light in [0, 1] -> sRGB-encoded values in [0, 1]."""
    
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def working_slices(cfg: MaterialConfig) -> list[tuple]:
    """(channel, slice) for each channel in the working layout (normals take 3 slots there, not 2)."""
    
    out, i = [], 0
    for c in cfg.channels:
        n = 3 if c.normal else c.count
        out.append((c, slice(i, i + n)))
        i += n
    return out


def to_working(tex: np.ndarray, cfg: MaterialConfig) -> np.ndarray:
    """Storage layout (H, W, cfg.num_channels) in [0, 1] -> working layout, where 2×2 averaging is correct."""
    
    parts = []
    for c in cfg.channels:
        x = tex[..., c.start:c.start + c.count]
        if c.normal:
            x = rebuild_normal_z(x)
        elif c.color_space == "srgb":
            x = srgb_to_linear(x)
        parts.append(x)
    return np.concatenate(parts, axis=-1).astype(np.float32)


def from_working(w: np.ndarray, cfg: MaterialConfig) -> np.ndarray:
    """Working layout -> storage layout (H, W, cfg.num_channels) in [0, 1]."""
    
    parts = []
    for c, s in working_slices(cfg):
        x = w[..., s]
        if c.normal:
            x = x[..., :2] * 0.5 + 0.5
        elif c.color_space == "srgb":
            x = linear_to_srgb(x)
        parts.append(x)
    return np.clip(np.concatenate(parts, axis=-1), 0.0, 1.0).astype(np.float32)


def build_mip_chain(tex: np.ndarray, cfg: MaterialConfig) -> list[np.ndarray]:
    """(N, N, C) texture, N a power of 2 -> [mip 0, mip 1, ..., mip log2(N)], each in storage layout.

    Mip 0 is the input itself. Each next mip is downsampled from the previous one in the working layout,
    with normals renormalized at every level.
    """
    
    assert tex.shape[0] == tex.shape[1] and tex.shape[0] & (tex.shape[0] - 1) == 0, "square, power-of-2 size"
    w = to_working(tex, cfg)
    mips = [tex]
    while w.shape[0] > 1:
        w = downsample_2x(w)
        for c, s in working_slices(cfg):
            if c.normal:
                w[..., s] = normalize(w[..., s])
        mips.append(from_working(w, cfg))
    return mips
