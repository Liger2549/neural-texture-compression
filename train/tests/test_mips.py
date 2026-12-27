from pathlib import Path

import numpy as np

from ntc.material import load_config, rebuild_normal_z
from ntc.mips import (build_mip_chain, downsample_2x, linear_to_srgb, lod_from_uv, mip_probs, normalize,
                      srgb_to_linear)

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "materials" / "Metal016.json"


def test_downsample_2x_worked_example():
    # the 4×4 example from the M5 explanation, as one channel
    a = np.array([[0, 1, 8, 8],
                  [1, 2, 8, 8],
                  [4, 4, 0, 0],
                  [4, 4, 2, 2]], dtype=np.float32)[..., None]
    out = downsample_2x(a)
    assert out.shape == (2, 2, 1)
    np.testing.assert_allclose(out[..., 0], [[1, 8], [4, 1]])
    np.testing.assert_allclose(downsample_2x(out)[..., 0], [[3.5]])


def test_downsample_2x_keeps_channels_apart():
    a = np.zeros((4, 4, 2), dtype=np.float32)
    a[..., 0] = 1.0                       # channel 0 all ones, channel 1 all zeros
    out = downsample_2x(a)
    assert out.shape == (2, 2, 2)
    np.testing.assert_allclose(out[..., 0], 1.0)
    np.testing.assert_allclose(out[..., 1], 0.0)


def test_normalize():
    v = np.array([[3.0, 0.0, 4.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    out = normalize(v)
    np.testing.assert_allclose(out[0], [0.6, 0.0, 0.8], rtol=1e-6)
    assert np.all(np.isfinite(out[1]))    # length 0 must not give NaN


def test_srgb_round_trip():
    x = np.linspace(0, 1, 101, dtype=np.float32)
    np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(x)), x, atol=1e-5)


def _random_material(n: int = 8, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tex = rng.random((n, n, 7), dtype=np.float32)
    # keep normal XY inside the unit circle so Z is real
    xy = tex[..., 3:5] * 2 - 1
    xy *= 0.7 / np.maximum(np.linalg.norm(xy, axis=-1, keepdims=True), 0.7)
    tex[..., 3:5] = xy * 0.5 + 0.5
    return tex


def test_chain_shapes():
    cfg = load_config(CONFIG)
    mips = build_mip_chain(_random_material(8), cfg)
    assert [m.shape for m in mips] == [(8, 8, 7), (4, 4, 7), (2, 2, 7), (1, 1, 7)]


def test_constant_texture_stays_constant():
    cfg = load_config(CONFIG)
    tex = np.full((8, 8, 7), 0.3, dtype=np.float32)
    tex[..., 3:5] = 0.5                   # flat normal (0, 0, 1)
    for m in build_mip_chain(tex, cfg):
        np.testing.assert_allclose(m, tex[:m.shape[0], :m.shape[1]], atol=1e-5)


def test_albedo_averaged_in_linear_space():
    # black/white checkerboard in sRGB: the right mip 1 value is linear 0.5, i.e. sRGB ~0.735 (not 0.5)
    cfg = load_config(CONFIG)
    tex = np.zeros((2, 2, 7), dtype=np.float32)
    tex[..., 3:5] = 0.5
    tex[0, 0, :3] = tex[1, 1, :3] = 1.0
    mip1 = build_mip_chain(tex, cfg)[1]
    np.testing.assert_allclose(mip1[0, 0, :3], linear_to_srgb(np.float32(0.5)), atol=1e-5)
    np.testing.assert_allclose(mip1[0, 0, 5:], 0.0)   # roughness, metalness: plain average of zeros


def test_normals_renormalized():
    # n1 = (0.6, 0, 0.8) and n2 = (0, 0.6, 0.8) on a checkerboard. Their average (0.3, 0.3, 0.8) has length 0.906;
    # renormalized it is (0.331, 0.331, 0.883). Without renormalizing, the stored XY would stay (0.3, 0.3).
    cfg = load_config(CONFIG)
    tex = np.zeros((2, 2, 7), dtype=np.float32)
    n1, n2 = np.array([0.6, 0.0]), np.array([0.0, 0.6])
    tex[0, 0, 3:5] = tex[1, 1, 3:5] = n1 * 0.5 + 0.5
    tex[0, 1, 3:5] = tex[1, 0, 3:5] = n2 * 0.5 + 0.5
    xy = build_mip_chain(tex, cfg)[1][0, 0, 3:5] * 2 - 1
    np.testing.assert_allclose(xy, 0.3 / np.sqrt(0.82), atol=1e-5)
    assert np.linalg.norm(rebuild_normal_z(build_mip_chain(tex, cfg)[1][..., 3:5])[0, 0]) > 0.999


def test_mip_probs_by_area():
    # uniform = 0: purely by area, each mip has a quarter of the texels of the one above
    p = mip_probs(12, 0.0)
    assert p.shape == (12,)
    np.testing.assert_allclose(p.sum(), 1.0)
    np.testing.assert_allclose(p[:-1] / p[1:], 4.0)
    np.testing.assert_allclose(p[0], 0.75, atol=1e-6)       # mip 0 is ~3/4 of all texels in the chain


def test_mip_probs_uniform_share():
    np.testing.assert_allclose(mip_probs(12, 1.0), np.full(12, 1 / 12))
    p = mip_probs(12, 0.05)                                   # D15 default
    np.testing.assert_allclose(p.sum(), 1.0)
    np.testing.assert_allclose(p[0], 0.95 * mip_probs(12, 0.0)[0] + 0.05 / 12)
    assert p[11] > 0.05 / 12 - 1e-9                           # even the 1×1 mip gets its uniform share
    assert np.all(np.diff(p) < 0)                             # bigger mips are picked more often


def _uv_ramp(h: int, w: int, step_x: float, step_y: float) -> np.ndarray:
    """(h, w, 2) UVs that move step_x in u per pixel to the right and step_y in v per pixel down."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    return np.stack([x * step_x, y * step_y], axis=-1)


def test_lod_one_texel_per_pixel_is_mip_0():
    np.testing.assert_allclose(lod_from_uv(_uv_ramp(6, 6, 1 / 256, 1 / 256), 256), 0.0, atol=1e-9)


def test_lod_8_texels_per_pixel_is_mip_3():
    np.testing.assert_allclose(lod_from_uv(_uv_ramp(6, 6, 8 / 256, 8 / 256), 256), 3.0, atol=1e-9)


def test_lod_takes_the_longer_step():
    # 2 texels per pixel across, 8 down (a floor seen at a low angle): the GPU picks the longer one -> mip 3
    np.testing.assert_allclose(lod_from_uv(_uv_ramp(6, 6, 2 / 256, 8 / 256), 256), 3.0, atol=1e-9)


def test_lod_magnified_is_negative():
    # half a texel per pixel: magnified, lod -1 (the renderer clamps it to mip 0)
    np.testing.assert_allclose(lod_from_uv(_uv_ramp(6, 6, 0.5 / 256, 0.5 / 256), 256), -1.0, atol=1e-9)
