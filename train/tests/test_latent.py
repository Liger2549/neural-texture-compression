import torch

from ntc.latent import (LatentGrid, MipPyramid, MultiResGrid, NTCModel, TinyMLP, grid_bpt, latent_mip, level_of,
                        level_sizes, pyramid_bpt, quantize, quantize_noise, quantize_ste, weighted_l2)


def test_grid_lookup_shape():
    grid = LatentGrid(channels=8, size=16)
    assert grid(torch.rand(100, 2)).shape == (100, 8)


def test_grid_lookup_at_texel_center_returns_that_code():
    # UV of grid point (row i, column j) is ((j + 0.5) / S, (i + 0.5) / S): no blending, the exact code comes back.
    grid = LatentGrid(channels=3, size=4)
    i, j = 1, 2
    out = grid(torch.tensor([[(j + 0.5) / 4, (i + 0.5) / 4]]))
    assert torch.allclose(out[0], grid.grid[0, :, i, j], atol=1e-6)


def test_grid_lookup_halfway_is_average():
    # Halfway between two neighbouring grid points (same row): bilinear gives their mean.
    grid = LatentGrid(channels=3, size=4)
    out = grid(torch.tensor([[2 / 4, 0.5 / 4]]))  # between columns 1 and 2, on row 0
    expected = (grid.grid[0, :, 0, 1] + grid.grid[0, :, 0, 2]) / 2
    assert torch.allclose(out[0], expected, atol=1e-6)


def test_tiny_mlp_shape_range_and_params():
    mlp = TinyMLP(in_dim=8, hidden=64, out_dim=7)
    y = mlp(torch.randn(100, 8) * 10)  # large inputs: sigmoid must still keep the output in [0, 1]
    assert y.shape == (100, 7)
    assert torch.all((y >= 0) & (y <= 1))
    assert sum(p.numel() for p in mlp.parameters()) == 5191  # (8*64+64) + (64*64+64) + (64*7+7)


def test_model_shape_and_params():
    model = NTCModel(out_dim=7, channels=[8], sizes=[16], hidden=64)
    assert model(torch.rand(50, 2)).shape == (50, 7)
    assert sum(p.numel() for p in model.parameters()) == 8 * 16 * 16 + 5191


def test_weighted_l2_hand_example():
    # Worked example from M3 step 6.
    pred = torch.full((2, 3), 0.5)
    target = torch.tensor([[1.0, 0.5, 0.0], [0.0, 0.5, 0.5]])
    loss = weighted_l2(pred, target, torch.tensor([2.0, 1.0, 1.0]))
    assert torch.isclose(loss, torch.tensor(0.15625))


def test_weighted_l2_all_ones_is_mse():
    pred, target = torch.rand(64, 7), torch.rand(64, 7)
    loss = weighted_l2(pred, target, torch.ones(7))
    assert torch.isclose(loss, torch.mean((pred - target) ** 2))


def test_training_reduces_loss_and_updates_both_parts():
    # A few Adam steps on a tiny 8x8 target: the loss must drop, and both the grid and the MLP must change.
    torch.manual_seed(0)
    model = NTCModel(out_dim=3, channels=[4], sizes=[4], hidden=16)
    v, u = torch.meshgrid((torch.arange(8) + 0.5) / 8, (torch.arange(8) + 0.5) / 8, indexing="ij")
    uvs = torch.stack([u, v], dim=-1).reshape(-1, 2)
    target = torch.rand(64, 3)
    weights = torch.ones(3)
    grid_before = model.grid.grids[0].grid.detach().clone()
    mlp_before = model.mlp.net[0].weight.detach().clone()
    opt = torch.optim.Adam([
        {"params": model.grid.parameters(), "lr": 1e-2},
        {"params": model.mlp.parameters(), "lr": 1e-3},
    ])

    first = weighted_l2(model(uvs), target, weights).item()
    for _ in range(200):
        loss = weighted_l2(model(uvs), target, weights)
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert loss.item() < first * 0.8
    assert not torch.equal(model.grid.grids[0].grid, grid_before)
    assert not torch.equal(model.mlp.net[0].weight, mlp_before)


def test_grid_bpt():
    assert grid_bpt(512, 8, 16, 2048) == 8.0   # M3 grid, fp16
    assert grid_bpt(512, 8, 4, 2048) == 2.0    # same grid, 4-bit
    assert grid_bpt(1024, 4, 4, 2048) == 4.0   # 2x size = 4x points, half the channels -> 2x the cost


def test_multires_grid_shape_and_params():
    grid = MultiResGrid(sizes=[4, 16], channels=[3, 2])
    assert grid(torch.rand(10, 2)).shape == (10, 5)
    assert grid.out_dim == 5
    assert sum(p.numel() for p in grid.parameters()) == 4 * 4 * 3 + 16 * 16 * 2


def test_multires_grid_concatenates_in_order():
    # Columns are the first grid's codes, then the second grid's codes, for the same UVs.
    grid = MultiResGrid(sizes=[4, 16], channels=[3, 2])
    uv = torch.rand(10, 2)
    out = grid(uv)
    assert torch.allclose(out[:, :3], grid.grids[0](uv))
    assert torch.allclose(out[:, 3:], grid.grids[1](uv))


def test_model_multires_mlp_input_is_sum_of_channels():
    model = NTCModel(out_dim=7, channels=[8, 4], sizes=[4, 16], hidden=64)
    assert model(torch.rand(5, 2)).shape == (5, 7)
    assert model.mlp.net[0].in_features == 12


def test_quantize_worked_example():
    # 2 bits = 4 levels between min -0.3 and max 0.5, step 0.8 / 3.
    x = torch.tensor([-0.3, 0.0, 0.2, 0.5])
    assert torch.allclose(quantize(x, 2), torch.tensor([-0.3, -0.3 + 0.8 / 3, -0.3 + 1.6 / 3, 0.5]))


def test_quantize_levels_and_max_error():
    x = torch.randn(10_000)
    for bits in (2, 4, 8):
        xq = quantize(x, bits)
        step = (x.max() - x.min()) / (2 ** bits - 1)
        assert len(torch.unique(xq)) <= 2 ** bits
        assert (xq - x).abs().max() <= step / 2 + 1e-5  # rounding error is at most half a step


def test_quantize_fixed_range_worked_example():
    # 2 bits = 4 levels in the fixed range [-1, 1]: -1, -1/3, 1/3, 1. The grid's own min/max are ignored,
    # and values outside the range (-3, 2) snap to the edge levels.
    x = torch.tensor([-3.0, -0.2, 0.1, 0.5, 2.0])
    assert torch.allclose(quantize(x, 2, fixed=1.0), torch.tensor([-1.0, -1 / 3, 1 / 3, 1 / 3, 1.0]))


def test_quantize_fixed_range_uses_all_levels_despite_outliers():
    # Most values in [-1, 1] plus one big outlier: min/max wastes levels on the outlier, a fixed range does not.
    torch.manual_seed(0)
    x = torch.cat([torch.rand(10_000) * 2 - 1, torch.tensor([8.0])])
    used_minmax = len(torch.unique(quantize(x, 4)))
    used_fixed = len(torch.unique(quantize(x, 4, fixed=1.0)))
    assert used_fixed == 16
    assert used_minmax < 8


def test_quantize_noise_error_range_and_gradient():
    torch.manual_seed(0)
    x = torch.randn(10_000, requires_grad=True)
    xn = quantize_noise(x, 4)
    step = (x.max() - x.min()).item() / 15
    assert (xn - x).abs().max() <= step / 2 + 1e-5      # same error size as rounding
    assert len(torch.unique(xn)) > 16                    # but not snapped onto levels
    xn.sum().backward()
    inside = (x > x.min()) & (x < x.max())
    assert (x.grad[inside] == 1).float().mean() > 0.99   # gradient passes through (round would give 0)


def test_quantize_ste_rounds_forward_passes_gradient_back():
    x = torch.randn(10_000, requires_grad=True)
    xs = quantize_ste(x, 4)
    assert torch.allclose(xs, quantize(x.detach(), 4), atol=1e-5)  # forward: the same levels as quantize
    xs.sum().backward()
    assert torch.all(x.grad == 1)                                   # backward: slope 1 everywhere, edges included


def test_grid_modes():
    torch.manual_seed(0)
    grid = LatentGrid(channels=2, size=4)
    uv = torch.rand(20, 2)
    plain = grid(uv)
    grid.bits = 2
    grid.mode = "noise"
    assert not torch.allclose(grid(uv), grid(uv))  # noise: random every call
    grid.mode = "ste"
    assert torch.equal(grid(uv), grid(uv))         # STE: deterministic
    assert not torch.allclose(grid(uv), plain)     # ... and snapped onto the 4 levels
    grid.mode = "off"
    assert torch.equal(grid(uv), plain)


def test_latent_mip_averages_2x2_blocks():
    g = torch.arange(16, dtype=torch.float32).reshape(1, 1, 4, 4)   # rows 0-3, 4-7, 8-11, 12-15
    out = latent_mip(g, 2)
    assert out.shape == (1, 1, 2, 2)
    torch.testing.assert_close(out[0, 0], torch.tensor([[2.5, 4.5], [10.5, 12.5]]))
    torch.testing.assert_close(latent_mip(g, 1)[0, 0], torch.tensor([[7.5]]))


def test_latent_mip_keeps_channels_and_small_grids():
    g = torch.rand(1, 3, 8, 8)
    assert latent_mip(g, 4).shape == (1, 3, 4, 4)
    assert latent_mip(g, 2).shape == (1, 3, 2, 2)
    torch.testing.assert_close(latent_mip(g, 8), g)      # already as small as the mip: unchanged
    torch.testing.assert_close(latent_mip(g, 64), g)     # mip bigger than the grid: unchanged


def test_level_of_2048():
    # 12 mips (2048² ... 1²): F0 = mips 0-2, then 2 mips per level, the last level takes 9-11
    assert [level_of(m, 12) for m in range(12)] == [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]


def test_level_of_1024():
    # 11 mips (1024² ... 1²): the chain ends on an even split, so the last level has 2 mips
    assert [level_of(m, 11) for m in range(11)] == [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_level_sizes():
    assert level_sizes([256, 1024], 0) == [256, 1024]
    assert level_sizes([256, 1024], 1) == [64, 256]
    assert level_sizes([256, 1024], 2) == [16, 64]
    assert level_sizes([256, 1024], 4) == [1, 4]            # 256 / 256 = 1
    assert level_sizes([128, 512, 1024], 4) == [1, 2, 4]    # 128 / 256 < 1 -> stays 1


def test_pyramid_levels_and_shapes():
    p = MipPyramid(channels=[8, 4], sizes=[256, 1024], num_mips=12)
    assert len(p.levels) == 5
    assert [[g.grid.shape[-1] for g in level.grids] for level in p.levels] == [
        [256, 1024], [64, 256], [16, 64], [4, 16], [1, 4]]
    assert len(p.all_grids) == 10
    uv = torch.rand(100, 2)
    for m in range(12):
        assert p(uv, m).shape == (100, 12)


def test_pyramid_reads_the_right_level():
    p = MipPyramid(channels=[2], sizes=[64], num_mips=8)     # 8 mips -> 3 levels: 64², 16², 4² (the last serves mips 5-7)
    with torch.no_grad():
        for j, level in enumerate(p.levels):
            level.grids[0].grid.fill_(float(j))               # level j holds the value j everywhere
    uv = torch.rand(10, 2)
    for m in range(8):
        assert torch.all(p(uv, m) == level_of(m, 8))


def test_pyramid_bpt_c8f4():
    # F0 alone: 8 ch x 256² + 4 ch x 1024² at 4 bits for 2048² = 0.5 + 4.0 = 4.5 bpt; the pyramid adds ~6.7%
    p = MipPyramid(channels=[8, 4], sizes=[256, 1024], num_mips=12)
    bpt = pyramid_bpt(p, 4, 2048)
    assert abs(bpt - 4.8) < 0.01
    assert abs(bpt / 4.5 - 1.0667) < 0.001


def test_ntc_model_without_mips_is_unchanged():
    model = NTCModel(out_dim=7, channels=[8, 4], sizes=[16, 64])
    assert model.mlp.net[0].in_features == 12
    assert model(torch.rand(50, 2)).shape == (50, 7)


def test_ntc_model_with_mips_shapes():
    model = NTCModel(out_dim=7, channels=[8, 4], sizes=[64, 256], mips=9)
    assert model.mlp.net[0].in_features == 13              # 12 codes + 1 LOD
    uv = torch.rand(50, 2)
    for m in range(9):
        out = model(uv, m)
        assert out.shape == (50, 7)
        assert 0.0 <= out.min() and out.max() <= 1.0


def test_ntc_model_lod_column():
    # Swap the MLP for "do nothing" to see exactly what it would receive: 12 codes, then mip / (mips - 1)
    model = NTCModel(out_dim=7, channels=[8, 4], sizes=[64, 256], mips=9)
    model.mlp = torch.nn.Identity()
    uv = torch.rand(50, 2)
    for m in range(9):
        x = model(uv, m)
        assert x.shape == (50, 13)
        torch.testing.assert_close(x[:, :12], model.grid(uv, m))
        torch.testing.assert_close(x[:, 12], torch.full((50,), m / 8))


def test_ntc_model_lod_tells_mips_of_one_level_apart():
    # Mips 3 and 4 read the same level (F1), so the same codes; only the LOD differs, and so must the output
    model = NTCModel(out_dim=7, channels=[8, 4], sizes=[64, 256], mips=9)
    uv = torch.rand(50, 2)
    torch.testing.assert_close(model.grid(uv, 3), model.grid(uv, 4))
    assert not torch.allclose(model(uv, 3), model(uv, 4))


def test_grid_wrap_blends_opposite_edges():
    # 1 channel, 4 points per side: column j holds the value j. At u = 0 (the tile edge) a wrapping lookup is
    # halfway between the last column (3) and the first (0): 1.5. Clamping would give 0.
    grid = LatentGrid(channels=1, size=4)
    with torch.no_grad():
        grid.grid.copy_(torch.arange(4.0).repeat(4, 1).reshape(1, 1, 4, 4))
    uv = torch.tensor([[0.0, 0.5], [1.0, 0.5], [0.125, 0.5], [0.625, 0.5]])
    grid.wrap = True
    torch.testing.assert_close(grid(uv)[:, 0], torch.tensor([1.5, 1.5, 0.0, 2.0]))
    grid.wrap = False
    torch.testing.assert_close(grid(uv)[:, 0], torch.tensor([0.0, 3.0, 0.0, 2.0]))


def test_grid_wrap_same_inside():
    # Away from the edges, wrapping changes nothing
    grid = LatentGrid(channels=3, size=16)
    uv = 0.1 + 0.8 * torch.rand(200, 2)
    no_wrap = grid(uv)
    grid.wrap = True
    torch.testing.assert_close(grid(uv), no_wrap)
