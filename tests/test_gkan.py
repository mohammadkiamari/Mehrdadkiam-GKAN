import pytest
import torch

from gkan import GCN, GKAN, KANLayer, count_parameters
from gkan.data import GraphData, make_split, normalized_adjacency
from gkan.kan_layer import bspline_basis, uniform_grid
from gkan.train import TrainConfig, train

EDGES = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 4], [1, 0]])


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_basis_is_a_local_partition_of_unity(degree):
    knots = uniform_grid(torch.tensor([-1.0]), torch.tensor([1.0]), 5, degree)
    x = torch.linspace(-1, 0.999, 101)[:, None]
    basis = bspline_basis(x, knots, degree)
    assert basis.shape == (101, 1, 5 + degree)
    assert (basis >= -1e-6).all()
    assert (basis > 1e-6).sum(-1).max() <= degree + 1
    torch.testing.assert_close(basis.sum(-1), torch.ones(101, 1))


def test_cubic_basis_matches_known_values():
    knots = uniform_grid(torch.tensor([0.0]), torch.tensor([4.0]), 4, 3)
    basis = bspline_basis(torch.tensor([[2.0]]), knots, 3)[0, 0]
    # A uniform cubic B-spline takes the values 1/6, 4/6, 1/6 at its interior knots.
    torch.testing.assert_close(basis, torch.tensor([0, 0, 1 / 6, 4 / 6, 1 / 6, 0, 0]))


def test_layer_equals_explicit_sum_over_edges():
    torch.manual_seed(0)
    layer = KANLayer(3, 2, grid_size=4, degree=2)
    torch.nn.init.normal_(layer.spline_weight)
    x = torch.rand(6, 3) * 2 - 1
    basis = bspline_basis(x, layer.knots, 2)
    expected = torch.zeros(6, 2)
    for q in range(2):
        for p in range(3):
            spline = (layer.coef[q, p] * basis[:, p]).sum(-1)
            expected[:, q] += layer.base_weight[q, p] * torch.nn.functional.silu(x[:, p])
            expected[:, q] += layer.spline_weight[q, p] * spline
    torch.testing.assert_close(layer(x), expected + layer.bias)


def test_grid_update_covers_inputs_and_preserves_function():
    torch.manual_seed(0)
    layer = KANLayer(2, 3, grid_size=5, degree=3)
    # The second update sees an unchanged range, so its refit should be lossless.
    x = torch.rand(400, 2) * 6 - 3
    layer.update_grid(x)
    torch.nn.init.normal_(layer.coef)
    before = layer(x)
    layer.update_grid(x)
    torch.testing.assert_close(layer(x), before, atol=1e-3, rtol=1e-3)
    assert (layer.knots[:, 3] < x.min(0).values).all()
    assert (layer.knots[:, -4] > x.max(0).values).all()


def test_grid_update_handles_constant_and_binary_inputs():
    torch.manual_seed(0)
    layer = KANLayer(2, 3, grid_size=10, degree=2)
    x = torch.stack([torch.zeros(50), (torch.arange(50) % 2).float()], dim=1)
    layer.update_grid(x)
    torch.nn.init.normal_(layer.coef)
    before = layer(x)
    layer.update_grid(x)
    assert torch.isfinite(layer.coef).all()
    torch.testing.assert_close(layer(x), before, atol=1e-3, rtol=1e-3)


def test_grid_update_keeps_coefficients_bounded():
    torch.manual_seed(0)
    layer = KANLayer(50, 3, grid_size=9, degree=2)
    # Heavy-tailed inputs leave the outer bases barely supported, so the refit is
    # ill-conditioned. Without the cutoff, coefficients here exceed 1e4.
    layer.update_grid(torch.randn(300, 50) ** 3)
    for _ in range(5):
        torch.nn.init.normal_(layer.coef)
        layer.update_grid(torch.randn(300, 50) ** 3)
        assert layer.coef.abs().max() < 100


def test_basis_cache_follows_input_and_grid_changes():
    layer = KANLayer(2, 3)
    x = torch.rand(8, 2)

    def expect_fresh():
        torch.testing.assert_close(layer._basis(x), bspline_basis(x, layer.knots, layer.degree))

    expect_fresh()
    expect_fresh()
    x.mul_(0.5)
    expect_fresh()
    layer.knots.mul_(2)
    expect_fresh()


def test_normalized_adjacency_matches_dense_formula():
    a = torch.eye(5)
    for i, j in EDGES.tolist():
        a[i, j] = a[j, i] = 1
    d = a.sum(1).rsqrt().diag()
    torch.testing.assert_close(normalized_adjacency(EDGES, 5).to_dense(), d @ a @ d)


def test_architectures_follow_equations_5_and_6():
    torch.manual_seed(0)
    adj, x = normalized_adjacency(EDGES, 5), torch.rand(5, 4)
    one, two = GKAN([4, 3, 2], architecture=1), GKAN([4, 3, 2], architecture=2)
    a = adj.to_dense()
    torch.testing.assert_close(one(x, adj), one.layers[1](a @ one.layers[0](a @ x)))
    torch.testing.assert_close(two(x, adj), a @ two.layers[1](a @ two.layers[0](x)))


@pytest.mark.parametrize(
    "features, hidden, grid, degree, expected",
    [(100, 16, 10, 1, 22279), (100, 16, 9, 2, 22279), (100, 16, 3, 1, 10295),
     (200, 17, 2, 2, 21138), (200, 20, 2, 1, 20727)],
)  # fmt: skip
def test_gkan_parameter_counts_match_paper(features, hidden, grid, degree, expected):
    for architecture in (1, 2):
        model = GKAN([features, hidden, 7], architecture, grid, degree)
        assert count_parameters(model) == expected


@pytest.mark.parametrize(
    "features, hidden, expected", [(100, 205, 22147), (100, 100, 10807), (200, 104, 21639)]
)
def test_gcn_parameter_counts_match_paper(features, hidden, expected):
    assert count_parameters(GCN([features, hidden, 7])) == expected


@pytest.mark.parametrize("name, sizes", [("figures", (140, 300, 1000)), ("text", (1000, 200, 300))])
def test_splits_are_disjoint(name, sizes):
    split = make_split(name, 2708, seed=3)
    assert tuple(map(len, split)) == sizes
    assert len(torch.cat(split).unique()) == sum(sizes)


@pytest.mark.parametrize("architecture", [None, 1, 2])
def test_training_fits_a_small_graph(architecture):
    torch.manual_seed(0)
    n = 30
    y = torch.arange(n) % 2
    x = torch.randn(n, 4) + 2 * y[:, None]
    same_class_ring = torch.tensor([[i, (i + 2) % n] for i in range(n)])
    data = GraphData(
        x, y, normalized_adjacency(same_class_ring, n), *torch.arange(n).split([10, 10, 10])
    )
    model = GCN([4, 8, 2]) if architecture is None else GKAN([4, 8, 2], architecture)
    result = train(model, data, TrainConfig(epochs=100))
    assert len(result.history["test_acc"]) == 101
    assert result.best["val_loss"] == min(result.history["val_loss"])
    assert result.final["test_acc"] >= 0.9
