import numpy as np

from imc.scene_split import DEFAULTS, propose


def _blocks(sizes, inside=1.0, cross=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n = sum(sizes)
    lab = np.repeat(np.arange(len(sizes)), sizes)
    g = np.where(lab[:, None] == lab[None, :], inside, cross) * rng.uniform(0.5, 1.5, (n, n))
    g = (g + g.T) / 2
    np.fill_diagonal(g, 0)
    return g, lab


def test_splits_clean_blocks():
    g, lab = _blocks([30, 20, 25], cross=0.0005)
    out, info = propose(g, {**DEFAULTS})
    assert out is not None and info["k"] == 3
    assert all(len(set(out[lab == c])) == 1 for c in range(3))


def test_keeps_connected_scene():
    g, _ = _blocks([40, 40], cross=0.2)
    out, info = propose(g, {**DEFAULTS})
    assert out is None and info["reason"] == "no valid k"


def test_small_model_kept():
    g, _ = _blocks([10, 10])
    out, info = propose(g, {**DEFAULTS})
    assert out is None and info["reason"] == "small"


def test_children_below_min_child_rejected():
    g, _ = _blocks([40, 8], cross=0.0)
    out, _ = propose(g, {**DEFAULTS})
    assert out is None


def test_unlinked_images_join_largest_group():
    g, lab = _blocks([30, 20], cross=0.0)
    g = np.pad(g, ((0, 1), (0, 1)))
    out, info = propose(g, {**DEFAULTS})
    assert out is not None and out[-1] == out[0]
