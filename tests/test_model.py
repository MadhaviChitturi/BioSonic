import copy

import numpy as np
import pytest
import torch

from biosonic.data import load_config
from biosonic.model import (build_model, load_checkpoint, predict_probabilities, save_checkpoint)
from biosonic.training import (BASELINES, baseline_probabilities, class_weights, clip_metrics,
                               set_input_scale, train_epoch)

CONFIG = load_config()


def made_up(count=16):
    """Noise clips; the second half has a short bright mark."""
    x = np.random.default_rng(0).normal(0.8, 0.2, (count, 128, 94)).astype("float32")
    y = np.repeat([0, 1], count // 2)
    x[y == 1, 60:66, 40:50] += 2
    return x, y


def trained(x, y, steps=15):
    torch.manual_seed(42)
    model = build_model(CONFIG)
    set_input_scale(model, x)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    order = torch.Generator().manual_seed(42)
    losses = [train_epoch(model, optimiser, x, y, class_weights(y), 8, order) for _ in range(steps)]
    return model, losses


def test_output_shape_and_probabilities():
    model = build_model(CONFIG)
    assert model(torch.zeros(3, 1, 128, 94)).shape == (3, 2)
    p = predict_probabilities(model, made_up()[0])
    assert p.shape == (16,) and ((p >= 0) & (p <= 1)).all()


def test_learns_an_easy_pattern_and_is_repeatable():
    x, y = made_up()
    model, losses = trained(x, y)
    assert losses[-1] < losses[0] / 2
    assert ((predict_probabilities(model, x) >= 0.5) == y).all()
    assert trained(x, y, 3)[1] == losses[:3]


def test_probabilities_do_not_depend_on_batching():
    x, y = made_up()
    model, _ = trained(x, y, 2)
    np.testing.assert_allclose(predict_probabilities(model, x, 16),
                               predict_probabilities(model, x, 3), atol=1e-5)


def test_checkpoint_round_trip_uses_its_own_config(tmp_path):
    x, y = made_up()
    model, _ = trained(x, y, 2)
    save_checkpoint(tmp_path / "m.pth", model, copy.deepcopy(CONFIG), epoch=2)
    again, saved = load_checkpoint(tmp_path / "m.pth")
    assert saved["epoch"] == 2 and saved["config"] == CONFIG
    np.testing.assert_array_equal(predict_probabilities(model, x), predict_probabilities(again, x))


def test_class_weights_balance_the_classes():
    np.testing.assert_allclose(class_weights(np.array([0, 0, 0, 1])), [2 / 3, 2])


def test_metrics_match_a_hand_count():
    m = clip_metrics(np.array([1, 1, 1, 0, 0]), np.array([0.9, 0.5, 0.2, 0.7, 0.1]), 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == m["recall"] == m["f1"] == pytest.approx(2 / 3)
    # Ranked 1, 0, 1, 1, 0: precision at each call is 1, 2/3, 3/4.
    assert m["average_precision"] == pytest.approx((1 + 2 / 3 + 3 / 4) / 3)


@pytest.mark.parametrize("name", BASELINES)
def test_baselines_learn_an_easy_pattern(name):
    x, y = made_up(40)
    assert ((baseline_probabilities(name, x, y, x) >= 0.5) == y).all()
