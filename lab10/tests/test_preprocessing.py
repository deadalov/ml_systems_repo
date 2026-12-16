"""Unit tests for input validation and preprocessing."""
import numpy as np
import pytest
import torch

from app.model import (InputError, MEAN, STD, input_hash, preprocess, preprocess_batch,
                       validate_image)


def test_valid_image_passes():
    arr = validate_image(np.full((28, 28), 0.5).tolist())
    assert arr.shape == (28, 28) and arr.dtype == np.float32


def test_preprocess_shape_dtype():
    x = preprocess(np.zeros((28, 28), dtype=np.float32))
    assert x.shape == (1, 1, 28, 28)
    assert x.dtype == torch.float32


def test_preprocess_standardisation_values():
    x = preprocess(np.full((28, 28), MEAN, dtype=np.float32))
    assert torch.allclose(x, torch.zeros_like(x), atol=1e-6)
    x1 = preprocess(np.ones((28, 28), dtype=np.float32))
    assert torch.allclose(x1, torch.full_like(x1, (1 - MEAN) / STD), atol=1e-5)


def test_single_and_batch_preprocessing_agree(fixed_set):
    imgs = fixed_set[0][:5]
    batch = preprocess_batch(imgs)
    for i in range(5):
        single = preprocess(validate_image(imgs[i] / 255.0))
        assert torch.allclose(single[0], batch[i], atol=1e-6)


@pytest.mark.parametrize("bad, msg", [
    (np.zeros((27, 28)).tolist(), "28 rows"),
    (np.zeros((28, 27)).tolist(), "28 values"),
    ([[0.0] * 28] * 27 + [[0.0] * 29], "28 values"),
    (np.full((28, 28), 1.5).tolist(), "in [0.0, 1.0]"),
    (np.full((28, 28), -0.1).tolist(), "in [0.0, 1.0]"),
    ((np.ones((28, 28)) * 255).tolist(), "in [0.0, 1.0]"),
    ([["a"] * 28] * 28, "numbers"),
    ("not an image", "28 rows"),
])
def test_invalid_inputs_raise(bad, msg):
    with pytest.raises(InputError, match=msg.replace("[", r"\[").replace("]", r"\]")):
        validate_image(bad)


def test_nan_rejected():
    a = np.zeros((28, 28))
    a[3, 3] = np.nan
    with pytest.raises(InputError, match="finite"):
        validate_image(a.tolist())


def test_input_hash_is_deterministic():
    a = np.random.RandomState(0).rand(28, 28).astype(np.float32)
    assert input_hash(a) == input_hash(a.copy())
    assert input_hash(a) != input_hash(a + 0.001)
