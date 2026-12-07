"""Regression checks for the rotation transform and mobile-compatible fine-tuning model."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from demo import DemoCNN
from orientation import PocketCNN, rotated


class OrientationTests(unittest.TestCase):
    def test_quarter_turn_in_physical_units(self):
        mean = torch.arange(6, dtype=torch.float32)
        scale = torch.arange(1, 7, dtype=torch.float32)
        raw = torch.tensor([[[2., 3., 4., 5., 6., 7.]]])
        x = (raw - mean) / scale
        turned = rotated(x, torch.tensor(torch.pi / 2), mean, scale)
        expected = torch.tensor([[[-3., 2., 4., -6., 5., 7.]]])
        torch.testing.assert_close(turned * scale + mean, expected)

    def test_training_model_matches_bundled_runtime(self):
        baseline = DemoCNN()
        x = np.random.default_rng(573).normal(size=(4, 128, 6)).astype(np.float32)
        physical = x * baseline.scale + baseline.mean
        actual = PocketCNN(baseline)(torch.tensor(x)).detach().numpy()
        np.testing.assert_allclose(actual, baseline.predict(physical), rtol=1e-4, atol=1e-4)
