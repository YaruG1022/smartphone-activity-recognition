import math
import unittest

import torch
from torch.nn import functional as F

from harss_ssl.simclr import make_view, nt_xent


class SimCLRTests(unittest.TestCase):
    def test_symmetric_loss_matches_explicit_anchor_loop(self):
        rng = torch.Generator().manual_seed(7)
        a, b = [torch.randn(4, 5, generator=rng, requires_grad=True) for _ in range(2)]
        views = F.normalize(torch.cat((a, b)), dim=1)
        terms = []
        for i in range(8):
            positive = i + 4 if i < 4 else i - 4
            similarities = views[i] @ views.T / 0.2
            denominator = similarities[[j for j in range(8) if j != i]].logsumexp(0)
            terms.append(denominator - similarities[positive])
        loss = nt_xent(a, b)
        torch.testing.assert_close(loss, torch.stack(terms).mean())
        loss.backward()
        for x in (a, b):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0)
        same = torch.ones(4, 5)
        self.assertAlmostEqual(nt_xent(same, same).item(), math.log(7), places=5)
        with self.assertRaises(ValueError):
            nt_xent(a[:1], b[:1])

    def test_views_are_independent_reproducible_and_preserve_input(self):
        x = torch.ones(8, 128, 6)
        gen = torch.Generator().manual_seed(42)
        first, second = make_view(x, gen), make_view(x, gen)
        self.assertFalse(torch.equal(first, second))
        torch.testing.assert_close(first, make_view(x, torch.Generator().manual_seed(42)))
        torch.testing.assert_close(x, torch.ones_like(x))
