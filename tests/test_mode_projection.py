"""Regression tests for the matrix-free mode projection (CPU or CUDA)."""
import unittest
import torch

from pusher_model.mode_projection import project_mode_displacements


class ProjectionTests(unittest.TestCase):
    def check_projection(self, sizes, ranks, device):
        torch.manual_seed(13)
        factors, dense = [], []
        for n, k in zip(sizes, ranks, strict=True):
            root = torch.linspace(1., 15., n, device=device).repeat_interleave(3)
            raw = torch.randn(3*n, k, device=device)
            # Remove the three mass-weighted rigid translations before QR.
            translations = root.reshape(n, 3)
            raw = raw.reshape(n, 3, k)
            raw = raw - translations[..., None] * (
                (raw * translations[..., None]).sum(0) /
                translations.square().sum(0)[:, None]
            )
            q = torch.linalg.qr(raw.reshape(3*n, k), mode="reduced").Q
            factors.append((root, q))
            dense.append((q @ q.T) * root[None, :] / root[:, None])
        x = (torch.randn(sum(sizes), 3, device=device) * .1).requires_grad_()
        expected = (torch.block_diag(*dense) @ x.flatten()).reshape_as(x)
        actual = project_mode_displacements(x, factors, sizes)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        probe = torch.randn_like(x)
        ga = torch.autograd.grad((actual * probe).sum(), x)[0]
        ge = torch.autograd.grad((expected * probe).sum(), x)[0]
        torch.testing.assert_close(ga, ge, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(
            project_mode_displacements(actual, factors, sizes), actual,
            atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(
            project_mode_displacements(torch.ones_like(x), factors, sizes),
            torch.zeros_like(x), atol=2e-6, rtol=0)
        if len(sizes) > 1:
            isolated = torch.zeros_like(x)
            isolated[:sizes[0]] = x[:sizes[0]].detach()
            projected = project_mode_displacements(isolated, factors, sizes)
            self.assertEqual(torch.count_nonzero(projected[sizes[0]:]).item(), 0)

    def test_single_cell(self):
        self.check_projection([48], [12], "cpu")

    def test_heterogeneous_batch(self):
        self.check_projection([8, 48, 100], [1, 12, 24], "cpu")

    def test_large_cell(self):
        self.check_projection([500], [12], "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check_projection([8, 48, 100], [1, 12, 24], "cuda")


if __name__ == "__main__":
    unittest.main()
