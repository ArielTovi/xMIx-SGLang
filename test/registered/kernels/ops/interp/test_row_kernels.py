"""xMIx's projection removal, row copy and cosine score against PyTorch references."""

import unittest

import torch

from sglang.kernels.ops.interp.copy_rows import copy_rows_masked
from sglang.kernels.ops.interp.cos_sim import cos_sim_rows
from sglang.kernels.ops.interp.project_out import project_out_masked
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _selection(rows, *, with_gate, bit=3):
    """A mask with some rows off and, optionally, a strided gate column with a NaN."""
    mask = torch.randint(0, 1 << 8, (rows + 5,), device="cuda")
    on = ((mask[:rows] >> bit) & 1).bool()
    kw = dict(mask=mask, bit=bit)
    if with_gate:
        gate = torch.randn(rows + 5, 2, device="cuda")[:, 1]
        gate[0] = float("nan")
        threshold = torch.tensor([0.1], device="cuda")
        on &= gate[:rows] > 0.1
        kw.update(gate=gate, threshold=threshold, compare="bigger_than")
    return kw, on


def _strided(rows, hidden, dtype):
    # Rows of a wider tensor: contiguous rows with a row stride past hidden.
    return torch.randn(rows, hidden + 64, device="cuda", dtype=dtype)[:, :hidden]


class TestProjectOutMasked(CustomTestCase):
    def test_matches_reference_and_leaves_off_rows(self):
        for rows in (1, 7, 128):
            for hidden in (896, 1000, 4096):
                for dtype in DTYPES:
                    for with_gate in (False, True):
                        with self.subTest(
                            rows=rows, hidden=hidden, dtype=dtype, gate=with_gate
                        ):
                            torch.manual_seed(rows + hidden)
                            x = _strided(rows, hidden, dtype)
                            r = torch.randn(hidden, device="cuda", dtype=dtype)
                            u = r / r.norm()
                            kw, on = _selection(rows, with_gate=with_gate)
                            before = x.clone()
                            project_out_masked(x, u, **kw)
                            d = (before.float() @ u.float()).to(dtype)
                            expected = before - d[:, None] * u
                            self.assertTrue(torch.equal(x[~on], before[~on]))
                            # The kernel may fuse the multiply-subtract: one rounding,
                            # not two. |d u| < 8 here.
                            eps = torch.finfo(dtype).eps
                            torch.testing.assert_close(
                                x[on], expected[on], rtol=2 * eps, atol=8 * eps
                            )
                            if dtype == torch.float32:
                                # What is left is orthogonal to u.
                                left = (x[on] @ u).abs()
                                self.assertLess(
                                    float(left.sum()), 1e-3 * len(left) + 1e-9
                                )


class TestCopyRowsMasked(CustomTestCase):
    def test_copies_selected_rows_only(self):
        for rows in (1, 7, 128):
            for dtype in DTYPES:
                for with_gate in (False, True):
                    with self.subTest(rows=rows, dtype=dtype, gate=with_gate):
                        x = _strided(rows, 896, dtype)
                        src = _strided(rows + 3, 896, torch.float32)
                        kw, on = _selection(rows, with_gate=with_gate)
                        before = x.clone()
                        copy_rows_masked(x, src, **kw)
                        self.assertTrue(torch.equal(x[~on], before[~on]))
                        self.assertTrue(torch.equal(x[on], src[:rows][on].to(dtype)))


class TestCosSimRows(CustomTestCase):
    def test_matches_reference(self):
        for rows in (1, 7, 128):
            for hidden in (896, 4096):
                for dtype in DTYPES:
                    with self.subTest(rows=rows, hidden=hidden, dtype=dtype):
                        x = _strided(rows, hidden, dtype)
                        y = torch.tanh(_strided(rows, hidden, torch.float32))
                        out = torch.full((rows + 2, 3), -7.0, device="cuda")[:, 1]
                        cos_sim_rows(x, y, out)
                        xf = x.float()
                        expected = (xf * y).sum(1) / (
                            xf.norm(dim=1) * y.norm(dim=1) + 1e-8
                        )
                        torch.testing.assert_close(
                            out[:rows], expected, rtol=0, atol=1e-6
                        )
                        self.assertTrue(bool((out[rows:] == -7.0).all()))


if __name__ == "__main__":
    unittest.main()
