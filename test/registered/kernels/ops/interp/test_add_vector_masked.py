"""Masked steering add against a plain PyTorch reference."""

import unittest

import torch

from sglang.kernels.ops.interp.add_vector import add_vector_masked
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference(x, vec, coeff, mask, bit):
    out = x.clone()
    rows = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    if mask is not None:
        rows = ((mask[: x.shape[0]] >> bit) & 1).bool()
    steered = x.float() + coeff.float() * vec.float()
    out[rows] = steered[rows].to(x.dtype)
    return out, rows


def _assert_matches(test, actual, expected, rows):
    # Off rows must be untouched. The kernel's fused multiply-add rounds once and
    # torch rounds twice: one ulp of the result, or of coeff * vec (|.| < 8 here).
    test.assertTrue(torch.equal(actual[~rows], expected[~rows]))
    eps = torch.finfo(actual.dtype).eps
    torch.testing.assert_close(actual[rows], expected[rows], rtol=2 * eps, atol=8 * eps)


class TestAddVectorMasked(CustomTestCase):
    def _check(self, rows, hidden, dtype, vec_dtype, with_mask, bit=3):
        torch.manual_seed(rows * 7 + hidden)
        x = torch.randn(rows, hidden, device="cuda", dtype=dtype)
        vec = torch.randn(hidden, device="cuda", dtype=vec_dtype)
        coeff = torch.tensor([1.75], device="cuda", dtype=torch.float32)
        mask = None
        if with_mask:
            mask = torch.randint(0, 1 << 8, (rows + 5,), device="cuda")
        expected, rows_on = _reference(x, vec, coeff, mask, bit)
        actual = add_vector_masked(x.clone(), vec, coeff, mask=mask, bit=bit)
        _assert_matches(self, actual, expected, rows_on)

    def test_matches_reference(self):
        for rows in (1, 7, 128, 4096):
            for hidden in (896, 1000, 4096):
                for dtype in (torch.float16, torch.bfloat16, torch.float32):
                    for with_mask in (False, True):
                        with self.subTest(
                            rows=rows, hidden=hidden, dtype=dtype, mask=with_mask
                        ):
                            self._check(rows, hidden, dtype, dtype, with_mask)

    def test_fp32_vector_on_fp16_rows(self):
        self._check(64, 896, torch.float16, torch.float32, with_mask=True)

    def test_strided_rows(self):
        base = torch.randn(32, 2048, device="cuda", dtype=torch.float16)
        x = base[:, :896]
        vec = torch.randn(896, device="cuda", dtype=torch.float16)
        coeff = torch.tensor([0.5], device="cuda")
        expected, rows_on = _reference(x, vec, coeff, None, 0)
        untouched = base[:, 896:].clone()
        add_vector_masked(x, vec, coeff)
        _assert_matches(self, base[:, :896], expected, rows_on)
        self.assertTrue(torch.equal(base[:, 896:], untouched))

    def test_coeff_change_is_seen_by_a_captured_graph(self):
        x = torch.zeros(4, 896, device="cuda", dtype=torch.float32)
        vec = torch.ones(896, device="cuda", dtype=torch.float32)
        coeff = torch.tensor([1.0], device="cuda")
        add_vector_masked(x, vec, coeff)  # compile outside capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            add_vector_masked(x, vec, coeff)
        x.zero_()
        coeff.copy_(torch.tensor([3.0]))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.all(x == 3.0))


class TestAddVectorGated(CustomTestCase):
    def test_gate_selects_rows_with_mask(self):
        # Gate is a strided column of an fp16 [rows, classes] buffer, as a probe writes;
        # a row moves only if its mask bit is set and its gate passes, never on NaN.
        torch.manual_seed(5)
        rows = 300
        x = torch.randn(rows, 896, device="cuda", dtype=torch.float16)
        vec = torch.randn(896, device="cuda", dtype=torch.float32)
        coeff = torch.tensor([1.25], device="cuda")
        probe = torch.rand(rows + 3, 2, device="cuda", dtype=torch.float16)
        probe[::7, 1] = float("nan")
        probe[10, 1] = 0.5  # equal to the threshold: fails both strict compares
        threshold = torch.tensor([0.5], device="cuda")
        mask = torch.randint(0, 1 << 4, (rows,), device="cuda")
        for compare, passes in (("bigger_than", torch.gt), ("smaller_than", torch.lt)):
            with self.subTest(compare=compare):
                gate = probe[:, 1]
                expected, rows_on = _reference(x, vec, coeff, mask, 2)
                rows_on &= passes(gate[:rows].float(), threshold)
                expected = torch.where(rows_on[:, None], expected, x)
                actual = add_vector_masked(
                    x.clone(),
                    vec,
                    coeff,
                    mask=mask,
                    bit=2,
                    gate=gate,
                    threshold=threshold,
                    compare=compare,
                )
                self.assertGreater(int(rows_on.sum()), 10)
                self.assertGreater(int((~rows_on).sum()), 10)
                _assert_matches(self, actual, expected, rows_on)

    def test_threshold_change_is_seen_by_a_captured_graph(self):
        x = torch.zeros(3, 896, device="cuda", dtype=torch.float32)
        vec = torch.ones(896, device="cuda", dtype=torch.float32)
        coeff = torch.tensor([1.0], device="cuda")
        gate = torch.tensor([0.2, 0.5, 0.8], device="cuda")
        threshold = torch.tensor([0.9], device="cuda")
        kw = dict(gate=gate, threshold=threshold)
        add_vector_masked(x, vec, coeff, **kw)  # compile outside capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            add_vector_masked(x, vec, coeff, **kw)
        x.zero_()
        threshold.copy_(torch.tensor([0.3]))
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(x[:, 0].tolist(), [0.0, 1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
