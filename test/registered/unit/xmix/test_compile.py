"""The .xmix compiler: refusals, determinism and cache keys of its output."""

import os
import tempfile
import unittest

import torch

from sglang.srt.xmix import requests as xmix_requests
from sglang.srt.xmix.compile import compile_files
from sglang.srt.xmix.dsl.errors import XmixError
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

HIDDEN = 8


class TestCompile(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.defines = {
            "lib": torch.randn(3, HIDDEN, generator=torch.Generator().manual_seed(0)),
            "w2": torch.ones(2, HIDDEN),
            "w1": torch.ones(HIDDEN),
            "_cond_bias": torch.zeros(()),
            "t": 0.5,
        }

    def _compile(self, text, *, name="a", out="out"):
        path = os.path.join(self.dir.name, f"{name}.xmix")
        with open(path, "w") as f:
            f.write(text)
        return compile_files(
            [path],
            out_dir=os.path.join(self.dir.name, out),
            hidden_size=HIDDEN,
            vocab_size=32,
            dtype="float16",
            defines=self.defines,
        )

    def test_unsupported_or_unsound_programs_are_refused(self):
        """Each refusal guards a program the lowering would otherwise get wrong:
        an op it cannot express yet, a per-row table that depends on batch
        position, a missing input, or a condition the bridge does not define."""
        adder = (
            "self.a = SteeringVectorAdder(r=lib, scales=s, vec_indices=i, n_vecs_per_token=n)\n"
            'm.write(self.a.run).layer([1]).submodule("mlp.post")\n'
        )
        steer = 'm.write(SteeringVector(lib).run).layers([3]).submodule("mlp.post")'
        cases = [
            (
                "self.x = SteeringVectorDotSubtractNormalized(steering_vector=lib, vec_indices=lib)\n"
                'm.write(self.x.run).layer([1]).submodule("mlp.post")\n',
                "step 4b",
            ),
            (
                "self.c = CondProjCosSim(condition_projector=lib, threshold=t)\n"
                f'{steer}.cond(self.c.gates("vec_indices").layer([1]).submodule("mlp.post"))\n',
                "step 4b",
            ),
            (
                "s = torch.ones(16, 3); s[5, 0] = 2.0\n"
                "i = torch.zeros(16, 3, dtype=torch.int32)\n"
                "n = torch.ones(16, dtype=torch.int32)\n" + adder,
                "scales row 5 differs",
            ),
            (
                'm.write(SteeringVector(nope).run).layers([3]).submodule("mlp.post")\n',
                "'nope' is not defined",
            ),
            (
                f'{steer}.cond(LinearProbe.biggerThan(w2, t).layer([1]).submodule("mlp.post"))\n',
                "1-class probe",
            ),
            (
                f'{steer}.cond(LinearProbe.biggerThan(w1, t).layer([1, 2]).submodule("mlp.post"))\n',
                "one layer",
            ),
            (
                "x = 1\ny = 1 / 0\n" + steer + "\n",
                ":2:1: preamble raised ZeroDivisionError",
            ),
        ]
        for text, error in cases:
            with self.subTest(error=error):
                with self.assertRaisesRegex(XmixError, error):
                    self._compile(text)

    def test_output_is_deterministic_and_keys_follow_each_statement(self):
        """Cache keys hash the compiled files, so recompiling an unchanged
        program must not split the prefix cache, and an edit to one statement
        must split only that app's."""
        program = (
            "self.k = SteeringVectorScaledAdder(r=lib[0], coeff={coeff})\n"
            'm.write(self.k.run).layer([1]).submodule("mlp.post")\n'
            'm.write(SteeringVector(lib).run).layers([3]).submodule("mlp.post")\n'
        )

        def compile_and_read(coeff):
            apps = self._compile(program.format(coeff=coeff))
            out = os.path.dirname(apps)
            files = {
                n: open(os.path.join(out, n), "rb").read()
                for n in sorted(os.listdir(out))
            }
            xmix_requests._entries.cache_clear()
            tags = {n: e.cache_tag for n, e in xmix_requests._entries(apps).items()}
            return files, tags

        first, tags = compile_and_read(1.5)
        again, same_tags = compile_and_read(1.5)
        self.assertEqual(first, again)
        self.assertEqual(tags, same_tags)
        _files, edited = compile_and_read(2.5)
        self.assertNotEqual(edited["a.0"], tags["a.0"])
        self.assertEqual(edited["a.1"], tags["a.1"])
        xmix_requests._entries.cache_clear()


if __name__ == "__main__":
    unittest.main()
