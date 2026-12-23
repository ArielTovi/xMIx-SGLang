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
        position, a missing input, a condition the bridge does not define, or a
        gate wired to a buffer the steering class never reads."""
        adder = (
            "self.a = SteeringVectorAdder(r=lib, scales=s, vec_indices=i, n_vecs_per_token=n)\n"
            'm.write(self.a.run).layer([1]).submodule("mlp.post")\n'
        )
        steer = 'm.write(SteeringVector(lib).run).layers([3]).submodule("mlp.post")'
        flags = "torch.ones(16, dtype=torch.int32)"
        dot = (
            "SteeringVectorDotSubtractNormalized(steering_vector={r}, vec_indices={vi})"
        )
        write = 'm.write(self.x.run).layer([3]).submodule("mlp.post")'
        cos = "self.c = CondProjCosSim(condition_projector=torch.ones({p}), threshold=t)\n"
        cases = [
            (
                f"vi = {flags}; vi[4] = 0\n"
                f"self.x = {dot.format(r='lib[0]', vi='vi')}\n{write}\n",
                "vec_indices row 4 differs",
            ),
            (
                f"self.x = {dot.format(r='lib[0]', vi=flags + ' * 0')}\n{write}\n",
                "all zero and there is no condition: never writes",
            ),
            (
                f"self.x = {dot.format(r='lib[0] * 0', vi=flags)}\n{write}\n",
                "steering_vector is zero",
            ),
            (
                f"self.x = SteeringLinear(W=torch.ones({HIDDEN}, 3), b=lib[0], "
                f"vec_indices={flags})\n{write}\n",
                "SteeringLinear needs W",
            ),
            (
                cos.format(p=f"{HIDDEN}, 3")
                + f"self.x = {dot.format(r='lib[0]', vi=flags)}\n"
                + write
                + '.cond(self.c.gates("vec_indices").layer([1]).submodule("mlp.post"))\n',
                "condition_projector must be",
            ),
            (
                cos.format(p=f"{HIDDEN}, {HIDDEN}")
                + f"self.x = {dot.format(r='lib[0]', vi=flags)}\n"
                + write
                + '.cond(self.c.gates("input_map").layer([1]).submodule("mlp.post"))\n',
                "gated by its 'vec_indices' buffer, not 'input_map'",
            ),
            (
                cos.format(p=f"{HIDDEN}, {HIDDEN}")
                + "self.x = SteeringVectorScaledAdder(r=lib[0], coeff=2.0)\n"
                + write
                + '.cond(self.c.gates("input_map").layer([1]).submodule("mlp.post"))\n',
                "has no gate buffer",
            ),
            (
                cos.format(p=f"{HIDDEN}, {HIDDEN}")
                + f"self.x = {dot.format(r='lib[0]', vi=flags)}\n"
                + write
                + '.cond(self.c.gates("vec_indices", via="f").layer([1])'
                '.submodule("mlp.post"))\n',
                "via=",
            ),
            (
                cos.format(p=f"{HIDDEN}, {HIDDEN}")
                + f"self.x = {dot.format(r='lib[0]', vi=flags)}\n"
                + write
                + '.cond(self.c.gates("vec_indices").layer([1, 2])'
                '.submodule("mlp.post"))\n',
                "one layer",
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

    def test_keys_follow_each_condition_source(self):
        """A write's gate decides which rows' KV it changes, so a new projector
        or token set must split that write's cache key, and no other app's."""
        program = (
            "self.c = CondProjCosSim(condition_projector=p, threshold=0.25)\n"
            "self.e = EOLTokenDetector(eol_token_ids=ids, vocab_size=32)\n"
            "self.x = SteeringVectorDotSubtractNormalized(steering_vector=lib[0], "
            "vec_indices=torch.zeros(16, dtype=torch.int32))\n"
            'm.write(self.x.run).layer([3]).submodule("mlp.post")'
            '.cond(self.c.gates("vec_indices").layer([1]).submodule("mlp.post"))\n'
            'm.write(SteeringVector(lib).run).layers([3]).submodule("mlp.post")'
            '.cond(self.e.gates("input_map").layer("model"))\n'
            'm.write(SteeringVector(lib).run).layers([4]).submodule("mlp.post")\n'
        )

        def tags(projector_seed, ids):
            self.defines["p"] = torch.randn(
                HIDDEN, HIDDEN, generator=torch.Generator().manual_seed(projector_seed)
            )
            self.defines["ids"] = ids
            apps = self._compile(program)
            xmix_requests._entries.cache_clear()
            out = {n: e.cache_tag for n, e in xmix_requests._entries(apps).items()}
            xmix_requests._entries.cache_clear()
            return out

        base = tags(0, [3, 9])
        self.assertIsNone(base["a.0.cond"])  # a read: no cache tag
        new_projector = tags(1, [3, 9])
        self.assertNotEqual(new_projector["a.0"], base["a.0"])
        self.assertEqual(
            (new_projector["a.1"], new_projector["a.2"]), (base["a.1"], base["a.2"])
        )
        new_ids = tags(0, [3, 10])
        self.assertNotEqual(new_ids["a.1"], base["a.1"])
        self.assertEqual((new_ids["a.0"], new_ids["a.2"]), (base["a.0"], base["a.2"]))


if __name__ == "__main__":
    unittest.main()
