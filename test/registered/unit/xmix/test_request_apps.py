import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.xmix import install as xmix_install
from sglang.srt.xmix import requests as xmix_requests
from sglang.srt.xmix.config import (
    AddVectorSpec,
    CondSpec,
    LinearProbeSpec,
    XmixAppsConfig,
    load_xmix_apps,
)
from sglang.srt.xmix.reads import XmixReadsObserver, is_read_key
from sglang.srt.xmix.requests import (
    NO_APPS,
    RequestApps,
    build_token_mask,
    resolve_request_apps,
    validate_request_apps,
)
from sglang.srt.xmix.slots import XmixLayerSlots, XmixTokenMask
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _req(mask):
    return SimpleNamespace(xmix=RequestApps(mask=mask, cache_key=None))


class TestTokenMask(CustomTestCase):
    def test_rows_follow_the_batch_token_order(self):
        """Hook kernels index the mask by hidden-state row, so each request's
        bits must cover exactly its own tokens: extend_seq_lens in extend and
        mixed batches, one row per request in decode."""
        reqs = [_req(0b01), _req(0), _req(0b10)]
        cpu = torch.device("cpu")
        for mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
            mask = build_token_mask(
                reqs=reqs, forward_mode=mode, extend_seq_lens=[3, 1, 2], device=cpu
            )
            self.assertEqual(mask.tolist(), [1, 1, 1, 0, 2, 2])
        mask = build_token_mask(
            reqs=reqs, forward_mode=ForwardMode.DECODE, extend_seq_lens=None, device=cpu
        )
        self.assertEqual(mask.tolist(), [1, 0, 2])
        self.assertIsNone(
            build_token_mask(
                reqs=[_req(0), _req(0)],
                forward_mode=ForwardMode.DECODE,
                extend_seq_lens=None,
                device=cpu,
            )
        )


class TestTokenSets(CustomTestCase):
    def test_a_token_set_column_follows_the_input_ids(self):
        """xMIx's EOLTokenDetector marks a row by its own input token; ids outside
        the table (negative, past the largest id) are not in the set, and rows
        past the forward are zero so a padded graph replay cannot read stale ones."""
        mask = XmixTokenMask()
        mask.allocate(max_num_tokens=8, device=torch.device("cpu"))
        values = mask.add_token_set(torch.tensor([5, 2, 5]))

        def stage(ids):
            ids = torch.tensor(ids)
            mask.stage(
                SimpleNamespace(
                    xmix_mask=torch.ones(len(ids), dtype=torch.int64), input_ids=ids
                )
            )
            return values.tolist()

        self.assertEqual(stage([2, 3, 5, -1, 6, 70]), [1, 0, 1, 0, 0, 0, 0, 0])
        self.assertEqual(stage([5]), [1, 0, 0, 0, 0, 0, 0, 0])

    def test_token_ids_must_be_integer_ids(self):
        mask = XmixTokenMask()
        mask.allocate(max_num_tokens=8, device=torch.device("cpu"))
        for bad in (
            torch.ones(3),
            torch.ones(2, 2, dtype=torch.long),
            torch.tensor([-1]),
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    mask.add_token_set(bad)


class TestResolveRequestApps(CustomTestCase):
    def setUp(self):
        super().setUp()
        self._saved = get_context()._server_args
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        apps = []
        for i, name in enumerate(("a", "b", "c")):
            path = os.path.join(self.dir.name, f"{name}.pt")
            torch.save(torch.full((4,), float(i)), path)
            apps.append(
                {
                    "name": name,
                    "op": "add_vector",
                    "slot": "mlp.post",
                    "layers": "all",
                    "vector": path,
                }
            )
        probe = os.path.join(self.dir.name, "p.pt")
        torch.save(torch.ones(1, 4), probe)
        apps.append(
            {
                "name": "p",
                "op": "linear_probe",
                "slot": "mlp.post",
                "layers": "all",
                "weights": probe,
                "bias": probe,
            }
        )
        self.config = os.path.join(self.dir.name, "apps.json")
        with open(self.config, "w") as f:
            json.dump({"apps": apps}, f)
        override = get_context().override_server_args(xmix_apps=self.config)
        override.install()
        self.addCleanup(override.restore)
        xmix_requests._entries.cache_clear()
        self.addCleanup(xmix_requests._entries.cache_clear)

    def tearDown(self):
        if self._saved is not None:
            get_context().set_server_args(self._saved)
        super().tearDown()

    def test_bits_follow_the_file_and_the_key_names_the_app_set(self):
        """Bit i is the i-th app in the file (the installer uses the same order),
        and one app set gives one cache key whatever order the request lists it in."""
        ab, ba = resolve_request_apps(["a", "b"]), resolve_request_apps(["b", "a", "b"])
        self.assertEqual(ab, ba)
        self.assertEqual(ab.mask, 0b011)
        self.assertEqual(resolve_request_apps(["c"]).mask, 0b100)
        self.assertNotEqual(resolve_request_apps(["a"]).cache_key, ab.cache_key)
        self.assertEqual(resolve_request_apps([]), NO_APPS)
        self.assertEqual(resolve_request_apps(None), NO_APPS)
        with self.assertRaisesRegex(ValueError, "nope"):
            validate_request_apps(["a", "nope"], stream=False)

    def test_read_apps_stay_out_of_the_mask_and_the_cache_key(self):
        """A read leaves the KV unchanged, so it must not split the prefix cache
        or set a mask bit; the request still learns which values to collect."""
        a, ap = resolve_request_apps(["a"]), resolve_request_apps(["p", "a"])
        self.assertEqual((ap.mask, ap.cache_key), (a.mask, a.cache_key))
        self.assertEqual(ap.reads, ("p",))
        self.assertEqual(a.reads, ())
        p = resolve_request_apps(["p"])
        self.assertEqual((p.mask, p.cache_key, p.reads), (0, None, ("p",)))
        # Read values arrive when the request finishes, which a stream never waits for.
        with self.assertRaisesRegex(ValueError, "streaming"):
            validate_request_apps(["a", "p"], stream=True)
        validate_request_apps(["a"], stream=True)

    def test_a_new_vector_under_the_same_name_gets_a_new_cache_key(self):
        """Cached KV written by an app must not be reused after its vector changes,
        including from a cache tier that outlives the server."""
        before = resolve_request_apps(["a"]).cache_key
        torch.save(torch.full((4,), 7.0), os.path.join(self.dir.name, "a.pt"))
        xmix_requests._entries.cache_clear()
        self.assertNotEqual(resolve_request_apps(["a"]).cache_key, before)

    def _rewrite(self, **cond_app):
        with open(self.config) as f:
            apps = [app for app in json.load(f)["apps"] if app["name"] != "ca"]
        apps.append(
            {
                "name": "ca",
                "op": "add_vector",
                "slot": "mlp.post",
                "layers": "all",
                "vector": os.path.join(self.dir.name, "a.pt"),
                **cond_app,
            }
        )
        with open(self.config, "w") as f:
            json.dump({"apps": apps}, f)
        xmix_requests._entries.cache_clear()
        return resolve_request_apps(["ca"]).cache_key

    def test_a_conditional_write_is_keyed_by_its_condition_and_probe(self):
        """The condition decides which rows' KV the write changes, so a changed
        threshold or probe must not reuse KV cached under the old one."""
        cond = {"probe": "p", "layer": 1, "compare": "bigger_than", "threshold": 0.5}
        plain = self._rewrite()
        gated = self._rewrite(cond=cond)
        self.assertNotEqual(gated, plain)
        self.assertNotEqual(self._rewrite(cond={**cond, "threshold": 0.6}), gated)
        self.assertEqual(self._rewrite(cond=cond), gated)
        torch.save(torch.full((1, 4), 2.0), os.path.join(self.dir.name, "p.pt"))
        self.assertNotEqual(self._rewrite(cond=cond), gated)

    def test_a_write_takes_one_condition(self):
        cond = {"probe": "p", "layer": 1, "compare": "bigger_than", "threshold": 0.5}
        with open(self.config) as f:
            apps = json.load(f)["apps"]
        apps[0]["cond"] = cond
        apps[0]["token_cond"] = {"token_ids": apps[0]["vector"]}
        with open(self.config, "w") as f:
            json.dump({"apps": apps}, f)
        with self.assertRaisesRegex(ValueError, "not both"):
            load_xmix_apps(self.config)

    def test_a_condition_must_name_a_probe_and_a_finite_threshold(self):
        cond = {"probe": "p", "layer": 1, "compare": "bigger_than", "threshold": 0.5}
        for bad, error in (
            ({"probe": "nope"}, "unknown app 'nope'"),
            ({"probe": "b"}, "'b' is not a linear_probe or cos_sim"),
            # msgspec refuses a non-finite number while decoding.
            ({"threshold": 1e400}, "out of range"),
        ):
            with self.subTest(bad=bad):
                with open(self.config) as f:
                    apps = json.load(f)["apps"]
                apps[0]["cond"] = {**cond, **bad}
                with open(self.config, "w") as f:
                    # json writes 1e400 as Infinity, which is not JSON.
                    f.write(json.dumps({"apps": apps}).replace("Infinity", "1e400"))
                with self.assertRaisesRegex(ValueError, error):
                    load_xmix_apps(self.config)


class TestConditionPlacement(CustomTestCase):
    def test_the_probe_must_run_no_later_than_the_first_gated_write(self):
        """The gate is read in the same forward, so a probe that runs after the
        write would gate it with the previous forward's rows. The same slot is
        fine because reads run first there."""
        probe = LinearProbeSpec(
            name="p", slot="attention.post", layers=[2, 14], weights="w", bias="b"
        )
        cond = CondSpec(
            probe="p", layer=14, cls=1, compare="smaller_than", threshold=0.3
        )
        buffer = torch.arange(2 * 5 * 3, dtype=torch.float16).reshape(2, 5, 3)
        for slot, first, ok in (
            ("attention.post", 14, True),
            ("norm.pre_mlp", 14, True),
            ("norm.pre_attn", 14, False),
            ("mlp.post", 13, False),
        ):
            with self.subTest(slot=slot, first=first):
                write = AddVectorSpec(
                    name="w", slot=slot, layers=[first, 20], vector="v", cond=cond
                )
                kw = dict(
                    spec=write,
                    config=XmixAppsConfig(apps=[write, probe]),
                    layers={"w": [first, 20], "p": [2, 14]},
                    buffers={"p": buffer},
                )
                if not ok:
                    with self.assertRaisesRegex(ValueError, "must run before"):
                        xmix_install._gate(**kw)
                    continue
                gate = xmix_install._gate(**kw)
                self.assertTrue(torch.equal(gate.values, buffer[1, :, 1]))
                self.assertEqual(gate.compare, "smaller_than")


class _Req(SimpleNamespace):
    def finished(self):
        return self.done


def _reading_req(rid, reads, prompt_len, output_len, done=False):
    return _Req(
        rid=rid,
        xmix=RequestApps(mask=0, cache_key=None, reads=reads),
        xmix_read_rows={name: [] for name in reads},
        customized_info=None,
        origin_input_ids=[0] * prompt_len,
        output_ids=[0] * output_len,
        finished_len=None,
        done=done,
    )


def _run(observer, reqs, forward_batch):
    # The scheduler's copy is a host copy here: the buffers are already on the CPU.
    device = observer.after_forward(
        SimpleNamespace(reqs=reqs), forward_batch, None, can_run_graph=False
    )
    if device is not None:
        device.copy_to_host(lambda t: t.clone()).consume(None, [None] * len(reqs))
    return device


class TestReadRouting(CustomTestCase):
    def setUp(self):
        super().setUp()
        # One app on 2 layers, 1 class; row r of layer l holds 100 * l + r.
        rows = torch.arange(8, dtype=torch.float32)
        self.buffer = torch.stack([rows, 100 + rows])[:, :, None]
        self.observer = XmixReadsObserver({"p": self.buffer})

    def test_each_request_gets_only_its_own_rows_by_position(self):
        """Probes run on every row, so the buffer holds other requests' values:
        a request must get exactly its rows, at its token positions, across
        chunked extends, mixed batches and decode, and only when it asked."""
        a, plain, b = (
            _reading_req("a", ("p",), 5, 0),
            _reading_req("x", (), 2, 0),
            _reading_req("b", ("p",), 2, 0),
        )
        # Chunk 1 of a (positions 0-2), all of plain, all of b.
        _run(
            self.observer,
            [a, plain, b],
            SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                extend_prefix_lens_cpu=[0, 0, 0],
                extend_seq_lens_cpu=[3, 2, 2],
            ),
        )
        # Mixed: chunk 2 of a (positions 3-4) with b decoding position 2.
        b.output_ids = [0]
        _run(
            self.observer,
            [a, b],
            SimpleNamespace(
                forward_mode=ForwardMode.MIXED,
                extend_prefix_lens_cpu=[3, 2],
                extend_seq_lens_cpu=[2, 1],
            ),
        )
        # Decode: seq_lens counts the token being run, at position seq_len - 1.
        a.output_ids, b.output_ids = [0], [0, 0]
        b.done = True
        _run(
            self.observer,
            [a, b],
            SimpleNamespace(
                forward_mode=ForwardMode.DECODE, seq_lens_cpu=torch.tensor([6, 4])
            ),
        )
        self.assertEqual([t[0][0] for t in a.xmix_read_rows["p"]], [0, 1, 2, 0, 1, 0])
        self.assertEqual([t[0][0] for t in b.xmix_read_rows["p"]], [5, 6, 2, 1])
        self.assertIsNone(plain.customized_info)
        self.assertIsNone(a.customized_info)
        # b finished with 2 outputs: 2 + 2 - 1 tokens ran, [layer][token][class].
        self.assertEqual(
            b.customized_info["xmix_read:p"], [[[5], [6], [2]], [[105], [106], [102]]]
        )
        self.assertTrue(is_read_key("xmix_read:p"))

    def test_a_retracted_request_overwrites_its_rows(self):
        """After retraction a request runs its tokens again from position 0;
        its stored values must be replaced, not appended."""
        a = _reading_req("a", ("p",), 3, 0)
        for start in (0, 0):
            _run(
                self.observer,
                [a],
                SimpleNamespace(
                    forward_mode=ForwardMode.EXTEND,
                    extend_prefix_lens_cpu=[start],
                    extend_seq_lens_cpu=[3],
                ),
            )
        self.assertEqual(len(a.xmix_read_rows["p"]), 3)

    def test_batches_without_reads_cost_nothing(self):
        plain = _reading_req("x", (), 2, 0)
        self.assertIsNone(
            _run(self.observer, [plain], SimpleNamespace(forward_mode=None))
        )


class TestSlotOrder(CustomTestCase):
    def test_reads_run_before_writes_in_a_slot(self):
        """A read must see the slot's value before any write at the same slot,
        whatever order the apps file lists them in."""
        slots = XmixLayerSlots(0)
        w1, r1, w2, r2 = (SimpleNamespace(writes=w) for w in (True, False, True, False))
        for hook in (w1, r1, w2, r2):
            slots.add("attention.post", hook)
        self.assertEqual(slots.hooks["attention.post"], [r1, r2, w1, w2])


if __name__ == "__main__":
    unittest.main()
