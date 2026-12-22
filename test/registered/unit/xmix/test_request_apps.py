import json
import os
import tempfile
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.xmix import requests as xmix_requests
from sglang.srt.xmix.requests import (
    NO_APPS,
    RequestApps,
    build_token_mask,
    resolve_request_apps,
    validate_request_apps,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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
            validate_request_apps(["a", "nope"])

    def test_a_new_vector_under_the_same_name_gets_a_new_cache_key(self):
        """Cached KV written by an app must not be reused after its vector changes,
        including from a cache tier that outlives the server."""
        before = resolve_request_apps(["a"]).cache_key
        torch.save(torch.full((4,), 7.0), os.path.join(self.dir.name, "a.pt"))
        xmix_requests._entries.cache_clear()
        self.assertNotEqual(resolve_request_apps(["a"]).cache_key, before)


if __name__ == "__main__":
    unittest.main()
