"""Deliver read-app values to the requests that named the app.

After each forward, the rows of the requests that read are gathered from the
app buffers on the forward stream. The scheduler copies them to the host with
the batch result (the forward-observer path) and hands them back before it
streams; each request stores its own rows by token position, and a finished
request gets them as ``meta_info["xmix_read:<app>"]``, ``[layer][token][class]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Sequence

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.auxiliary_output import CommittedTokens
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

READ_KEY_PREFIX = "xmix_read:"


def is_read_key(key: str) -> bool:
    return key.startswith(READ_KEY_PREFIX)


class _Route(msgspec.Struct, frozen=True):
    """``n`` rows of ``req`` for ``app``: gathered columns from ``col``, tokens from ``pos``."""

    req: Req
    app: str
    col: int
    n: int
    pos: int


class XmixReadsObserver:
    """``ModelRunner.forward_observer`` for read apps."""

    def __init__(self, buffers: dict[str, torch.Tensor]):
        # Per read app, its [layers, max_tokens, classes] buffer.
        self._buffers = buffers

    def after_forward(
        self,
        batch: ScheduleBatch,
        forward_batch: ForwardBatch,
        logits_output: LogitsProcessorOutput,
        *,
        can_run_graph: bool,
    ) -> Optional[_DeviceReads]:
        if not any(req.xmix.reads for req in batch.reqs):
            return None
        spans = _token_spans(forward_batch, num_reqs=len(batch.reqs))
        rows: dict[str, list[int]] = {}
        routes = []
        for req, (row, n, pos) in zip(batch.reqs, spans, strict=True):
            for app in req.xmix.reads:
                app_rows = rows.setdefault(app, [])
                routes.append(_Route(req=req, app=app, col=len(app_rows), n=n, pos=pos))
                app_rows.extend(range(row, row + n))
        # index_select copies, so a later graph replay cannot overwrite the values.
        values = {
            app: self._buffers[app].index_select(1, _to_device(r, self._buffers[app]))
            for app, r in rows.items()
        }
        return _DeviceReads(values=values, routes=tuple(routes))


def _token_spans(
    forward_batch: ForwardBatch, *, num_reqs: int
) -> list[tuple[int, int, int]]:
    """Per request in batch order: (first row, row count, position of the first row)."""
    mode = forward_batch.forward_mode
    if mode.is_decode():
        # seq_lens counts the token this forward runs.
        positions = [int(s) - 1 for s in forward_batch.seq_lens_cpu.tolist()]
        counts = [1] * num_reqs
    elif mode.is_extend() and not mode.is_target_verify():
        positions = list(forward_batch.extend_prefix_lens_cpu)
        counts = list(forward_batch.extend_seq_lens_cpu)
    else:
        raise NotImplementedError(f"xMIx read apps do not support {mode}")
    if len(counts) != num_reqs or len(positions) != num_reqs:
        raise RuntimeError(f"{len(counts)} token spans for {num_reqs} requests")
    spans, row = [], 0
    for n, pos in zip(counts, positions):
        spans.append((row, n, pos))
        row += n
    return spans


def _to_device(rows: list[int], like: torch.Tensor) -> torch.Tensor:
    index = torch.tensor(rows, dtype=torch.int64, pin_memory=like.is_cuda)
    return index.to(like.device, non_blocking=True)


class _DeviceReads(msgspec.Struct, frozen=True):
    # Per app, [layers, rows of the requests that named it, classes].
    values: dict[str, torch.Tensor]
    routes: tuple[_Route, ...]

    def copy_to_host(
        self, copy_tensor: Callable[[torch.Tensor], torch.Tensor]
    ) -> _HostReads:
        return _HostReads(
            values={app: copy_tensor(v) for app, v in self.values.items()},
            routes=self.routes,
        )


class _HostReads(msgspec.Struct, frozen=True):
    values: dict[str, torch.Tensor]
    routes: tuple[_Route, ...]

    def consume(
        self, batch: ScheduleBatch, commits: Sequence[Optional[CommittedTokens]]
    ) -> None:
        values = {app: v.tolist() for app, v in self.values.items()}
        for route in self.routes:
            if _attached(route.req):
                # An overlapped forward can still run a request that already finished.
                continue
            layers = values[route.app]
            tokens = [
                [layer[c] for layer in layers]
                for c in range(route.col, route.col + route.n)
            ]
            stored = route.req.xmix_read_rows[route.app]
            if route.pos > len(stored):
                raise RuntimeError(
                    f"xMIx app {route.app!r}: rows from position {route.pos}, "
                    f"but request {route.req.rid} has only {len(stored)}"
                )
            # A retracted request runs its tokens again from position 0.
            del stored[route.pos :]
            stored.extend(tokens)
        for req in {id(r.req): r.req for r in self.routes}.values():
            if req.finished() and not _attached(req):
                _attach(req)


def _attached(req: Req) -> bool:
    info = req.customized_info
    return info is not None and READ_KEY_PREFIX + req.xmix.reads[0] in info


def _attach(req: Req) -> None:
    visible = req.finished_len if req.finished_len is not None else len(req.output_ids)
    # The last generated token is never run, so it has no read values.
    num_tokens = len(req.origin_input_ids) + visible - 1
    if req.customized_info is None:
        req.customized_info = {}
    for app in req.xmix.reads:
        tokens = req.xmix_read_rows[app][:num_tokens]
        num_layers = len(tokens[0]) if tokens else 0
        req.customized_info[READ_KEY_PREFIX + app] = [
            [token[layer] for token in tokens] for layer in range(num_layers)
        ]
