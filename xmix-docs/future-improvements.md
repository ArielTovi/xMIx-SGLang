# SGLang-xMIx: possible future improvements

> **Outdated reference.** Written against the old `~/xMIx`, which the xMIx
> author says is outdated; see [README.md](README.md). Re-check each item
> against `~/xMIx_v2` before using it on `hooks_v2`.

Ideas we chose to postpone. For now we follow the xMIx design: matrix multiplies
go through `torch.mm` (cuBLAS), and the per-token parts are Triton kernels.
Come back to this list once the basic version works.

Each entry has what it improves, the evidence so far, and what it costs.

Design page with the full analysis (private artifact):
https://claude.ai/artifact/NNjCR3dJYiM3oiByigBCdm

---

## 1. Hybrid GEMM: fused Triton for decode, cuBLAS for prefill

**Improves:** decode latency. An app no request uses becomes nearly free in decode.

**Evidence** (2026-12-22, GPU 2, Quadro GV100, torch 2.14.1, Triton 3.8, inside
CUDA graphs, fp16, input width K = 896). The hook computes `sigmoid(x @ W^T + b)`
on masked rows. Scripts: `bench/gemm-cublas-vs-triton/bench.py` (first
version) and `bench2.py` (decode-style Triton kernel plus a tile sweep). Run
them with `CUDA_VISIBLE_DEVICES=2 ~/venvs/sglang-volta/bin/python bench2.py`
from that folder.

| N (output width), M (rows) | cuBLAS + Triton epilogue | best Triton |
|---|---|---|
| 896, 1    | 8.4 µs  | 4.8 µs (GEMV-style, no `tl.dot`) |
| 896, 8    | 9.7 µs  | 8.3 µs |
| 896, 64   | 12.3 µs | 50 µs |
| 896, 512  | 26 µs   | 172 µs |
| 896, 2048 | 68 µs   | 620 µs |
| 256, 2048 | 30 µs   | 208 µs |
| 2, 2048   | 19 µs   | 39 µs |
| any, mask all off | 5–62 µs (full cost) | 1.3–3 µs (early exit) |

Triton 3.8 emits no tensor-core code for `tl.dot` on sm70
(~/sglang-volta-compat/README.md). On Ampere and newer this gap should mostly
close, so measure again on that hardware.

**How:** choose the path per captured graph, by its token count (crossover
between 8 and 64 rows; measure more finely). No runtime dispatch cost.

**Cost:** two code paths per matrix-multiply app, plus tests that compare them.

## 2. Skip unused apps in prefill / cuBLAS paths

cuBLAS cannot skip rows. With the xMIx design, an app with a matrix multiply
costs its full time on every step, even when no request in the batch uses it.
Measured (mask all off, bench.py): 5–9 µs per layer at decode batch sizes
(1–8 rows), so about 120–220 µs per decode step for one such app on all 24
layers of Qwen2.5-0.5B, out of a 5.35 ms step (2–4%). A pure-Triton hook exits
early at about 1.3 µs per layer in a standalone benchmark.

Measured inside the server (step 2, check E): the Triton add-vector kernel that
exits at its mask load takes 2.2 µs in the decode graph. Two all-layer apps that
no request uses add 48 such kernels and 115 µs per decode step (5.36 to 5.47 ms,
2.2%). The same skip options apply to Triton hooks too.

Step 3, check C: four all-layer apps, one per slot, unused, add 96 kernels
(2.1 µs each) and 247 µs per decode step (5.36 to 5.60 ms, 4.6%). The cost
grows with apps x layers, so a few more idle apps pass 5%.

Step 3b, check D: a `linear_probe` layer is 4 kernels in the decode graph
(cuBLAS `dot_kernel` + `reduce_1Block_kernel` at batch 1, a bias add, a
sigmoid), about 17 µs per layer. Two probe apps on 27 layers plus one idle
add-vector app on 24 cost 9.7% of an unused decode step. A probe never needs
to run when no request in the batch reads it, so skipping it saves the whole
cost, not just a launch. Fusing bias and sigmoid into one Triton epilogue
would also cut 2 of the 4 kernels.

Step 4b, check G: `linear` (SteeringLinear) and `cos_sim` (CondProjCosSim)
are GEMMs too, so they run on every step like a probe: 4 kernels each in the
decode graph (cuBLAS GEMV, split-K reduce or a copy, an add or `tanh`, then
the Triton copy or score). `project_out` is one Triton kernel that returns
early for rows that are off.

Options:
- CUDA graph node enable/disable (`cudaGraphNodeSetEnabled`, driver API
  `cuGraphNodeSetEnabled`). Needs SGLang graphs kept with `keep_graph`, and a
  CPU update per step. xMIx has this code in `vllm/compilation/cuda_graph.py`,
  but it is disabled.
- Conditional graph nodes. xMIx `set_cond.cu` uses `cudaGraphSetConditional`,
  driven by an "any row on for this app" flag computed on the GPU.
- One launch per slot instead of one per app: a kernel that applies every
  add-vector app at a slot in one pass over the rows. It does not skip work,
  but it cuts the fixed launch cost when several apps share a slot.

## 3. Prefix cache: keep read results instead of skipping the match (P2)

Plan for now: a request whose read app needs every prompt token skips
`match_prefix` (it computes everything, but still inserts into the cache).

Later: store read outputs beside radix nodes, as the paper's FlashInspect does
for attention scores, so a cache hit still returns full results.

## 4. Conditional-app state on radix nodes (P3)

Step 3c's conditions (a probe value against a threshold, as xMIx's
`biggerThan`) keep no state across tokens, so conditional writes use prefix
hits as they are. This section is only for a future condition that builds up
over tokens.

Checkpoint per-request condition state on radix nodes, the same way SGLang
checkpoints Mamba recurrent state (hybrid-cache checkpoints). Then such
conditional apps can use prefix hits.

Step 4b ported xMIx's other two condition kinds, `CondProjCosSim` (a
cosine score against a threshold) and `EOLTokenDetector` (the row's input
token id is in a set). Both are a function of one token, so they need none of
this either.

## 5. Smaller cache key (P15)

A write after `store_kvcache` in the last layer changes no cached KV, so it
could be left out of `extra_key`. This keeps more cache sharing.

## 6. Hook placement inside fused kernels

On GV100 every slot falls between two kernels. On newer GPUs and under tensor
parallelism, SGLang fuses some of them:
- `fused_add_rmsnorm` hides S1/S6;
- all-reduce + add + norm fusion hides S5/S9;
- dual GEMM and SiLU + fp4-quant hide S8;
- RoPE fused with the KV store hides S3.

First version: turn the fusion off while a slot is used.
Later: Triton variants of those kernels with the hook fused in.

## 7. More hook locations

From paper Table 3, not in the first version:
- `post_qkv` (q, k, v before RoPE);
- attention scores (FlashInspect: a FlashAttention variant that exports the
  scores);
- router logits (MoE).

Model-level slots: `embed.post`, `logits`.

## 8. Features refused at first

- PD disaggregation: send app ids and versions with the request, and check them
  on both servers (P10).
- Speculative decoding, overlap scheduling, DP attention (P16).
- Step 2 also refuses pipeline parallelism, two-batch overlap and diffusion
  LLMs (`srt/xmix/install.py`), and only `/generate` takes `xmix_apps` (not
  the OpenAI-compatible routes, gRPC or the Rust server).
- Cache backends that drop `extra_key` (FlexKV, LMCache) (P9).
- Step 3b: read apps with `stream: true`. Values are attached when the
  request finishes; a stream would need them sent per chunk. The refusal
  arrives as an error event inside an HTTP 200 stream, because SGLang sends
  the status before it validates a streamed request.
- Step 3b: a read request skips the prefix lookup (P2). Keeping read values
  beside the radix nodes would let a hit return them (section 3).

## 9. Smaller wins

- Tune the Triton tile sizes properly. The sweep above was short.
- Share scratch buffers across apps and layers. Hooks run one after another, so
  one `[max_tokens × N]` buffer per width is enough.
- Stage token conditions inside the graph. Step 4b computes each
  `token_cond` column outside the graph, before every forward that uses an
  app (7 small eager kernels per set; the eager gap median went from 13 to 20). Check G: with `q4` in use the decode
  step period grew 11.6%, against 6.0% for step 3c's mask alone. A Triton
  kernel captured at the start of the forward, reading the graph's own
  `input_ids`, would remove it from the eager path (xMIx runs its detector
  inside the forward).
- Build the per-token app mask without a pageable host-to-device copy. Today a
  forward where any request uses an app does one pageable H2D copy (the mask,
  built on the CPU) and one D2D copy into the graph's buffer (step 2, check E).
  Options: a pinned staging buffer, or expanding per-request bits on the GPU
  from `extend_seq_lens`.
- Size read buffers to the largest forward, not the KV pool. Each probe app
  keeps `[layers, max_tokens, classes]`, with `max_tokens` the eager runner's
  ceiling (2,030,036 rows here, 97 MB for a 24-layer 1-class probe). The
  largest forward is bounded by the prefill budget (`max_prefill_tokens`
  16384 and chunk size 4096 here), far below the pool; which bound holds in
  every mode needs checking first.
- Batch-invariant GEMMs for reproducible probe values (SGLang deterministic
  mode), if exact repeatability across batch sizes becomes a requirement.
