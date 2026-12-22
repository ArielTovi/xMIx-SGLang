"""cuBLAS (torch.mm) + Triton epilogue  vs  one fused Triton GEMM, inside CUDA graphs.

Scenario: a hook computes y = act(x @ W^T + b) for rows whose mask bit is on
(a probe, or the projection step of SteeringLinear / CondProjCosSim).
  A: torch.mm(x, W.T, out=buf) [cuBLAS] + Triton epilogue (bias, sigmoid, mask) -> 2 launches
  B: one Triton kernel: tl.dot GEMM + same epilogue; a row block with no row on
     returns before loading anything                                          -> 1 launch
Qwen2.5-0.5B hidden size K = 896.
"""
import sys
import torch
import triton
import triton.language as tl

K = 896
BIT = 3


@triton.jit
def epilogue_kernel(buf, b, mask, out, M, N, BIT: tl.constexpr, BLOCK_N: tl.constexpr):
    r = tl.program_id(0)
    on = (tl.load(mask + r) >> BIT) & 1
    if on == 0:
        return
    n = tl.arange(0, BLOCK_N)
    ok = n < N
    v = tl.load(buf + r * N + n, mask=ok, other=0.0).to(tl.float32) + tl.load(b + n, mask=ok, other=0.0).to(tl.float32)
    tl.store(out + r * N + n, tl.sigmoid(v).to(tl.float16), mask=ok)


@triton.jit
def fused_kernel(x, w, b, mask, out, M, N, K: tl.constexpr, BIT: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    in_m = rm < M
    bits = (tl.load(mask + rm, mask=in_m, other=0) >> BIT) & 1
    if tl.sum(bits) == 0:
        return
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(x + rm[:, None] * K + rk[None, :], mask=in_m[:, None] & (rk[None, :] < K), other=0.0)
        bt = tl.load(w + rn[None, :] * K + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < K), other=0.0)
        acc += tl.dot(a, bt)
    acc += tl.load(b + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    y = tl.sigmoid(acc).to(tl.float16)
    keep = in_m[:, None] & (rn[None, :] < N) & (bits[:, None] == 1)
    tl.store(out + rm[:, None] * N + rn[None, :], y, mask=keep)


def run_a(x, w, b, mask, buf, out):
    M, N = x.shape[0], w.shape[0]
    torch.mm(x, w.T, out=buf)
    epilogue_kernel[(M,)](buf, b, mask, out, M, N, BIT=BIT, BLOCK_N=triton.next_power_of_2(N))


def cfg(M, N):
    bm = 16 if M <= 16 else (32 if M <= 64 else 64)
    bn = 16 if N <= 16 else 64
    return bm, bn, 64


def run_b(x, w, b, mask, out):
    M, N = x.shape[0], w.shape[0]
    bm, bn, bk = cfg(M, N)
    fused_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
        x, w, b, mask, out, M, N, K=K, BIT=BIT, BM=bm, BN=bn, BK=bk, num_warps=4)


def graph_time(fn, reps=20, iters=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(5):
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000 / (iters * reps))
    return min(ts)


def main():
    torch.manual_seed(0)
    dev = "cuda"
    print(f"GPU {torch.cuda.get_device_name()}  torch {torch.__version__}  triton {triton.__version__}")
    print(f"{'N':>4} {'M':>5} | {'A cuBLAS+epi':>12} {'B Triton':>9} {'B/A':>5} | {'A, mask off':>11} {'B, mask off':>11} | max|A-B|")
    rows = []
    for N in (2, 256, 896):
        w = (torch.randn(N, K, device=dev) / K ** 0.5).half()
        b = torch.randn(N, device=dev).half()
        for M in (1, 8, 64, 512, 2048):
            x = torch.randn(M, K, device=dev).half()
            buf = torch.empty(M, N, device=dev, dtype=torch.half)
            outa = torch.zeros(M, N, device=dev, dtype=torch.half)
            outb = torch.zeros(M, N, device=dev, dtype=torch.half)
            on = torch.full((M,), 1 << BIT, device=dev, dtype=torch.int64)
            off = torch.zeros(M, device=dev, dtype=torch.int64)
            mask = on.clone()
            run_a(x, w, b, mask, buf, outa)
            run_b(x, w, b, mask, outb)
            torch.cuda.synchronize()
            err = (outa.float() - outb.float()).abs().max().item()
            ta = graph_time(lambda: run_a(x, w, b, mask, buf, outa))
            tb = graph_time(lambda: run_b(x, w, b, mask, outb))
            mask.copy_(off)
            ta0 = graph_time(lambda: run_a(x, w, b, mask, buf, outa))
            tb0 = graph_time(lambda: run_b(x, w, b, mask, outb))
            rows.append((N, M, ta, tb, ta0, tb0, err))
            print(f"{N:>4} {M:>5} | {ta:>10.1f}us {tb:>7.1f}us {tb/ta:>5.1f} | {ta0:>9.1f}us {tb0:>9.1f}us | {err:.1e}", flush=True)


if __name__ == "__main__":
    main()
