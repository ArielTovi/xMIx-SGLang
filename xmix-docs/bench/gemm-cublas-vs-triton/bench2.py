"""Better Triton variants for the same hook: (C) GEMV-style without tl.dot, (D) tl.dot with tile sweep."""
import torch, triton, triton.language as tl
from bench import K, BIT, run_a, graph_time, fused_kernel

@triton.jit
def gemv_kernel(x, w, b, mask, out, M, N, K: tl.constexpr, BIT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0); pn = tl.program_id(1)
    if ((tl.load(mask + r) >> BIT) & 1) == 0:
        return
    rn = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        xv = tl.load(x + r * K + rk, mask=rk < K, other=0.0).to(tl.float32)
        wv = tl.load(w + rn[:, None] * K + rk[None, :], mask=(rn[:, None] < N) & (rk[None, :] < K), other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    acc += tl.load(b + rn, mask=rn < N, other=0.0).to(tl.float32)
    tl.store(out + r * N + rn, tl.sigmoid(acc).to(tl.float16), mask=rn < N)

def run_c(x, w, b, mask, out, BN):
    M, N = x.shape[0], w.shape[0]
    gemv_kernel[(M, triton.cdiv(N, BN))](x, w, b, mask, out, M, N, K=K, BIT=BIT, BN=BN, BK=128, num_warps=4)

def run_d(x, w, b, mask, out, bm, bn, bk, nw):
    M, N = x.shape[0], w.shape[0]
    fused_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](x, w, b, mask, out, M, N, K=K, BIT=BIT, BM=bm, BN=bn, BK=bk, num_warps=nw)

torch.manual_seed(0)
dev = "cuda"
print(f"{'N':>4} {'M':>5} | {'A cuBLAS':>9} | {'C gemv best':>12} | {'D tl.dot best':>13} (tile)")
for N in (2, 256, 896):
    w = (torch.randn(N, K, device=dev) / K ** 0.5).half(); b = torch.randn(N, device=dev).half()
    for M in (1, 8, 64, 512, 2048):
        x = torch.randn(M, K, device=dev).half()
        buf = torch.empty(M, N, device=dev, dtype=torch.half)
        oa = torch.zeros(M, N, device=dev, dtype=torch.half); oc = oa.clone(); od = oa.clone()
        mask = torch.full((M,), 1 << BIT, device=dev, dtype=torch.int64)
        run_a(x, w, b, mask, buf, oa)
        ta = graph_time(lambda: run_a(x, w, b, mask, buf, oa), reps=10, iters=20)
        bc = None
        if M <= 512:
            for BN in (4, 16, 64):
                if BN > max(4, triton.next_power_of_2(N)): continue
                run_c(x, w, b, mask, oc, BN); torch.cuda.synchronize()
                assert (oa.float() - oc.float()).abs().max().item() < 5e-3
                t = graph_time(lambda: run_c(x, w, b, mask, oc, BN), reps=10, iters=20)
                bc = min(bc or 1e9, t)
        bd, bdt = None, None
        if M >= 64:
            for bm in (16, 32, 64):
                for bn in (16, 32, 64):
                    if bn > max(16, triton.next_power_of_2(N)): continue
                    for bk in (16, 32):
                        for nw in (2, 4):
                            try:
                                run_d(x, w, b, mask, od, bm, bn, bk, nw); torch.cuda.synchronize()
                            except Exception as e:
                                continue
                            t = graph_time(lambda: run_d(x, w, b, mask, od, bm, bn, bk, nw), reps=5, iters=10)
                            if bd is None or t < bd: bd, bdt = t, (bm, bn, bk, nw)
        cs = f"{bc:>10.1f}us" if bc else f"{'-':>12}"
        ds = f"{bd:>11.1f}us {bdt}" if bd else f"{'-':>13}"
        print(f"{N:>4} {M:>5} | {ta:>7.1f}us | {cs} | {ds}", flush=True)
