"""Generate the SGLang-xMIx hook-slot design page (static HTML + inline SVG)."""
from html import escape as E
import os

OUT = os.path.join(os.path.dirname(__file__), "index.html")

# ---------------------------------------------------------------- figure 1
# One decoder layer, top to bottom. ("box", title, sub, residual?) or ("slot", ...)
LAYER = [
    ("box", "residual add", "attn_boundary.prepare · #33 of layer L−1 · 3.7 µs", True),
    ("slot", "S1", "resid.pre", "new", "residual stream entering layer L",
     "TP>1: in prepare, after all-reduce + add", "write → KV of layer L onward"),
    ("box", "input_layernorm", "#1–10 · 41 µs · 10 torch-native kernels", False),
    ("slot", "S2", "norm.pre_attn", "xMIx: post_norm_pre_attn", "normed input to attention",
     "TP: same on every rank, safe", "write → KV of layer L onward"),
    ("box", "qkv_proj", "#11  ·  9.9 µs", False),
    ("box", "RoPE on q, k", "#12  ·  3.2 µs", False),
    ("slot", "S3", "attn.q / k / v", "new", "after RoPE, before the KV write",
     "TP: each rank holds its own heads", "k/v write → this layer's KV; q → L+1 on"),
    ("box", "store_kvcache", "#13  ·  2.5 µs  ·  writes K, V to the pool", "kv"),
    ("box", "attention", "#14–15  ·  18 µs  ·  2 Triton decode kernels", False),
    ("slot", "S4", "attn.heads", "new", "per-head output, before o_proj",
     "TP: each rank holds its own heads", "write → KV of layer L+1 onward"),
    ("box", "o_proj", "#16–17  ·  11 µs  ·  attn_boundary.finish", False),
    ("slot", "S5", "attention.post", "xMIx: attention.post", "o_proj output",
     "TP>1: partial sum; hook after all-reduce", "write → KV of layer L+1 onward"),
    ("box", "residual add", "ffn_boundary.prepare  ·  #18  ·  2.7 µs", True),
    ("slot", "S6", "resid.mid", "new", "residual stream after attention",
     "TP>1: in prepare, after all-reduce + add", "write → KV of layer L+1 onward"),
    ("box", "post_attention_layernorm", "#19–28  ·  33 µs", False),
    ("slot", "S7", "norm.pre_mlp", "xMIx: norm.pre_mlp", "normed input to the MLP",
     "TP: same on every rank, safe", "write → KV of layer L+1 onward"),
    ("box", "gate_up_proj", "#29  ·  35 µs", False),
    ("box", "act_and_mul  (SiLU(gate) · up)", "#30  ·  3.3 µs", False),
    ("slot", "S8", "mlp.act", "new", "4,864 neuron activations",
     "TP: each rank holds its own neurons", "write → KV of layer L+1 onward"),
    ("box", "down_proj", "#31–32  ·  24 µs  ·  ffn_boundary.finish", False),
    ("slot", "S9", "mlp.post", "xMIx: mlp.post", "down_proj output",
     "TP>1: partial sum; hook after all-reduce", "write → KV of layer L+1 onward"),
]


def fig1():
    W = 1100
    RX = 64            # residual lane x
    BX, BW = 112, 330  # kernel boxes
    CX = BX + BW // 2  # flow line
    KX, KW = 470, 120  # KV pool
    PX, PW = 616, 168  # slot pill
    AX = 800           # annotation
    BH, SH, GAP = 44, 78, 16
    y = 70
    parts = []
    out = []
    # top input
    out.append(f'<text x="{CX}" y="28" text-anchor="middle" class="t sm">h from layer L−1 (its MLP output)</text>')
    out.append(f'<line x1="{CX}" y1="36" x2="{CX}" y2="{y-2}" class="ln" marker-end="url(#ah)"/>')
    prev_bottom = None
    kv_y = None
    res_rows = []
    for item in LAYER:
        if item[0] == "box":
            _, title, sub, flag = item
            if prev_bottom is not None:
                y += GAP if parts and parts[-1] == "box" else 0
                if parts and parts[-1] == "box":
                    out.append(f'<line x1="{CX}" y1="{prev_bottom}" x2="{CX}" y2="{y-2}" class="ln" marker-end="url(#ah)"/>')
            out.append(f'<rect x="{BX}" y="{y}" width="{BW}" height="{BH}" rx="3" class="bx"/>')
            out.append(f'<text x="{BX+14}" y="{y+19}" class="t b">{E(title)}</text>')
            out.append(f'<text x="{BX+14}" y="{y+35}" class="t xs mut">{E(sub)}</text>')
            if flag is True:
                res_rows.append(y + BH // 2)
            if flag == "kv":
                kv_y = y
            prev_bottom = y + BH
            y += BH
            parts.append("box")
        else:
            _, sid, name, xm, l1, l2, kv = item
            top = y
            y += SH
            mid = top + SH // 2
            out.append(f'<line x1="{CX}" y1="{top}" x2="{CX}" y2="{y-2}" class="ln" marker-end="url(#ah)"/>')
            out.append(f'<line x1="{CX+7}" y1="{mid}" x2="{PX}" y2="{mid}" class="dash"/>')
            out.append(f'<circle cx="{CX}" cy="{mid}" r="7" class="ydot"/>')
            out.append(f'<rect x="{PX}" y="{mid-15}" width="{PW}" height="30" rx="15" class="pill"/>')
            out.append(f'<text x="{PX+14}" y="{mid+5}" class="t b pt">{sid}</text>')
            out.append(f'<text x="{PX+40}" y="{mid+5}" class="t code sm pt">{E(name)}</text>')
            out.append(f'<text x="{AX}" y="{mid-19}" class="t sm b">{E(xm)}</text>')
            out.append(f'<text x="{AX}" y="{mid-3}" class="t xs">{E(l1)}</text>')
            out.append(f'<text x="{AX}" y="{mid+13}" class="t xs mut">{E(l2)}</text>')
            out.append(f'<text x="{AX}" y="{mid+29}" class="t xs">{E(kv)}</text>')
            prev_bottom = y
            parts.append("slot")
    # bottom output
    out.append(f'<line x1="{CX}" y1="{y}" x2="{CX}" y2="{y+26}" class="ln" marker-end="url(#ah)"/>')
    out.append(f'<text x="{CX}" y="{y+44}" text-anchor="middle" class="t sm">to layer L+1, whose residual add is its S1</text>')
    H = y + 64
    # residual lane
    lane = [f'<line x1="{RX}" y1="40" x2="{RX}" y2="{H-30}" class="res"/>',
            f'<text x="{RX-10}" y="{H//2}" text-anchor="middle" class="t sm b" transform="rotate(-90 {RX-10} {H//2})" dx="0" dy="-14">residual stream (forward_batch.residual_stream)</text>']
    for ry in res_rows:
        lane.append(f'<line x1="{RX}" y1="{ry-6}" x2="{BX-3}" y2="{ry-6}" class="ln" marker-end="url(#ah)"/>')
        lane.append(f'<line x1="{BX}" y1="{ry+6}" x2="{RX+4}" y2="{ry+6}" class="ln" marker-end="url(#ah)"/>')
    # KV pool
    kv = []
    if kv_y is not None:
        kv.append(f'<rect x="{KX}" y="{kv_y-6}" width="{KW}" height="{BH+12}" rx="3" class="kv"/>')
        kv.append(f'<text x="{KX+KW//2}" y="{kv_y+16}" text-anchor="middle" class="t b sm">KV pool</text>')
        kv.append(f'<text x="{KX+KW//2}" y="{kv_y+32}" text-anchor="middle" class="t xs mut">shared via radix cache</text>')
        kv.append(f'<line x1="{BX+BW}" y1="{kv_y+BH//2}" x2="{KX-3}" y2="{kv_y+BH//2}" class="ln" marker-end="url(#ah)"/>')
    # column heads
    heads = [f'<text x="{PX}" y="28" class="t sm b">hook slot (yellow)</text>',
             f'<text x="{AX}" y="28" class="t sm b">origin · what it sees · TP · KV effect</text>']
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="One SGLang Qwen2 decoder layer as a vertical chain of GPU kernels, with nine yellow hook slots between kernels: four that xMIx has today and five new ones.">'
           + DEFS + "".join(lane + out + kv + heads) + "</svg>")
    return svg


DEFS = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M0,0 L10,5 L0,10 z" class="ahp"/></marker></defs>')


# ---------------------------------------------------------------- figure 2
def fig2():
    W, H = 1080, 470
    o = [DEFS]
    # buffers on top
    o.append('<rect x="250" y="20" width="360" height="58" rx="3" class="plane"/>')
    o.append('<text x="266" y="44" class="t b sm code">xmix_token_mask  [max_tokens] int64</text>')
    o.append('<text x="266" y="64" class="t xs mut">GraphSlot · filled before each replay · padding rows = 0</text>')
    o.append('<rect x="640" y="20" width="400" height="58" rx="3" class="plane"/>')
    o.append('<text x="656" y="44" class="t b sm">app parameters and scratch buffers (s)</text>')
    o.append('<text x="656" y="64" class="t xs mut">allocated once before capture · changed only with copy_()</text>')
    # slot frame
    o.append('<rect x="150" y="120" width="900" height="170" rx="6" class="frame"/>')
    o.append('<text x="166" y="144" class="t b">XmixSlot(layer=12, pos="mlp.post")</text>')
    o.append('<text x="1034" y="144" text-anchor="end" class="t xs mut">hooks run in registration order; reads before writes</text>')
    hooks = [
        ("hook 1 · read", "App1 linear probe   bit 0",
         ["cuBLAS: torch.mm(h, W.T, out=s)", "all rows; then bias + sigmoid", "only bit-0 rows go back"]),
        ("hook 2 · write", "App4 steer   bit 3",
         ["Triton: xmix_add_vec(h, mask, 3)", "if (mask[r] >> 3) & 1 == 0:", "    return   # row untouched"]),
        ("hook 3 · write", "App5 linear steer   bit 5",
         ["cuBLAS: torch.mm(h, W.T, out=s)", "Triton: h[r] += s[r] only", "    where (mask[r] >> 5) & 1"]),
    ]
    xs = [170, 465, 760]
    for x, (a, b, lines) in zip(xs, hooks):
        o.append(f'<rect x="{x}" y="160" width="275" height="112" rx="3" class="pill"/>')
        o.append(f'<text x="{x+12}" y="182" class="t b pt">{E(a)}</text>')
        o.append(f'<text x="{x+12}" y="202" class="t sm pt">{E(b)}</text>')
        for k, ln in enumerate(lines):
            o.append(f'<text x="{x+12}" y="{226+k*18}" class="t xs code pt" xml:space="preserve">{E(ln)}</text>')
        # arrows from buffers
        o.append(f'<line x1="{x+137}" y1="80" x2="{x+137}" y2="157" class="dash" marker-end="url(#ah)"/>')
    for x in xs[:-1]:
        o.append(f'<line x1="{x+277}" y1="216" x2="{x+293}" y2="216" class="ln" marker-end="url(#ah)"/>')
    # in/out
    o.append('<text x="20" y="211" class="t b">h in</text>')
    o.append('<text x="20" y="229" class="t xs mut">[tokens × 896]</text>')
    o.append('<line x1="100" y1="216" x2="167" y2="216" class="ln" marker-end="url(#ah)"/>')
    o.append('<line x1="1050" y1="216" x2="1076" y2="216" class="ln" marker-end="url(#ah)"/>')
    o.append('<text x="1076" y="246" text-anchor="end" class="t b">h out</text>')
    # read path
    o.append('<line x1="307" y1="274" x2="307" y2="330" class="ln" marker-end="url(#ah)"/>')
    o.append('<rect x="150" y="334" width="330" height="58" rx="3" class="plane"/>')
    o.append('<text x="166" y="358" class="t b sm code">read buffer  [max_tokens × 896]</text>')
    o.append('<text x="166" y="378" class="t xs mut">one per read hook · in place, never reallocated</text>')
    o.append('<line x1="482" y1="363" x2="532" y2="363" class="ln" marker-end="url(#ah)"/>')
    o.append('<rect x="536" y="334" width="250" height="58" rx="3" class="bx"/>')
    o.append('<text x="550" y="358" class="t b sm">copy out after replay</text>')
    o.append('<text x="550" y="378" class="t xs mut">before the next replay overwrites it</text>')
    o.append('<line x1="788" y1="363" x2="838" y2="363" class="ln" marker-end="url(#ah)"/>')
    o.append('<rect x="842" y="334" width="208" height="58" rx="3" class="bx"/>')
    o.append('<text x="856" y="358" class="t b sm">row → (request, pos)</text>')
    o.append('<text x="856" y="378" class="t xs mut">into that request\'s output</text>')
    # empty slot note
    o.append('<rect x="150" y="414" width="900" height="40" rx="3" class="plane"/>')
    o.append('<text x="166" y="439" class="t sm">An empty slot calls nothing at capture time, so the graph holds no kernel for it: unused slots cost 0 µs.</text>')
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Inside one hook slot: an ordered list of hooks. Matrix multiplies run in cuBLAS on every row; the Triton step that writes reads the per-token mask and leaves rows alone whose request did not ask for that app; read results are copied out after the replay and returned only to the requests that asked.">'
            + "".join(o) + "</svg>")


# ---------------------------------------------------------------- figure 3
STAGES = [
    ("Client request", 'POST /generate  {"xmix": ["steer@v2", "log_l12"]}', []),
    ("TokenizerManager", "check names against the app registry; refuse what we can't serve", ["P9", "P10", "P16"]),
    ("Req.__init__", 'extra_key += "xmix:" + hash(sorted KV-changing apps + versions)', ["P1", "P4", "P5", "P13"]),
    ("Scheduler · match_prefix", "radix lookup inside the request's extra_key namespace", ["P2", "P3", "P12", "P14"]),
    ("Batch → ForwardBatch", "one mask word per token row; padding rows 0", ["P6", "P8"]),
    ("Graph replay", "registry copies the mask in; hook kernels run inside the graph", ["P15"]),
    ("Batch results", "read buffers copied out and routed to requests", ["P11"]),
    ("Request finishes", "prompt + output KV inserted under the same extra_key", ["P7", "P8"]),
]


def fig3():
    W = 1080
    X, BW, BH, G = 20, 470, 58, 22
    o = [DEFS]
    y0 = 20
    ys = []
    for i, (t, s, ps) in enumerate(STAGES):
        y = y0 + i * (BH + G)
        ys.append(y)
        o.append(f'<rect x="{X}" y="{y}" width="{BW}" height="{BH}" rx="3" class="bx"/>')
        o.append(f'<text x="{X+14}" y="{y+23}" class="t b">{i+1}  {E(t)}</text>')
        o.append(f'<text x="{X+14}" y="{y+43}" class="t xs mut">{E(s)}</text>')
        if i:
            o.append(f'<line x1="{X+40}" y1="{y-G}" x2="{X+40}" y2="{y-2}" class="ln" marker-end="url(#ah)"/>')
        for j, p in enumerate(ps):
            cx = X + BW + 26 + j * 46
            o.append(f'<circle cx="{cx}" cy="{y+BH//2}" r="18" class="pm"/>')
            o.append(f'<text x="{cx}" y="{y+BH//2+5}" text-anchor="middle" class="t b xs pmt">{p}</text>')
    H = ys[-1] + BH + 24
    # radix tree, right side, around stage 4
    tx = 700
    ty = ys[2] + 6
    o.append(f'<text x="{tx}" y="{ty}" class="t b sm">radix tree, split by extra_key</text>')
    rx, ry = tx + 20, ty + 40
    o.append(f'<circle cx="{rx}" cy="{ry}" r="9" class="node"/>')
    o.append(f'<text x="{rx+16}" y="{ry+4}" class="t xs mut">root</text>')
    br = [("extra_key = None", ry + 60, False), ("extra_key = xmix:7f3a", ry + 150, True)]
    for label, by, steer in br:
        o.append(f'<path d="M{rx},{ry+9} L{rx},{by} L{rx+30},{by}" class="ln" fill="none"/>')
        o.append(f'<text x="{rx+8}" y="{by-8}" class="t xs b">{E(label)}</text>')
        cls = "pill" if steer else "plane"
        pt = " pt" if steer else ""
        o.append(f'<rect x="{rx+30}" y="{by-14}" width="150" height="28" rx="3" class="{cls}"/>')
        o.append(f'<text x="{rx+40}" y="{by+5}" class="t xs{pt}">system prompt, 412 tok</text>')
        o.append(f'<line x1="{rx+180}" y1="{by}" x2="{rx+204}" y2="{by}" class="ln"/>')
        o.append(f'<rect x="{rx+204}" y="{by-14}" width="110" height="28" rx="3" class="{cls}"/>')
        o.append(f'<text x="{rx+214}" y="{by+5}" class="t xs{pt}">user turn</text>')
    # requests
    reqs = [("X  no apps → hits None branch", ry + 86),
            ("Z  log_l12 (read) → None, skips match (P2)", ry + 106),
            ("Y  steer@v2 → hits xmix:7f3a branch", ry + 176)]
    for t, yy in reqs:
        o.append(f'<text x="{rx+30}" y="{yy}" class="t xs">{E(t)}</text>')
    o.append(f'<text x="{rx+30}" y="{ry+200}" class="t xs mut">same tokens stored twice: the cost of P14</text>')
    # mask illustration, around stage 5-6
    mx, my = 700, ys[5] + 30
    o.append(f'<text x="{mx}" y="{my}" class="t b sm">decode batch of 3, padded to graph size 4</text>')
    cols = ["row", "request", "bit 0 log", "bit 3 steer"]
    cw = [50, 100, 90, 90]
    rows = [("r0", "X", 0, 0), ("r1", "Y", 0, 1), ("r2", "Z", 1, 0), ("r3", "padding", 0, 0)]
    cx = mx
    for c, w in zip(cols, cw):
        o.append(f'<text x="{cx}" y="{my+24}" class="t xs mut">{c}</text>')
        cx += w
    for i, (r, q, b0, b3) in enumerate(rows):
        yy = my + 34 + i * 28
        o.append(f'<text x="{mx}" y="{yy+17}" class="t xs">{r}</text>')
        o.append(f'<text x="{mx+50}" y="{yy+17}" class="t xs">{q}</text>')
        for k, b in enumerate((b0, b3)):
            xx = mx + 150 + k * 90
            cls = "pill" if b else "plane"
            o.append(f'<rect x="{xx}" y="{yy}" width="70" height="24" rx="3" class="{cls}"/>')
            o.append(f'<text x="{xx+35}" y="{yy+16}" text-anchor="middle" class="t xs{" pt" if b else ""}">{b}</text>')
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="The path of a request from the client to the cache insert, eight stages, each marked with the prefix-cache problems that arise there; beside it the radix tree split into two extra_key namespaces and the per-token mask of a padded decode batch.">'
            + "".join(o) + "</svg>")


# ---------------------------------------------------------------- problems
# (id, title, what breaks, fix, when)
PROBLEMS = [
    ("P1", "Steered KV reused by the wrong request",
     "Request Y steers, its prompt KV goes into the tree; request X with the same prompt and no apps reuses it and decodes from steered KV (and the reverse).",
     "Server-side namespace: Req.__init__ appends \"xmix:\" + hash of the request's KV-changing apps to extra_key, exactly like lora_id at managers/req.py:463. match_prefix keeps namespaces apart (radix_cache.py:452).",
     "Phase 1"),
    ("P2", "Read apps miss the cached prefix",
     "On a prefix hit, prefill runs only on the new tokens, so a read hook never sees the cached ones. A read app that needs prompt activations gets a partial result, silently. Adding it to the key does not help: the second request hits anyway.",
     "Per-app flag needs_prompt. A request with such an app skips match_prefix (computes everything) but still inserts. Later: keep read results beside radix nodes, the paper's FlashInspect idea.",
     "Phase 1"),
    ("P3", "Conditional apps lose state on a hit",
     "A conditional write whose condition accumulates over earlier tokens has no state for the cached prefix after a hit.",
     "Keep condition state per request. Either skip the match (as P2) or checkpoint the state on radix nodes; SGLang already does this for Mamba recurrent state (hybrid-cache checkpoints).",
     "Decide"),
    ("P4", "Same app name, new parameters",
     "Re-registering steer with a new vector or coefficient reuses KV made by the old one under the same key.",
     "The key hashes app id + version (a hash of vectors, coefficients and layers), never only the name.",
     "Phase 1"),
    ("P5", "Key not canonical",
     "{A, B} and {B, A}, or a read app in the set, give different keys for identical KV, so sharing is lost.",
     "Sort and de-duplicate; include only apps that write. Read apps leave the KV unchanged and stay out of the key.",
     "Phase 1"),
    ("P6", "Mixed batch poisons the cache",
     "One graph replay serves rows from many requests. If a write hook runs on every row (as xMIx does today: vec_indices all ones), X's KV is steered but stored under X's key.",
     "Per-token mask GraphSlot in CudaGraphBufferRegistry (PaddingPolicy.ZERO). cuBLAS steps may run on every row, but the final step of every write is a Triton kernel that tests its bit per row. This is what makes P1's key true.",
     "Phase 1"),
    ("P7", "Prefill/decode-dependent apps",
     "An app that steers only generated tokens makes output KV that a later prefill of the same text would not reproduce, yet it is inserted at finish under the same key.",
     "Require apps to depend only on tokens and positions, or mark such apps no_insert so their requests' output is not cached.",
     "Decide"),
    ("P8", "Chunked prefill and retraction",
     "A long prompt is inserted chunk by chunk, and a retracted request is recomputed later. A mask taken from stale batch state would differ between chunks.",
     "Build the mask from the Req every time, never cache it in batch state. Add a test with a chunk size smaller than the prompt.",
     "Phase 1 test"),
    ("P9", "Cache backends that drop extra_key",
     "FlexKV keys by token ids only (tokenizer_manager.py:1995); LMCache folds extra_key into its own salt. Namespaces would leak there.",
     "Refuse write apps when these backends are on, the way bidir_prefix_len is refused. Plain radix and HiCache keep extra_key (storage_key_binding.py:50).",
     "Phase 1"),
    ("P10", "Prefill/decode disaggregation",
     "Prefill and decode servers must run identical app versions or the decode side extends KV it did not produce.",
     "Refuse at first; later send the app ids + versions with the request and check them on both sides.",
     "Refuse for now"),
    ("P11", "Routing read results",
     "In prefill a batch is flattened tokens, so a row is not a request; the next replay overwrites the read buffer.",
     "Keep a row → (request, position) map per batch and copy reads out before the next replay. Return a request only its own rows: probes run on every row, so the buffer also holds values computed from other users' prompts.",
     "Phase 1"),
    ("P12", "Sessions and multi-turn",
     "A session turn passes extra_key on (session_controller.py:297). Changing apps between turns changes the key, so the earlier turns are recomputed.",
     "Correct as is; costs one recompute. Apps are fixed for a request's lifetime.",
     "Accept"),
    ("P13", "Global app change or disable",
     "Cached entries made under an app version that no longer exists are stale.",
     "Version in the key (P4) makes them unreachable; LRU evicts them. /flush_cache when a clean slate is wanted.",
     "Phase 1"),
    ("P14", "Duplicate prefixes",
     "The same system prompt is cached once per app configuration: more memory, fewer hits.",
     "Accept; count it in metrics. This is the paper's limitation turned into a cost.",
     "Accept"),
    ("P15", "Writes that never reach the KV",
     "A write after store_kvcache in the last layer changes no cached KV at all.",
     "Could leave such apps out of the key. An optimisation only.",
     "Later"),
    ("P16", "Speculative decoding, overlap scheduling, DP attention",
     "Extra graph runners and buffers that would also need the mask.",
     "Out of scope: refuse xMIx apps when these are on.",
     "Refuse for now"),
]

CHANGES = [
    ("New package", "python/sglang/srt/xmix/", "App registry (ids, versions, mask bits ≤ 64), XmixSlot module and slot names, mask builder, cache-key helper."),
    ("Hook kernels", "python/sglang/kernels/ (per the kernel-organization skill)", "Ported from xMIx: Triton for per-token steps (add-vector, project-out, conditional write, set-condition, masked write); torch.mm (cuBLAS) into preallocated buffers for matrix multiplies. The last step of every write takes the mask and its bit."),
    ("Buffer sizes", "python/sglang/srt/xmix/", "Sized from SGLang's maximum tokens per forward (chunked_prefill_size, 4,096 here), not xMIx's 2048."),
    ("Tests", "test/ (per the write-sglang-test skill)", "Compare hook results with an eager reference using a tolerance; cover mixed batches, padding rows and chunked prefill (P6, P8)."),
    ("Model", "models/qwen2.py, then models/llama.py", "Create 9 slots per layer in __init__; call S1–S9 in Qwen2DecoderLayer, Qwen2Attention and Qwen2MLP forward."),
    ("Layer boundary", "layers/layer_boundary/stage.py", "S1/S6 between residual add and norm, S5/S9 on the completed sum. On one GPU they can sit inline; TP>1 needs hook points inside prepare()."),
    ("Install before capture", "model_runner_components/cuda_graph_setup.py", "Install slots after load and before capture. SGLang's own forward_hooks are added after capture on purpose (line 503), so they never run in a graph and can't be reused."),
    ("Graph input", "model_executor/cuda_graph_buffer_registry.py", "GraphSlot xmix_token_mask (axis tokens, int64, ZERO padding) in build_decode_registry and build_prefill_registry."),
    ("Batch", "managers/schedule_batch.py, model_executor/forward_batch_info.py", "Build the per-token mask in prepare_for_extend / prepare_for_decode; carry it on ForwardBatch."),
    ("Request API", "managers/io_struct.py, entrypoints/openai/protocol.py, serving_chat.py", "xmix field beside extra_key, normalised for batches the same way."),
    ("Validation", "managers/tokenizer_manager.py", "Unknown apps, backend refusals (P9, P10, P16)."),
    ("Cache key", "managers/req.py", "Append the xmix namespace to extra_key next to lora_id; store the app set and bitmask on Req."),
    ("Read output", "managers/scheduler_components/batch_result_processor.py", "Copy read buffers out per request into meta_info."),
    ("Config", "server_args.py (+ environ.py rules)", "--xmix-apps <file> to register apps at start-up; changing the set means re-capturing graphs."),
]

FUSED = [
    ("S1, S6 residual stream", "Residual add and RMSNorm are separate kernels (#18 then #19–28)", "fused_add_rmsnorm hides the sum", "Unfuse while a slot is used, or a Triton add + hook + norm kernel"),
    ("S5, S9 under TP>1", "One GPU: no all-reduce", "All-reduce fused with add + norm", "Hook inside prepare() after the sum; turn the fusion off when used"),
    ("S8 mlp.act", "act_and_mul is its own kernel (#30)", "dual_gemm and SiLU + fp4-quant fusions skip it", "Turn those paths off while S8 holds a hook"),
    ("S3 attn.k / attn.v", "RoPE (#12) and store_kvcache (#13) are separate", "Some backends fuse RoPE with the KV store", "Hook between them, or add the hook to the fused kernel"),
]

DECISIONS = [
    ("Per-request apps", "This design assumes each request picks its own apps (the mask). xMIx today applies every app to every request. Confirm the goal."),
    ("Which slots first", "Start with xMIx's four (S2, S5, S7, S9) on Qwen2 at TP 1, then add S1, S3, S4, S6, S8. Or all nine at once: the work per slot is small once the first works."),
    ("Read apps and the cache (P2)", "Skip the prefix match for needs_prompt apps now, store read results with the tree later?"),
    ("Prefill/decode-dependent apps (P7)", "Forbid them, or allow them with no_insert?"),
]


# ---------------------------------------------------------------- figure 0: vLLM decoder layer
def fig0():
    W, H = 1100, 250
    o = [DEFS]
    boxes = [
        ("input_layernorm", "(h, residual): add fused inside"),
        ("self_attn (LlamaAttention)", "q, k, v, RoPE, attention, o_proj"),
        ("post_attention_layernorm", "(h, residual): add fused inside"),
        ("mlp", "gate_up, act, down"),
    ]
    gaps = ["norm.pre_attn", "attention.post", "norm.pre_mlp", "mlp.post"]
    x, bw, gw, y, bh = 20, 214, 50, 60, 64
    o.append('<text x="20" y="30" class="t b sm">vLLM LlamaDecoderLayer.forward: four statements, so four places to put a hook</text>')
    for i, (t, s) in enumerate(boxes):
        bx = x + i * (bw + gw)
        o.append(f'<rect x="{bx}" y="{y}" width="{bw}" height="{bh}" rx="3" class="bx"/>')
        o.append(f'<text x="{bx+12}" y="{y+26}" class="t b xs code">{E(t)}</text>')
        o.append(f'<text x="{bx+12}" y="{y+46}" class="t xs mut">{E(s)}</text>')
        gx = bx + bw + gw // 2
        o.append(f'<line x1="{bx+bw}" y1="{y+bh//2}" x2="{bx+bw+gw-3}" y2="{y+bh//2}" class="ln" marker-end="url(#ah)"/>')
        o.append(f'<circle cx="{gx}" cy="{y+bh//2}" r="8" class="ydot"/>')
        o.append(f'<line x1="{gx}" y1="{y+bh//2+9}" x2="{gx}" y2="{y+bh+34}" class="dash"/>')
        o.append(f'<rect x="{gx-64}" y="{y+bh+36}" width="128" height="26" rx="13" class="pill"/>')
        o.append(f'<text x="{gx}" y="{y+bh+54}" text-anchor="middle" class="t xs code pt">{E(gaps[i])}</text>')
    # hidden zone under self_attn
    bx = x + (bw + gw)
    o.append(f'<text x="{bx}" y="{y+bh+90}" class="t xs mut">in another class: q, k, v, heads</text>')
    o.append(f'<text x="{x}" y="{y+bh+90}" class="t xs mut">residual stream never stands alone</text>')
    o.append(f'<text x="{x + 3*(bw+gw)}" y="{y+bh+90}" class="t xs mut">returns (h, residual) to the next layer</text>')
    o.append(f'<text x="{x + 2*(bw+gw)}" y="{y+bh+90}" class="t xs mut">residual stream never stands alone</text>')
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="vLLM\'s Llama decoder layer is four statements; xMIx\'s four hook slots are the gaps after each of them. The residual add is fused into the norms and attention internals sit in another class, so neither has a slot.">'
            + "".join(o) + "</svg>")


Y, N = "✓", "—"
COVER = [
    ("Residual stream entering the layer", N, N, "S1 resid.pre", ""),
    ("Attention block input (after norm)", "slot, no DSL setter", Y, "S2", "post_norm_pre_attn"),
    ("q, k, v before RoPE", N, Y, "not yet", "post_qkv"),
    ("q, k, v after RoPE, before attention", N, Y, "S3", "pre_attn"),
    ("Attention scores", N, "FlashInspect", "later: needs a new attention kernel", ""),
    ("Per-head output, before o_proj", N, Y, "S4", "pre_o_proj · App 7"),
    ("Attention block output", Y, Y, "S5", "attention.post"),
    ("Residual stream after attention", N, N, "S6 resid.mid", ""),
    ("MLP block input (after norm)", Y, Y, "S7", "norm.pre_mlp · App 6"),
    ("MLP activations", N, "named in text, not in the table", "S8 mlp.act", ""),
    ("MLP block output", Y, Y, "S9", "mlp.post · Apps 1–4"),
    ("Router logits (MoE)", N, Y, "later: MoE models", "App 9"),
]

WHERE = [
    ("Hook calls in each layer", "Each model file: llama.py, qwen2.py, qwen3.py. Attributes and setters on the decoder layer (llama.py:469–499), calls in its forward",
     "models/qwen2.py (Qwen2DecoderLayer, Qwen2Attention, Qwen2MLP), then llama.py, qwen3.py"),
    ("Getting app inputs to the layer", "Extra arguments (steering_vectors, steered_tokens_num) added to every forward, from the model class down",
     "Not needed: every layer already gets forward_batch, so the mask travels on it"),
    ("Residual stream and multi-GPU sums", "Hidden in the fused norm call; down_proj reduces its own result",
     "layers/layer_boundary/stage.py prepare()/finish(), shared by most models: one change covers many"),
    ("Create apps and buffers", "gpu_model_runner.py, anchor runner_setup (about line 488), including vec_indices of 2048 ones",
     "model_runner_components/ (ModelRunner itself is frozen)"),
    ("Install hooks", "gpu_model_runner.py, anchor runner_postload (about line 4161): layer.set_*_hook(...)",
     "model_runner_components/cuda_graph_setup.py, after load and before capture"),
    ("Per-step inputs", "gpu_model_runner.py passes the extra tensors into the model call (about line 2997)",
     "Scheduler process: schedule_batch.py prepare_for_extend / prepare_for_decode. Worker: forward_batch_info.py:980. Graph copy: cuda_graph_buffer_registry.py"),
    ("CUDA graphs", "compilation/cuda_graph.py CUDAGraphWrapper; node on/off code present but disabled",
     "runner_backend/full_cuda_graph_backend.py (decode), breakable_cuda_graph_backend.py (prefill)"),
    ("Reading results out", "In gpu_model_runner.py", "managers/scheduler_components/batch_result_processor.py"),
    ("Putting the code in", "activations_extractor/xmix/apply.py compiles the DSL and inserts code at # xmix:anchor comments",
     "Explicit slot calls written once; no source patching"),
]


DECIDED = [
    ("Kernel design (2026-12-22)", "Follow xMIx: cuBLAS (torch.mm) for matrix multiplies, Triton for per-token steps, with the six kernel rules above. Optimise only once things work."),
    ("Unused apps still cost (accepted for now)", "Measured on GPU 2. With the mask alone, an unused hook that is pure Triton exits early: about 1.3 µs per layer, ≈30 µs per decode step over 24 layers (0.6% of the 5.35 ms step). An unused hook with a matrix multiply pays its full cuBLAS cost, 5–9 µs per layer at decode batch sizes (1–8 rows): about 120–220 µs per step (2–4%) for each such app."),
]

RULES = [
    ("1. Mask the last step of every write", "cuBLAS runs on every row; the final Triton step writes only the rows whose bit is on. xMIx's write kernels already gate rows through vec_indices, which we fill from the mask instead of all ones. A write that ends in a plain PyTorch op would steer every request in the batch and corrupt their cached KV (P6).", "correctness"),
    ("2. Return read results only to the requests that asked", "Probes compute on every row, so the read buffer holds values from every request in the batch. Route rows back with the row → (request, position) map and return nothing else (P11).", "correctness, privacy"),
    ("3. Compare with a tolerance in tests", "cuBLAS picks its algorithm by batch size, so probe values and steered outputs can shift slightly with what else is in the batch, as SGLang's own matrix multiplies do. SGLang's deterministic mode is the fallback if exact repeatability is ever required.", "tests"),
    ("4. Preallocate every buffer", "Parameters, scratch and read buffers are created before capture and changed only in place. No allocation inside a hook (xMIx's CondProjCosSim calls x.float()).", "graph safety"),
    ("5. Size buffers from SGLang, not 2048", "xMIx hard-codes 2048 token rows; SGLang here prefills up to 4,096 tokens per chunk (chunked_prefill_size). Buffers and kernel grids use SGLang's maximum tokens per forward, or rows past 2048 are skipped or written out of bounds.", "correctness"),
    ("6. Several hooks per slot", "xMIx refuses two apps on the same slot and layer (apply.py:308–322). Each slot holds an ordered list of hooks, reads before writes.", "correctness"),
]


def html():
    probs = "".join(
        f'<li class="pr"><div class="pid">{p}</div><div><h3>{E(t)}</h3>'
        f'<p><b>Breaks:</b> {E(b)}</p><p><b>Fix:</b> {E(f)}</p></div><div class="when w-{E(w.split()[0].lower())}">{E(w)}</div></li>'
        for p, t, b, f, w in PROBLEMS)
    changes = "".join(f"<tr><td>{E(a)}</td><td><code>{E(b)}</code></td><td>{E(c)}</td></tr>" for a, b, c in CHANGES)
    fused = "".join(f"<tr><td>{E(a)}</td><td>{E(b)}</td><td>{E(c)}</td><td>{E(d)}</td></tr>" for a, b, c, d in FUSED)
    dec = "".join(f"<li><b>{E(a)}.</b> {E(b)}</li>" for a, b in DECISIONS)
    decided = "".join(f"<li><b>{E(a)}.</b> {E(b)}</li>" for a, b in DECIDED)
    rules = "".join(f"<li><div><h3>{E(a)}</h3><p>{E(b)}</p></div><span class=\"tag\">{E(c)}</span></li>" for a, b, c in RULES)
    cover = "".join(f"<tr><td>{E(a)}</td><td>{E(b)}</td><td>{E(c)}</td><td>{E(d)}</td><td><code>{E(e)}</code></td></tr>" for a, b, c, d, e in COVER)
    where = "".join(f"<tr><td>{E(a)}</td><td>{E(b)}</td><td>{E(c)}</td></tr>" for a, b, c in WHERE)
    n_p1 = sum(1 for p in PROBLEMS if p[4].startswith("Phase 1"))
    tpl = open(os.path.join(os.path.dirname(__file__), "template.html")).read()
    return (tpl.replace("{{FIG1}}", fig1()).replace("{{FIG2}}", fig2()).replace("{{FIG3}}", fig3()).replace("{{FIG0}}", fig0()).replace("{{COVER}}", cover).replace("{{WHERE}}", where)
            .replace("{{PROBS}}", probs).replace("{{CHANGES}}", changes).replace("{{FUSED}}", fused)
            .replace("{{DEC}}", dec).replace("{{DECIDED}}", decided).replace("{{RULES}}", rules).replace("{{NP}}", str(len(PROBLEMS))).replace("{{NP1}}", str(n_p1)))


if __name__ == "__main__":
    open(OUT, "w").write(html())
    print(OUT, os.path.getsize(OUT))
