"""H3 DiT forward, standalone: reads the pruned int8-convrot checkpoint directly.

Everything that does not depend on the call (positions, rotary table, modulation curves) is a
function of shape and sigma alone and is built once; the per-call work is the 50 blocks.
Linears run in the weights' own format (int8, convrot groups of 256) through comfy_kitchen's GEMM.
"""
import math
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open
import comfy_kitchen as ck
from comfy_kitchen.backends.cuda import dequantize_int8_convrot_weight_dtype as _deq

HIDDEN, HEADS, HD, LAYERS = 5376, 56, 128, 50
EPS = 1e-5
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
SHIFT_V, SHIFT_A = 12.0, 3.0
TAG = {"text": 1, "video": 0, "audio": 2}


def time_shift_sigma(sigma, from_shift, to_shift):
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


class Weights:
    def __init__(self, path, device="cuda"):
        self.t = {}
        with safe_open(path, "pt", device=device) as f:
            for k in f.keys():
                if k.endswith("comfy_quant") or k.startswith(("token_refiner.", "condition_proj.")):
                    continue
                self.t[k] = f.get_tensor(k)

    def __getitem__(self, k):
        return self.t[k]


def lin8(w, name, x, **kw):
    return ck.int8_linear(x.contiguous(), w[name + ".weight"], w[name + ".weight_scale"], None,
                          torch.bfloat16, True, 256, **kw)


def lin32(w, name, x, act=None):
    """reference: the weights' exact fp32 values (int8 codes x scale, rotation undone), fp32 activations"""
    W = _deq(w[name + ".weight"], w[name + ".weight_scale"], 256, 0)
    out = []
    for r in range(0, x.shape[0], 4096):
        xr = x[r:r + 4096].float()
        if act == "swiglu":
            g, u = xr.chunk(2, dim=-1)
            xr = F.silu(g) * u
        out.append(xr @ W.t())
    return torch.cat(out)


def norm_rope32(x, weight, cos, sin):
    y = F.rms_norm(x.float(), (x.shape[-1],), weight.float(), EPS)
    a, b = y[..., :48], y[..., 48:96]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat([a * c - b * s, a * s + b * c, y[..., 96:]], -1)


def rms(x, weight, eps=EPS):
    return F.rms_norm(x, (x.shape[-1],), weight.to(x.dtype), eps)


# ---------------------------------------------------------------- layout: positions, segments
def _axis(dim, sqrt_area):
    ratio = dim / sqrt_area
    n = dim // 2
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def layout(text_len, lt, lh, lw, at):
    area = math.sqrt(lh * lw)
    ah, aw = _axis(lh, area), _axis(lw, area)
    hh, ww = torch.meshgrid(ah, aw, indexing="ij")
    frame = torch.stack([hh.reshape(-1), ww.reshape(-1)], -1)
    text = torch.zeros(text_len, 3, dtype=torch.float64); text[:, 0] = torch.arange(text_len)
    cursor = float(text_len)
    audio = torch.zeros(at * 2, 3, dtype=torch.float64)
    audio[:, 0] = (cursor + torch.arange(at, dtype=torch.float64)).repeat(2)
    audio[:at, 2], audio[at:, 2] = float(aw[0]), float(aw[-1])
    spans = torch.tensor([FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(lt)], dtype=torch.float64)
    tg = cursor + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])
    video = torch.empty(lt, frame.shape[0], 3, dtype=torch.float64)
    video[:, :, 0] = tg[:, None]; video[:, :, 1:] = frame[None]
    pos = torch.cat([text, audio, video.reshape(-1, 3)])
    seg = {"text": (0, text_len), "audio": (text_len, text_len + 2 * at), "video": (text_len + 2 * at, pos.shape[0])}
    return pos, seg


def rotary(pos, inv_freq, device):
    """[1,S,1,48,2,2] rotation per (token, pair); pair i turns dims (i, i+48) of the 96 rotated ones."""
    ang = pos.to(torch.float32).to(device)[:, :, None] * inv_freq.view(1, 1, -1)   # [S,3,16]
    ang = ang.reshape(ang.shape[0], -1)                                             # [S,48] t|h|w
    c, s = ang.cos(), ang.sin()
    return torch.stack([c, -s, s, c], -1).reshape(1, ang.shape[0], 1, 48, 2, 2).to(torch.bfloat16)


def norm_rope_(q, k, qw, kw, table):
    """in place on [1,S,H,128] views: per-head RMSNorm then split-half rotation of dims 0..95."""
    ck.rms_rope_split_half_(q, k, table, qw, kw, epsilon=EPS, rot_dim=96)


# ---------------------------------------------------------------- modulation from the time curve
def time_rows(w, sigma_v):
    sv = torch.tensor(sigma_v, dtype=torch.float32).clamp(min=1e-6)
    t_v = float(1.0 - sv)
    t_a = float(1.0 - time_shift_sigma(sv, SHIFT_V, SHIFT_A))
    unique_t = sorted({t_v, t_a})
    table = w["adaln_t_table"]
    tv = torch.tensor(unique_t, dtype=torch.float32, device=table.device)
    p = tv.clamp(0, 1) * (table.shape[0] - 1)
    i0 = p.floor().long().clamp(max=table.shape[0] - 2)
    t_emb = torch.lerp(table[i0], table[i0 + 1], (p - i0).unsqueeze(1))
    row = {t: i for i, t in enumerate(unique_t)}
    return t_emb, {"text": row[t_v], "audio": row[t_a], "video": row[t_v]}


def block_mod(w, i, t_emb):
    lw, lb = w[f"blocks.{i}.adaln_proj.linear.weight"].float(), w[f"blocks.{i}.adaln_proj.linear.bias"].float()
    m = F.linear(t_emb, lw, lb).view(t_emb.shape[0] * 3, 6 * HIDDEN)
    return m.chunk(6, dim=-1)


# ---------------------------------------------------------------- streams in and out
def patchify(v):
    b, c, t, h, wd = v.shape
    x = v.reshape(b, c, t, 1, h // 2, 2, wd // 2, 2)
    return torch.einsum("nctrhpwq->nthwcrpq", x).reshape(t * (h // 2) * (wd // 2), c * 4)


def unpatchify(rows, t, h, wd, c=24):
    x = rows.reshape(1, t, h, wd, c, 1, 2, 2)
    return torch.einsum("nthwcrpq->nctrhpwq", x).reshape(1, c, t, h * 2, wd * 2)


def forward(w, video_x, audio_x, sigma_v, context, attention=None, trace=None, precise=False):
    """video_x [1,24,T,H,W], audio_x [1,32,2,At] (streams' own latents), context [1,L,5376] refined text.
    Returns the model's output pair (negated velocities), as the reference _forward does."""
    dev = video_x.device
    _, _, lt, lh, lw = video_x.shape
    at = audio_x.shape[-1]
    L = context.shape[1]
    pos, seg = layout(L, lt, lh, lw, at)
    table = rotary(pos, w["rope.inv_freq"].float(), dev)
    DT = torch.float32 if precise else torch.bfloat16
    if precise:
        torch.backends.cuda.matmul.allow_tf32 = False
        ang = (pos.to(torch.float32).to(dev)[:, :, None] * w["rope.inv_freq"].float().view(1, 1, -1)).reshape(pos.shape[0], -1)
        cos32, sin32 = ang.cos(), ang.sin()
    t_emb, trow = time_rows(w, sigma_v)
    rows = {k: trow[k] * 3 + TAG[k] for k in seg}

    vid = F.linear(patchify(video_x.float()), w["video_patch_proj.weight"], w["video_patch_proj.bias"]).to(DT)
    aud_rows = audio_x[0].float().permute(1, 2, 0).reshape(2 * at, -1)
    aud = F.linear(aud_rows, w["audio_patch_proj.weight"], w["audio_patch_proj.bias"]).to(DT)
    x = torch.cat([context[0].to(DT), aud, vid])
    S = x.shape[0]
    attn = attention or dense_attention
    if trace is not None:
        trace["in0"] = trace["_sub"](x)

    for i in range(LAYERS):
        p = f"blocks.{i}."
        sh1, sc1, g1, sh2, sc2, g2 = block_mod(w, i, t_emb)
        h = rms(x, w[p + "norm1.weight"])
        for k, (a, b) in seg.items():
            h[a:b].mul_(1.0 + sc1[rows[k]].to(h.dtype)).add_(sh1[rows[k]].to(h.dtype))
        if precise:
            Wqkv = _deq(w[p + "attn.qkv_proj.weight"], w[p + "attn.qkv_proj.weight_scale"], 256, 0)
            o = torch.empty(S, HEADS * HD, device=dev)
            G8, I = 8 * HD, HEADS * HD
            for g0 in range(0, I, G8):
                q = norm_rope32((h @ Wqkv[g0:g0 + G8].t()).view(S, 8, HD), w[p + "attn.q_norm.weight"], cos32, sin32)
                k_ = norm_rope32((h @ Wqkv[I + g0:I + g0 + G8].t()).view(S, 8, HD), w[p + "attn.k_norm.weight"], cos32, sin32)
                v = (h @ Wqkv[2 * I + g0:2 * I + g0 + G8].t()).view(S, 8, HD)
                o[:, g0:g0 + G8] = attn(q, k_, v, i, seg).reshape(S, G8)
                del q, k_, v
            del Wqkv
            o = lin32(w, p + "attn.out_proj", o)
        else:
            qkv = lin8(w, p + "attn.qkv_proj", h)
            q, k_, v = qkv.split(HEADS * HD, dim=-1)
            q, k_ = q.view(1, S, HEADS, HD), k_.view(1, S, HEADS, HD)
            norm_rope_(q, k_, w[p + "attn.q_norm.weight"], w[p + "attn.k_norm.weight"], table)
            o = attn(q[0], k_[0], v.view(S, HEADS, HD), i, seg)
            del q, k_, v, qkv
            o = lin8(w, p + "attn.out_proj", o.reshape(S, HEADS * HD))
        for k, (a, b) in seg.items():
            x[a:b].addcmul_(o[a:b], g1[rows[k]].to(x.dtype))
        h = rms(x, w[p + "norm2.weight"])
        for k, (a, b) in seg.items():
            h[a:b].mul_(1.0 + sc2[rows[k]].to(h.dtype)).add_(sh2[rows[k]].to(h.dtype))
        if precise:
            W1 = _deq(w[p + "mlp.fc1.weight"], w[p + "mlp.fc1.weight_scale"], 256, 0)
            W2 = _deq(w[p + "mlp.fc2.weight"], w[p + "mlp.fc2.weight_scale"], 256, 0)
            o = torch.empty_like(h)
            for r in range(0, S, 2048):
                g, u = (h[r:r + 2048] @ W1.t()).chunk(2, dim=-1)
                o[r:r + 2048] = (F.silu(g) * u) @ W2.t()
            del W1, W2, h
        else:
            f1 = lin8(w, p + "mlp.fc1", h)
            del h
            o = lin8(w, p + "mlp.fc2", f1, input_act="swiglu")
            del f1
        for k, (a, b) in seg.items():
            x[a:b].addcmul_(o[a:b], g2[rows[k]].to(x.dtype))
        if trace is not None and i in trace.get("_want", ()):
            trace[f"blk{i}"] = trace["_sub"](x)

    fm = F.linear(t_emb, w["final_layer.adaln_proj.linear.weight"].float(), w["final_layer.adaln_proj.linear.bias"].float())
    shift, scale = fm.chunk(2, dim=-1)
    out = {}
    for k, head in (("video", "final_layer.video_out"), ("audio", "final_layer.audio_out")):
        a, b = seg[k]
        hk = (rms(x[a:b], w["final_layer.norm.weight"]) * (1.0 + scale[trow[k]]) + shift[trow[k]]).float()
        out[k] = F.linear(hk, w[head + ".weight"], w[head + ".bias"])
    v = unpatchify(out["video"], lt, lh // 2, lw // 2)
    a = out["audio"].reshape(2, at, -1).permute(2, 0, 1).unsqueeze(0)
    if precise:
        return -v, -a
    return -v.to(video_x.dtype), -a.to(audio_x.dtype)


def dense_attention(q, k, v, block, seg):
    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
    return o[0].transpose(0, 1)


def int8_attention(q, k, v, block, seg):
    """Every query against every key, as dense_attention, through Comfy Kitchen's INT8 kernel (q, k block-Hadamard
    rotated then int8, P unsigned int8, softmax in f32): the kernel ComfyUI's 'comfy kitchen attention' runs."""
    o = ck.int8_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
    return o[0].transpose(0, 1)


ATTENTION = {"bf16": dense_attention, "int8": int8_attention}


# ================================================================ our form: resolved once per walk, remainder per call
SEGS = ("text", "audio", "video")


def walk_constants(w, sigmas, shape):
    """Everything the walk fixes before any content exists, for every sigma at once.
    Per block and segment the modulation folds into the GEMMs:
      norm(x)*n*(1+scale) + shift  ->  rms_norm weight n*(1+scale), and W.shift as an exact bias;
      gate -> the residual scale of the GEMM epilogue.
    shape = (L, lt, lh, lw, at)."""
    L, lt, lh, lw, at = shape
    dev = w["adaln_t_table"].device
    pos, seg = layout(L, lt, lh, lw, at)
    table = rotary(pos, w["rope.inv_freq"].float(), dev)
    per_sigma = [time_rows(w, float(s)) for s in sigmas]
    rows = [{k: tr[k] * 3 + TAG[k] for k in SEGS} for _, tr in per_sigma]
    torch.backends.cuda.matmul.allow_tf32 = False
    blocks = [[None] * LAYERS for _ in sigmas]
    for i in range(LAYERS):
        p = f"blocks.{i}."
        mods = [block_mod(w, i, te) for te, _ in per_sigma]          # per sigma: 6 x [rows, H]
        sh1 = torch.stack([mods[j][0][rows[j][k]] for j in range(len(sigmas)) for k in SEGS])
        sh2 = torch.stack([mods[j][3][rows[j][k]] for j in range(len(sigmas)) for k in SEGS])
        Wq = _deq(w[p + "attn.qkv_proj.weight"], w[p + "attn.qkv_proj.weight_scale"], 256, 0)
        bq = (sh1 @ Wq.t()).to(torch.bfloat16); del Wq
        W1 = _deq(w[p + "mlp.fc1.weight"], w[p + "mlp.fc1.weight_scale"], 256, 0)
        b1 = (sh2 @ W1.t()).to(torch.bfloat16); del W1
        n1, n2 = w[p + "norm1.weight"].float(), w[p + "norm2.weight"].float()
        for j in range(len(sigmas)):
            sh1_, sc1, g1, sh2_, sc2, g2 = mods[j]
            d = {}
            for s, k in enumerate(SEGS):
                r = rows[j][k]
                d[k] = dict(n1=(n1 * (1 + sc1[r])).to(torch.bfloat16).contiguous(),
                            bq=bq[j * 3 + s].contiguous(), g1=g1[r].to(torch.bfloat16).contiguous(),
                            n2=(n2 * (1 + sc2[r])).to(torch.bfloat16).contiguous(),
                            b1=b1[j * 3 + s].contiguous(), g2=g2[r].to(torch.bfloat16).contiguous())
            blocks[j][i] = d
    finals = []
    for te, tr in per_sigma:
        fm = F.linear(te, w["final_layer.adaln_proj.linear.weight"].float(), w["final_layer.adaln_proj.linear.bias"].float())
        shift, scale = fm.chunk(2, dim=-1)
        finals.append({k: (scale[tr[k]], shift[tr[k]]) for k in ("video", "audio")})
    return dict(seg=seg, table=table, blocks=blocks, finals=finals)


def _g(w, name, x, **kw):
    return ck.int8_linear(x, w[name + ".weight"], w[name + ".weight_scale"], kw.pop("bias", None),
                          torch.bfloat16, True, 256, **kw)


ROWS = 4096   # rows per GEMM chunk (row-wise work, so chunking is exact); one chunk a segment pushed the walk past 24 GB and spilled to system memory


def call(w, Cw, j, video_x, audio_x, context, attention=None, trace=None, timer=None):
    """One model call at the walk's sigma index j: only the content-dependent work runs here.
    Row-wise work runs in chunks of ROWS so no whole-sequence GEMM output is ever held."""
    seg, table, Bj = Cw["seg"], Cw["table"], Cw["blocks"][j]
    _, _, lt, lh, lw = video_x.shape
    at = audio_x.shape[-1]
    vid = F.linear(patchify(video_x.float()), w["video_patch_proj.weight"], w["video_patch_proj.bias"]).to(torch.bfloat16)
    aud = F.linear(audio_x[0].float().permute(1, 2, 0).reshape(2 * at, -1),
                   w["audio_patch_proj.weight"], w["audio_patch_proj.bias"]).to(torch.bfloat16)
    xs = [context[0].to(torch.bfloat16).contiguous(), aud, vid]
    spans = [seg[k] for k in SEGS]
    S = sum(x.shape[0] for x in xs)
    I = HEADS * HD
    dev = vid.device
    attn = attention or dense_attention
    ev = (lambda: torch.cuda.Event(enable_timing=True)) if timer is not None else None
    for i in range(LAYERS):
        p = f"blocks.{i}."
        B = Bj[i]
        if ev: e0 = ev(); e0.record()
        qkv = torch.empty(S, 3 * I, dtype=torch.bfloat16, device=dev)
        for x, k, (a, b) in zip(xs, SEGS, spans):
            for r in range(0, b - a, ROWS):
                qkv[a + r:a + min(r + ROWS, b - a)] = _g(w, p + "attn.qkv_proj", x[r:r + ROWS], bias=B[k]["bq"], input_act="rms_norm",
                                                          input_act_weight=B[k]["n1"], input_act_eps=EPS)
        q, k_, v = qkv.split(I, dim=-1)
        q, k_ = q.view(1, S, HEADS, HD), k_.view(1, S, HEADS, HD)
        norm_rope_(q, k_, w[p + "attn.q_norm.weight"], w[p + "attn.k_norm.weight"], table)
        if ev: e1 = ev(); e1.record()
        o = attn(q[0], k_[0], v.view(S, HEADS, HD), i, seg).reshape(S, I)
        del q, k_, v, qkv
        if ev: e2 = ev(); e2.record()
        out = []
        for x, k, (a, b) in zip(xs, SEGS, spans):
            if b - a <= ROWS:
                xr = _g(w, p + "attn.out_proj", o[a:b], residual=x, residual_scale=B[k]["g1"])
                f1 = _g(w, p + "mlp.fc1", xr, bias=B[k]["b1"], input_act="rms_norm", input_act_weight=B[k]["n2"], input_act_eps=EPS)
                out.append(_g(w, p + "mlp.fc2", f1, input_act="swiglu", residual=xr, residual_scale=B[k]["g2"]))
                del f1, xr
                continue
            y = torch.empty_like(x)
            for r in range(0, b - a, ROWS):
                xr = _g(w, p + "attn.out_proj", o[a + r:a + min(r + ROWS, b - a)], residual=x[r:r + ROWS], residual_scale=B[k]["g1"])
                f1 = _g(w, p + "mlp.fc1", xr, bias=B[k]["b1"], input_act="rms_norm", input_act_weight=B[k]["n2"], input_act_eps=EPS)
                y[r:r + ROWS] = _g(w, p + "mlp.fc2", f1, input_act="swiglu", residual=xr, residual_scale=B[k]["g2"])
                del f1, xr
            out.append(y)
        xs = out
        del o
        if ev:
            e3 = ev(); e3.record()
            timer.setdefault("ev", []).append((e0, e1, e2, e3))
        if trace is not None and i in trace.get("_want", ()):
            trace[f"blk{i}"] = trace["_sub"](torch.cat(xs))
    res = {}
    for k, x, head in (("video", xs[2], "final_layer.video_out"), ("audio", xs[1], "final_layer.audio_out")):
        scale, shift = Cw["finals"][j][k]
        hk = (rms(x, w["final_layer.norm.weight"]) * (1.0 + scale) + shift).float()
        res[k] = F.linear(hk, w[head + ".weight"], w[head + ".bias"])
    v = unpatchify(res["video"], lt, lh // 2, lw // 2)
    a = res["audio"].reshape(2, at, -1).permute(2, 0, 1).unsqueeze(0)
    return -v.to(video_x.dtype), -a.to(audio_x.dtype)


# ================================================================ text, once per prompt; the walk, once per video
def h3_sigmas(steps, shift=SHIFT_V):
    """H3's own schedule: uniform in t, sigma = shift t / (1 + (shift - 1) t), as ComfyUI's 'simple' picks it."""
    ts = [(1000 - int(j * 1000 / steps)) / 1000.0 for j in range(steps)]
    return [shift * t / (1.0 + (shift - 1.0) * t) for t in ts] + [0.0]


def level_sigmas(lh, lw, end=0.25):
    """One evaluation per level of the token grid (lh x lw latent = lh/2 x lw/2 tokens): H3 decides coarse first, one level
    for each doubling of the odds (1 - sigma) / sigma, so the levels are the whole frame down to one token, the finest
    decided at odds `end` (sigma 0.8). The last evaluation's estimate is the clip, i.e. its step goes to sigma 0.
    864x480 (27 x 15 tokens): 5 levels, 7 evaluations: 1, .992, .985, .970, .941, .889, .8."""
    levels = math.ceil(math.log2(max(lh // 2, lw // 2, 2)))
    return [1.0] + [1.0 / (1.0 + end / 2.0 ** (levels - k)) for k in range(levels + 1)] + [0.0]


def octave_sigmas(lh, lw):
    """The walk on the content's own clock, run to sigma 0: one evaluation per doubling of the odds (1 - sigma) / sigma.
    The token grid's levels as `level_sigmas` places them, then the octaves inside a token (odds 1/2, 1, 2), then sigma 0.
    Sigma and the call index only order the evaluations (Time as Measure, Not Ontology), so the count follows the grid:
    864x480 (5 levels): 10 evaluations: 1, .992, .985, .970, .941, .889, .8, .667, .5, .333. 2560x1440 (7 levels): 12."""
    return level_sigmas(lh, lw)[:-1] + [1.0 / (1.0 + odds) for odds in (0.5, 1.0, 2.0)] + [0.0]


def refine_text(states, path, device="cuda"):
    """[L, 5120] text-encoder states -> [1, L, 5376]: condition_proj then the two refiner blocks (bf16, as stored)."""
    t = {}
    with safe_open(path, "pt", device=device) as f:
        for k in f.keys():
            if k.startswith(("token_refiner.", "condition_proj.")) and not k.endswith("comfy_quant"):
                t[k] = f.get_tensor(k)
    L = states.shape[0]
    x = F.linear(states.to(device, torch.bfloat16), t["condition_proj.weight"], t["condition_proj.bias"])
    for b in range(2):
        p = f"token_refiner.blocks.{b}."
        q, k, v = F.linear(rms(x, t[p + "norm1.weight"]), t[p + "attn.qkv_proj.weight"]).split(HEADS * HD, dim=-1)
        q = rms(q.reshape(L, HEADS, HD), t[p + "attn.q_norm.weight"])
        k = rms(k.reshape(L, HEADS, HD), t[p + "attn.k_norm.weight"])
        o = dense_attention(q, k, v.reshape(L, HEADS, HD), None, None).reshape(L, HEADS * HD)
        x = F.linear(o, t[p + "attn.out_proj.weight"]) + x
        g, u = F.linear(rms(x, t[p + "norm2.weight"]), t[p + "mlp.fc1.weight"]).chunk(2, dim=-1)
        x = F.linear(F.silu(g) * u, t[p + "mlp.fc2.weight"]) + x
    x = rms(x, t["token_refiner.final_norm.weight"])
    del t
    return x.unsqueeze(0)


# ================================================================ a window of fixed width along the clip
# Attention over the whole clip costs tokens x tokens, so a clip twice as long costs four times as much. Here the calls that
# decide fine structure read a window of fixed width that slides along the clip, so their work is tokens x window: a second
# of clip costs the same wherever it sits and the clip's length is the only thing that multiplies it. The calls that lay the
# clip out (those `spaced_call` puts on every second token) still read every key: with them on the window too, a 10 s clip
# drifted and grew a second boat by 8 s; with them reading the whole clip it kept the layout of the every-key clip at every
# time looked at. 864x480, own-clock walk, 4090: 10 s 37.7 s against 43.5 s with every key; 15 s
# 59.2 s and 30 s 125.6 s; every key at 15 s, a group of cells at a time, did not fit beside the weights.
CELL = 5                         # H3's own time cell: 5 latent frames = 17 frames
AUDIO_STEPS = 17 * 40.0 / 24.0   # audio latent steps in one cell (40 a second)
REACH = 3                        # a cell reads at least 3 cells either side of itself: 7 cells = 119 frames, the shortest clip H3 is trained on
REQUANT = 2660                   # the INT8 kernel prepares a key for a launch in the time it attends 2,660 queries to it (base20, 4090)
EVERY = (10 ** 6, 6)             # (reach, cells of queries a launch): every key, through the same block


def int8_kernel(q, k, v):
    """[heads, m, dim] queries against [heads, M, dim] keys and values through Comfy Kitchen's INT8 kernel"""
    return ck.int8_attention(q[None], k[None], v[None])[0]


def dense_kernel(q, k, v):
    out = torch.empty_like(q)
    for r in range(0, q.shape[1], 1024):
        out[:, r:r + 1024] = F.scaled_dot_product_attention(q[None, :, r:r + 1024], k[None], v[None])[0]
    return out


KERNEL = {int8_attention: int8_kernel, dense_attention: dense_kernel}   # the walk's attention to its launch on a window


def _bmm(a, b):
    try:
        return torch.bmm(a, b)
    except RuntimeError:
        return torch.bmm(a.float(), b.float())


class Window:
    """One layout's cells and groups, their rotary rows, and the block that runs over them.
    Queries go to the kernel a group of `hop` cells at a time against one window of 2 reach + hop cells, so every cell has
    at least `reach` cells either side. hop is where the kernel's two costs balance: pairs grow with the window, key
    preparation falls with the hop, so hop = sqrt(2 reach REQUANT / tokens in a cell)."""
    def __init__(self, seg, lt, table, reach):
        L = seg["text"][1]
        a0, a1 = seg["audio"]
        at = (a1 - a0) // 2
        vb, ve = seg["video"]
        n = (ve - vb) // lt
        cells = (lt + CELL - 1) // CELL
        self.L, self.at, self.n, self.lt, self.cells, self.reach = L, at, n, lt, cells, reach
        self.slot = CELL * n                                                     # tokens of a whole cell's video
        if isinstance(reach, tuple):                                             # (reach, hop): every key, a group of hop cells at a time
            reach, self.hop = reach
        else:
            self.hop = max(1, round(math.sqrt(2 * reach * REQUANT / self.slot)))
        self.reach = reach
        self.width = 2 * reach + self.hop
        self.whole = cells <= self.width                                         # nothing lies outside the window: the plain call is the same work
        self.frames = [(CELL * c, min(CELL * c + CELL, lt)) for c in range(cells)]
        self.audio = [(min(at, math.ceil(c * AUDIO_STEPS)), at if c == cells - 1 else min(at, math.ceil((c + 1) * AUDIO_STEPS))) for c in range(cells)]
        self.groups = [(g, min(g + self.hop, cells)) for g in range(0, cells, self.hop)]
        self.tab_text = table[:, :L].contiguous()
        self.tab_audio = table[:, a0:a1].contiguous()
        self.tab_video = [table[:, vb + f0 * n:vb + f1 * n].contiguous() for f0, f1 in self.frames]
        short = (self.frames[-1][1] - self.frames[-1][0]) * n
        self.partial = short != self.slot                                        # a short last cell rides in the tail, not in a slot
        amax = max(self.audio[hi][1] - self.audio[lo][0] for lo, hi in (self.span(*g) for g in self.groups))
        self.cap = min(self.width, cells) * self.slot + L + 2 * amax + (short if self.partial else 0)
        self.Kb = self.Vb = None                                                 # the window's keys and values, as the kernel reads them

    def span(self, c0, c1):
        """the cells the group [c0, c1) reads: `width` of them, reach either side, held at that width where the clip ends"""
        lo = max(0, min(c0 - self.reach, self.cells - self.width))
        return lo, min(self.cells - 1, lo + self.width - 1)

    def block(self, w, p, B, xt, xa, xv, kernel):
        L, at, n, S_, last = self.L, self.at, self.n, self.slot, self.cells - 1
        dev = xv.device
        qw, kw = w[p + "attn.q_norm.weight"], w[p + "attn.k_norm.weight"]
        hm = lambda t: t.transpose(0, 1)                                         # [rows, heads, dim] seen as [heads, rows, dim]

        def roped(x, Bk, tab):
            """a stream's rows to its normed, rotated q and k and its v, each [rows, heads, dim]"""
            m = x.shape[0]
            g = lambda r: _g(w, p + "attn.qkv_proj", x[r:r + ROWS], bias=Bk["bq"], input_act="rms_norm", input_act_weight=Bk["n1"], input_act_eps=EPS)
            if m <= ROWS:
                out = g(0)
            else:
                out = torch.empty(m, 3 * (HEADS * HD), dtype=torch.bfloat16, device=dev)
                for r in range(0, m, ROWS):
                    out[r:r + ROWS] = g(r)
            q, k, v = out.split((HEADS * HD), dim=-1)
            q, k = q.view(1, m, HEADS, HD), k.view(1, m, HEADS, HD)
            norm_rope_(q, k, qw, kw, tab)
            return q[0], k[0], v.view(m, HEADS, HD)

        def mlp(o, x, Bk, out=None):
            m = x.shape[0]
            if out is None and m > ROWS:
                out = torch.empty_like(x)
            for r in range(0, m, ROWS):
                xr = _g(w, p + "attn.out_proj", o[r:r + ROWS], residual=x[r:r + ROWS], residual_scale=Bk["g1"])
                f1 = _g(w, p + "mlp.fc1", xr, bias=Bk["b1"], input_act="rms_norm", input_act_weight=Bk["n2"], input_act_eps=EPS)
                f2 = _g(w, p + "mlp.fc2", f1, input_act="swiglu", residual=xr, residual_scale=Bk["g2"])
                if out is None:
                    return f2
                out[r:r + ROWS] = f2
            return out

        q_t, k_t, v_t = roped(xt, B["text"], self.tab_text)                      # text and audio are short: once a block, whole
        q_a, k_a, v_a = roped(xa, B["audio"], self.tab_audio)
        Qt, Kt, Vt = hm(q_t).contiguous(), hm(k_t).contiguous(), hm(v_t).contiguous()
        Ka, Va = hm(k_a).contiguous(), hm(v_a).contiguous()

        lse, part = [], []                                                       # the text reads the whole clip, a piece at a time:

        def text_reads(K, V):                                                    # each piece's share of the sum and its log weight
            logit = _bmm(Qt, K.transpose(1, 2)).float() * (HD ** -0.5)           # [heads, L, m]
            lse.append(torch.logsumexp(logit, -1))
            part.append(_bmm(torch.softmax(logit, -1).to(torch.bfloat16), V).float())

        text_reads(Kt, Vt)
        text_reads(Ka, Va)
        if self.Kb is None:
            self.Kb = torch.empty(HEADS, self.cap, HD, dtype=torch.bfloat16, device=dev)
            self.Vb = torch.empty(HEADS, self.cap, HD, dtype=torch.bfloat16, device=dev)
        Kb, Vb = self.Kb, self.Vb
        slots, ready, Q, short = [], 0, {}, None
        oa = torch.empty(2 * at, (HEADS * HD), dtype=torch.bfloat16, device=dev)
        for gi, (c0, c1) in enumerate(self.groups):
            lo, hi = self.span(c0, c1)
            free = [i for i, g in enumerate(slots) if g < lo]                    # a cell never comes back, so below lo means it has left
            while ready <= hi:
                f0, f1 = self.frames[ready]
                q, k, v = roped(xv[f0 * n:f1 * n], B["video"], self.tab_video[ready])
                g2 = ready // self.hop
                d0, d1 = self.groups[g2]
                s, e = self.audio[d0][0], self.audio[d1 - 1][1]
                if g2 not in Q:                                                  # a group's queries: its audio, then its video cells
                    Q[g2] = torch.empty(HEADS, 2 * (e - s) + (self.frames[d1 - 1][1] - self.frames[d0][0]) * n, HD, dtype=torch.bfloat16, device=dev)
                    Q[g2][:, :e - s] = hm(q_a[s:e])
                    Q[g2][:, e - s:2 * (e - s)] = hm(q_a[at + s:at + e])
                off = 2 * (e - s) + (f0 - self.frames[d0][0]) * n
                Q[g2][:, off:off + q.shape[0]] = hm(q)
                if self.partial and ready == last:
                    short = (hm(k).contiguous(), hm(v).contiguous())
                    text_reads(*short)
                else:
                    i = free.pop() if free else len(slots)
                    if i == len(slots):
                        slots.append(ready)
                    else:
                        slots[i] = ready
                    Kb[:, i * S_:(i + 1) * S_] = hm(k)
                    Vb[:, i * S_:(i + 1) * S_] = hm(v)
                    text_reads(Kb[:, i * S_:(i + 1) * S_], Vb[:, i * S_:(i + 1) * S_])
                del q, k, v
                ready += 1
            for i in sorted(free, reverse=True):                                 # a slot left empty: the last slot moves into it
                j = len(slots) - 1
                if i != j:
                    Kb[:, i * S_:(i + 1) * S_] = Kb[:, j * S_:(j + 1) * S_]
                    Vb[:, i * S_:(i + 1) * S_] = Vb[:, j * S_:(j + 1) * S_]
                    slots[i] = slots[j]
                slots.pop()
            s0, e1 = self.audio[lo][0], self.audio[hi][1]                        # the tail: text, the window's audio, a short last cell
            tail = [(Kt, Vt), (Ka[:, s0:e1], Va[:, s0:e1]), (Ka[:, at + s0:at + e1], Va[:, at + s0:at + e1])]
            if short is not None and hi == last:
                tail.append(short)
            mk = len(slots) * S_
            for tk, tv in tail:
                Kb[:, mk:mk + tk.shape[1]] = tk
                Vb[:, mk:mk + tk.shape[1]] = tv
                mk += tk.shape[1]
            Qg = Q.pop(gi)
            o = kernel(Qg, Kb[:, :mk], Vb[:, :mk])
            o = o.transpose(0, 1).reshape(Qg.shape[1], (HEADS * HD))
            s, e = self.audio[c0][0], self.audio[c1 - 1][1]
            oa[s:e] = o[:e - s]
            oa[at + s:at + e] = o[e - s:2 * (e - s)]
            r0, r1 = self.frames[c0][0] * n, self.frames[c1 - 1][1] * n
            mlp(o[2 * (e - s):], xv[r0:r1], B["video"], out=xv[r0:r1])        # its old rows were last read here, as the residual
            del o, Qg
        wts = torch.softmax(torch.stack(lse), 0).unsqueeze(-1)                   # [pieces, heads, L, 1]
        o_t = (wts * torch.stack(part)).sum(0).transpose(0, 1).reshape(L, (HEADS * HD)).to(torch.bfloat16)
        out = mlp(o_t, xt, B["text"]), mlp(oa, xa, B["audio"]), xv
        return out


def call_windowed(w, Cw, j, video_x, audio_x, context, kernel, reach):
    """`call`, each block run a group of cells at a time over its window (reach EVERY: over every key). The video stream is
    held once and brought in and out a chunk of rows at a time, so memory follows the window, not the clip."""
    seg, Bj = Cw["seg"], Cw["blocks"][j]
    _, _, lt, lh, lw = video_x.shape
    at = audio_x.shape[-1]
    if ("window", reach) not in Cw:
        Cw[("window", reach)] = Window(seg, lt, Cw["table"], reach)
    win = Cw[("window", reach)]
    pat = patchify(video_x.float())
    vid = torch.empty(pat.shape[0], w["video_patch_proj.weight"].shape[0], dtype=torch.bfloat16, device=pat.device)
    for r in range(0, pat.shape[0], ROWS):
        vid[r:r + ROWS] = F.linear(pat[r:r + ROWS], w["video_patch_proj.weight"], w["video_patch_proj.bias"])
    del pat
    aud = F.linear(audio_x[0].float().permute(1, 2, 0).reshape(2 * at, -1),
                   w["audio_patch_proj.weight"], w["audio_patch_proj.bias"]).to(torch.bfloat16)
    txt = context[0].to(torch.bfloat16).contiguous()
    for i in range(LAYERS):
        txt, aud, vid = win.block(w, f"blocks.{i}.", Bj[i], txt, aud, vid, kernel)
    res = {}
    for name, x, head in (("video", vid, "final_layer.video_out"), ("audio", aud, "final_layer.audio_out")):
        scale, shift = Cw["finals"][j][name]
        res[name] = torch.cat([F.linear((rms(x[r:r + ROWS], w["final_layer.norm.weight"]) * (1.0 + scale) + shift).float(),
                                        w[head + ".weight"], w[head + ".bias"]) for r in range(0, x.shape[0], ROWS)])
    del vid
    v = unpatchify(res["video"], lt, lh // 2, lw // 2)
    a = res["audio"].reshape(2, at, -1).permute(2, 0, 1).unsqueeze(0)
    return -v.to(video_x.dtype), -a.to(audio_x.dtype)


SPACED_ODDS = 1.0 / 16.0   # a call landing at odds (1 - sigma) / sigma no finer than this decides nothing under 4 tokens across


def _every_second(n):
    """every second position of n, both ends kept, so nothing is ever extrapolated"""
    return list(range(n)) if n <= 2 else sorted(set(range(0, n, 2)) | {n - 1})


def _lin_matrix(known, allp, device):
    """[len(allp), len(known)]: each position as the linear mix of the two known positions around it (a known one maps to itself)"""
    known, allp = torch.as_tensor(known, dtype=torch.float64), torch.as_tensor(allp, dtype=torch.float64)
    hi = torch.searchsorted(known, allp.contiguous()).clamp(1, len(known) - 1)
    lo = hi - 1
    wgt = ((allp - known[lo]) / (known[hi] - known[lo])).clamp(0, 1)
    m = torch.zeros(len(allp), len(known), dtype=torch.float64)
    r = torch.arange(len(allp))
    m[r, lo] = 1 - wgt
    m[r, hi] += wgt
    return m.float().to(device)


class Spaced:
    """A coarse call's tokens: every second video token in height and width, at its true position, every frame, with all
    of the text and audio. A skipped token keeps its own noise and state; its estimate of the clip is the linear
    interpolation, at true positions, of the evaluated tokens' estimates:
        g = x - sigma * velocity on the evaluated tokens,   g_all = interpolate(g),   velocity_all = (x - g_all) / sigma.
    Nothing is pooled and no noise is copied. Every second latent frame as well, or every fourth token, leaves a grey
    haze over the clip, so the spacing is 2 in height and width and no more."""
    def __init__(self, w, Cw, shape):
        L, lt, lh, lw, at = shape
        nh, nw = lh // 2, lw // 2
        dev = Cw["table"].device
        pos, seg = layout(L, lt, lh, lw, at)
        base = seg["video"][0]
        sh, sw = _every_second(nh), _every_second(nw)
        rows = torch.tensor([base + t * nh * nw + h * nw + x for t in range(lt) for h in sh for x in sw])
        table = rotary(torch.cat([pos[:base], pos[rows]]), w["rope.inv_freq"].float(), dev)
        self.Cw = dict(seg={"text": seg["text"], "audio": seg["audio"], "video": (base, base + len(rows))}, table=table,
                       blocks=Cw["blocks"], finals=Cw["finals"])
        ph, pw = [2 * i + d for i in sh for d in (0, 1)], [2 * i + d for i in sw for d in (0, 1)]
        self.ih, self.iw = torch.tensor(ph, device=dev), torch.tensor(pw, device=dev)
        self.mh, self.mw = _lin_matrix(ph, range(lh), dev), _lin_matrix(pw, range(lw), dev)
        self.tokens = len(rows)

    def velocity(self, w, j, sigma, xv, xa, text, attention, kernel=None):
        sub = xv.index_select(3, self.ih).index_select(4, self.iw)
        if kernel is None:
            mv, ma = call(w, self.Cw, j, sub.to(torch.bfloat16), xa.to(torch.bfloat16), text, attention=attention)
        else:                                                                    # a long clip: every key, a group of cells at a time
            mv, ma = call_windowed(w, self.Cw, j, sub.to(torch.bfloat16), xa.to(torch.bfloat16), text, kernel, EVERY)
        g = torch.einsum("bcthw,Hh,Ww->bctHW", sub - sigma * mv.float(), self.mh, self.mw)
        return (xv - g) / sigma, ma


def spaced_call(landing_sigma, lh, lw):
    """True when the call that lands on this sigma decides only structure 4 tokens across or coarser (and the grid has them)."""
    return landing_sigma > 0 and (1.0 - landing_sigma) / landing_sigma <= SPACED_ODDS * (1 + 1e-9) and min(lh // 2, lw // 2) >= 4


def walk(w, text, noise_v, noise_a, sigmas, log=print, step_cb=None, attention=None, spaced=False, window=False):
    """Each stream walks on its own sigma (audio's is the video's, shifted 12 -> 3), first order:
    x' = x + (sigma' - sigma) * velocity. Latents stay f32 between calls, in the streams' own units.
    spaced: the calls that decide only coarse structure (`spaced_call`) run on every second token (`Spaced`); 864x480 on the
    own-clock schedule: the first 4 of 10 calls on 4,144 of 14,985 video tokens, 0.8 s a call against 2.4-3.5 s.
    window: where the clip is longer than the window (9 cells = 153 frames at 864x480), the calls after the coarse ones read
    a window of fixed width (`Window`) and the coarse ones read every key a group of cells at a time. A clip the window covers
    runs as before."""
    sv = [float(s) for s in sigmas]
    sa = [float(time_shift_sigma(torch.tensor(s, dtype=torch.float64), SHIFT_V, SHIFT_A)) if s > 0 else 0.0 for s in sv]
    n = sum(1 for s in sv[:-1] if s > 0)
    shape = (text.shape[1],) + tuple(noise_v.shape[2:]) + (noise_a.shape[-1],)
    t0 = time.perf_counter()
    Cw = walk_constants(w, sv[:n], shape)
    coarse = [spaced and spaced_call(sv[j + 1], shape[2], shape[3]) for j in range(n)]
    sp = Spaced(w, Cw, shape) if any(coarse) else None
    early = [sv[j + 1] > 0 and (1.0 - sv[j + 1]) / sv[j + 1] <= SPACED_ODDS * (1 + 1e-9) for j in range(n)]   # the calls that lay the clip out
    kernel = KERNEL.get(attention or dense_attention) if window else None
    if kernel is not None:
        win = Cw[("window", REACH)] = Window(Cw["seg"], shape[1], Cw["table"], REACH)
        kernel = None if win.whole else kernel
    torch.cuda.synchronize(); log(f"walk constants for {n} sigmas: {time.perf_counter() - t0:.2f}s"
                                  + (f"; {sum(coarse)} calls on {sp.tokens} of {shape[1] * (shape[2] // 2) * (shape[3] // 2)} video tokens" if sp else "")
                                  + (f"; {n - sum(early)} calls through a window of {win.width} of the clip's {win.cells} cells" if kernel else ""))
    xv, xa = noise_v.float() * sv[0], noise_a.float() * sa[0]
    t0 = time.perf_counter()
    for j in range(n):
        if coarse[j]:
            mv, ma = sp.velocity(w, j, sv[j], xv, xa, text, attention, kernel)
        elif kernel is not None:
            mv, ma = call_windowed(w, Cw, j, xv.to(torch.bfloat16), xa.to(torch.bfloat16), text, kernel, EVERY if early[j] else REACH)
        else:
            mv, ma = call(w, Cw, j, xv.to(torch.bfloat16), xa.to(torch.bfloat16), text, attention=attention)
        xv = xv + (sv[j + 1] - sv[j]) * mv.float()
        xa = xa + (sa[j + 1] - sa[j]) * ma.float()
        if step_cb is not None:
            step_cb(j, n)
        if j in (0, 1, n - 1):
            torch.cuda.synchronize()
            log(f"  call {j}: done at {time.perf_counter() - t0:.1f}s, reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB")
    torch.cuda.synchronize(); log(f"walk: {n} calls in {time.perf_counter() - t0:.1f}s")
    return xv, xa
