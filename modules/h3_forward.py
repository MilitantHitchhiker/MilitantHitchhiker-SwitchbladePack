"""H3 DiT forward, standalone: reads the pruned int8-convrot checkpoint directly.

Everything that does not depend on the call (positions, rotary table, modulation curves) is a
function of shape and sigma alone and is built once; the per-call work is the 50 blocks.
Linears run in the weights' own format (int8, convrot groups of 256) through comfy_kitchen's GEMM.
"""
import json
import math
import queue
import struct
import subprocess
import threading
import time
import torch
import torch.nn.functional as F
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


# ---------------------------------------------------------------- the weights stay in their file
_DTYPE = {"I8": torch.int8, "U8": torch.uint8, "I16": torch.int16, "I32": torch.int32, "I64": torch.int64,
          "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64}
READERS = 3                 # threads reading the file onto the card
SLACK = 2.1                 # at its peak the walk has `working_bytes` in use, and ComfyUI's allocator (cudaMallocAsync) holds SLACK x that less 0.9 GiB:
RESERVE = 13 * 2 ** 26      # 2.8 GiB held for 1.8 in use at 864x480, 6.7 for 3.6 at 1344x768. RESERVE is that -0.9, and 1.7 GiB of the card left free:
                            # under Windows the walk slows once all programs together hold about 22.8 of a 4090's 24 GiB (its memory starts
                            # moving out to system memory; brim-full, a 5 s clip takes 57 s for 18), and other programs' share moves while it runs


def card_free(device):
    """Bytes of the card that no program holds. Under Windows PyTorch's own figure leaves out what other programs hold (it
    reads the same with 1 GiB or 2.4 GiB of them on the card), so the driver's count is asked first."""
    free, total = torch.cuda.mem_get_info(device)
    try:
        return min(free, total - torch.cuda.device_memory_used(device))          # NVML, where its Python module is installed
    except Exception:
        pass
    try:
        i = device.index if device.index is not None else torch.cuda.current_device()
        out = subprocess.run(["nvidia-smi", "-i", str(i), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return min(free, total - int(out.strip().splitlines()[0]) * 2 ** 20)
    except Exception:
        return free


def file_index(path):
    """a safetensors file's index: name -> (dtype, shape, first byte, bytes)"""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    return {k: (_DTYPE[v["dtype"]], tuple(v["shape"]), 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
            for k, v in head.items() if k != "__metadata__"}


_LOADING = {}


def _loading_stream(device):
    """The one stream every read copies on. The card's memory is pooled by stream: a tensor made under this one never takes
    memory the walk has just freed, which work the walk queued may still be reading or writing."""
    key = str(device)
    if key not in _LOADING:
        _LOADING[key] = torch.cuda.Stream(device)
    return _LOADING[key]


class _Readers:
    """Threads that read tensors out of the file into page-locked memory and copy them to the card on the loading stream,
    so the reading overlaps whatever the walk is running on the card.
    put(name, begun, done): begun(name) is asked just before the read and answers False (skip it), True (into a new tensor)
    or the tensor to write into; then done(name, tensor | error | None)."""
    def __init__(self, path, index, device, count=READERS):
        self.path, self.index, self.device = path, index, device
        self.stream, self.used_on = _loading_stream(device), torch.cuda.default_stream(device)
        self.largest = max(v[3] for v in index.values())
        self.jobs = queue.SimpleQueue()
        self.threads = [threading.Thread(target=self._run, daemon=True) for _ in range(count)]
        for t in self.threads:
            t.start()

    def put(self, key, begun, done):
        self.jobs.put((key, begun, done))

    def close(self):
        for _ in self.threads:
            self.jobs.put(None)

    def _run(self):
        buf = view = f = None
        while True:
            job = self.jobs.get()
            if job is None:
                break
            key, begun, done = job
            out = None
            try:
                into = begun(key)
                if into is not False:
                    if buf is None:
                        buf = torch.empty(self.largest, dtype=torch.uint8, pin_memory=True)
                        view = memoryview(buf.numpy())
                        f = open(self.path, "rb", buffering=0)
                    dtype, shape, start, size = self.index[key]
                    f.seek(start)
                    got = 0
                    while got < size:
                        r = f.readinto(view[got:size])
                        if not r:
                            raise EOFError(f"{self.path} ends inside {key}")
                        got += r
                    with torch.cuda.stream(self.stream):
                        out = torch.empty(shape, dtype=dtype, device=self.device) if into is True else into
                        out.copy_(buf[:size].view(dtype).view(shape), non_blocking=True)
                    if into is True:
                        out.record_stream(self.used_on)                         # the walk reads it there: once freed, its memory waits for that work
                    self.stream.synchronize()                                   # the buffer is free again and the tensor whole
            except BaseException as e:
                out = e
            done(key, out)
            del out, job, begun, done
        if f is not None:
            f.close()
        del buf, view
        if hasattr(torch._C, "_host_emptyCache"):
            torch._C._host_emptyCache()                                         # the page-locked buffer goes back to the system


def read_tensors(path, want, device="cuda"):
    """the file's tensors whose names `want` accepts, read straight to the card"""
    index = {k: v for k, v in file_index(path).items() if want(k)}
    out, cv = {}, threading.Condition()

    def done(key, got):
        with cv:
            out[key] = got
            cv.notify_all()

    readers = _Readers(path, index, device)
    for k in index:
        readers.put(k, lambda key: True, done)
    with cv:
        while len(out) < len(index):
            cv.wait()
    readers.close()
    for v in out.values():
        if isinstance(v, BaseException):
            raise v
    return out


def _block_of(key):
    return int(key[7:key.index(".", 7)])


FILE, READING, CARD, LEAVING = range(4)   # a block's weights: in the file, on their way to the card, on it, on their way but no longer wanted


class Weights:
    """H3's weights, left in their file. A block's tensors go to the card when the walk is about to reach the block, read by
    threads that run ahead of it, so no call waits for 18 GB to be copied first. As many blocks as fit beside the walk's own
    working memory (`settle`) then stay on the card. On a clip too large for all 50, the rest pass through the card on every
    call, each read while the block before it runs, into the tensors of the one the walk has left: every block has the same
    shapes, so nothing is allocated or freed during the walk."""
    def __init__(self, path, device="cuda"):
        self.path, self.device = path, torch.device(device)
        self.index = {k: v for k, v in file_index(path).items()
                      if not k.endswith("comfy_quant") and not k.startswith(("token_refiner.", "condition_proj."))}
        self.blocks = [[] for _ in range(LAYERS)]
        for k in self.index:
            if k.startswith("blocks."):
                self.blocks[_block_of(k)].append(k)
        self.block_bytes = max(sum(self.index[k][3] for k in b) for b in self.blocks)
        self.t = {}
        self.cv = threading.Condition()
        self.state = [FILE] * LAYERS
        self.left = [0] * LAYERS             # per block: reads asked for and not yet answered
        self.keep, self.cur, self.error, self.readers = LAYERS, -1, None, None
        self.flying, self.closed = 0, False  # bytes a reader has taken on the card for a tensor not yet handed over
        self.spare, self.fresh = {}, set()   # (dtype, shape) -> tensors of blocks the walk has left; reads now filling a new tensor
        rest = [k for k in self.index if not k.startswith("blocks.")]   # tables, patch and output projections: a few MB
        self.pending = len(rest)
        with self.cv:
            for k in rest:
                self._put(k)
            while self.pending and self.error is None:
                self.cv.wait()
            self._check()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def close(self):
        """off the card, and nothing more is read"""
        with self.cv:
            self.closed = True
            self.t.clear()
            self.spare.clear()
            if self.readers is not None:
                self.readers.close()
                self.readers = None
            self.cv.notify_all()

    def __getitem__(self, k):
        if self.keep < LAYERS and k.startswith("blocks."):                  # some blocks pass through: follow the walk
            i = _block_of(k)
            if i != self.cur:
                self.cur = i
                if i > self.keep or i == 0:                                  # a block that passed through is about to be dropped: the card first finishes the work
                    torch.cuda.current_stream(self.device).synchronize()    # queued on it, so its memory is free for the next one's weights
                with self.cv:
                    self._turn(i)
        t = self.t.get(k)
        return t if t is not None else self._wait(k)

    def ahead(self):
        """start reading the blocks that stay on the card, before anything asks for them"""
        with self.cv:
            for i in range(self.keep):
                self._ask(i)

    def settle(self, working):
        """`working`: the bytes of the card the walk needs for itself. Returns how many blocks stay on the card."""
        with self.cv:
            held = self.flying + sum(self.index[k][3] for k in self.t)
            room = card_free(self.device) + torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device) + held
            fit = int((room - SLACK * working - RESERVE) // self.block_bytes)
            self.keep = LAYERS if fit >= LAYERS else max(0, fit - 2)        # of the blocks that pass through, two are on the card at a time: the one in use and the next
            if self.keep < LAYERS:
                torch.cuda.synchronize(self.device)
                for i in range(self.keep, LAYERS):
                    self._drop(i)
                self.spare.clear()                                          # all but the two that pass go back to the card, for the walk to take
                torch.cuda.empty_cache()
            for i in range(self.keep):
                self._ask(i)
            self.cur = -1
        return self.keep

    # ---- below: with self.cv held
    def _check(self):
        if self.error is not None:
            raise RuntimeError(f"reading {self.path}: {self.error!r}") from self.error
        if self.closed:
            raise RuntimeError("these weights were closed")

    def _put(self, key):
        if self.readers is None:
            self.readers = _Readers(self.path, self.index, self.device)
        self.readers.put(key, self._begun, self._arrived)

    def _ask(self, i):
        if self.state[i] == FILE:
            self.state[i], self.left[i] = READING, len(self.blocks[i])
            for k in self.blocks[i]:
                self._put(k)
        elif self.state[i] == LEAVING:                                       # wanted again: what was skipped is asked for when its reads have answered
            self.state[i] = READING

    def _spare(self, key, t):
        self.spare.setdefault(self.index[key][:2], []).append(t)

    def _drop(self, i):
        """Only once the card has finished the work queued on block i: its tensors are the next block's to be written into."""
        if self.state[i] in (CARD, READING):
            for k in self.blocks[i]:
                t = self.t.pop(k, None)
                if t is not None:
                    self._spare(k, t)
            self.state[i] = FILE if self.state[i] == CARD else LEAVING

    def _turn(self, i):
        """the walk is on block i: of the blocks that pass through, only i and the next one it will reach are on the card"""
        nxt = max(i + 1, self.keep)
        if nxt >= LAYERS:
            nxt = self.keep
        want = [i, nxt] if i >= self.keep else [nxt]
        for j in range(self.keep, LAYERS):
            if j not in want:
                self._drop(j)
        for j in want:
            self._ask(j)

    def _wait(self, k):
        with self.cv:
            self._check()
            if k.startswith("blocks."):
                i = _block_of(k)
                if self.state[i] in (FILE, LEAVING):
                    if i < self.keep:
                        for j in range(self.keep):
                            self._ask(j)
                    else:
                        self._turn(i)
                while self.state[i] != CARD and self.error is None and not self.closed:
                    self.cv.wait()
                self._check()
            return self.t[k]

    def _begun(self, key):                   # on a reader's thread: is this read still wanted, and where does it go
        with self.cv:
            if self.closed or (key.startswith("blocks.") and self.state[_block_of(key)] == LEAVING):
                return False
            spares = self.spare.get(self.index[key][:2])
            if spares:
                return spares.pop()
            self.flying += self.index[key][3]
            self.fresh.add(key)
            return True

    def _arrived(self, key, got):            # on a reader's thread: a tensor, an error, or None for a read that was skipped
        with self.cv:
            if key in self.fresh:
                self.fresh.discard(key)
                self.flying -= self.index[key][3]
            if isinstance(got, BaseException):
                self.error = got
            elif self.closed:
                pass
            elif not key.startswith("blocks."):
                self.t[key] = got
                self.pending -= 1
            else:
                i = _block_of(key)
                if got is not None and self.state[i] == READING:
                    self.t[key] = got
                elif got is not None:                                        # read for a block no longer wanted: the tensor is a spare
                    self._spare(key, got)
                self.left[i] -= 1
                if self.left[i] == 0:
                    missing = [k for k in self.blocks[i] if k not in self.t]
                    if self.state[i] == LEAVING:
                        for k in self.blocks[i]:
                            t = self.t.pop(k, None)
                            if t is not None:
                                self._spare(k, t)
                        self.state[i] = FILE
                    elif missing:                                            # dropped and wanted again while its reads were out
                        self.left[i] = len(missing)
                        for k in missing:
                            self._put(k)
                    else:
                        self.state[i] = CARD
                if self.keep == LAYERS and all(s == CARD for s in self.state) and self.readers is not None:
                    self.readers.close()                                     # everything is on the card: the threads and their buffers go
                    self.readers = None
            self.cv.notify_all()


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

SPARSE_ROWS = 12288   # under this many rows the every-key kernel is the faster one (Comfy Kitchen's own figure for its sparse kernel)


def sparse_attention(q, k, v, block, seg):
    """Comfy Kitchen's block-sparse kernel (`sol_attn`), which ComfyUI's 'Model Sparse Attention' node runs on H3, at that
    node's settings. Keys lie in blocks of 64 rows, as the clip has them. Every 64 queries score the blocks by their mean
    key and read key by key the blocks that clear 1.3 sigmas of those scores, the blocks either side of their own, and the
    256 highest-scoring single keys outside those; every other block they read as one pooled key, so the whole clip stays
    in the softmax. The words and sound ahead of the clip are read key by key by every query, and as queries they read
    every key themselves: on H3's own rows at 1344x768 the words came out 0.14 to 0.48 off the exact read otherwise. The
    clip's rows are 0.05 to 0.16 off it in the calls after the ones that lay the clip out and 0.07 to 0.20 in those. The
    last block reads every key through the INT8 kernel: its scores run to the thousands, and there the sound rows were
    0.07 off through this kernel against 0.02."""
    if block == LAYERS - 1:
        return int8_attention(q, k, v, block, seg)
    ahead = -(-seg["video"][0] // 64)
    return ck.sol_attn(q[None], k[None], v[None], tau=1.3, sink_blocks=[0, ahead], sink_q=[0, ahead], token_aug=256)[0]


SPARSE = {int8_attention: sparse_attention}   # the walk's attention to its sparse form, where the card and Comfy Kitchen have the kernel


# ================================================================ our form: resolved once per walk, remainder per call
SEGS = ("text", "audio", "video")


class _AtSigma:
    def __init__(self, of, j):
        self.of, self.j = of, j

    def __getitem__(self, i):
        return self.of.block(i)[self.j]


class BlockConstants:
    """[j][i]: block i's modulation at sigma j, folded into its GEMMs. A block's are resolved, for every sigma at once, the
    first time the walk reaches the block, so the first call runs while the weights behind it are still on their way to the card."""
    def __init__(self, w, per_sigma, rows):
        self.w, self.per_sigma, self.rows, self.got = w, per_sigma, rows, [None] * LAYERS

    def __getitem__(self, j):
        return _AtSigma(self, j)

    def block(self, i):
        if self.got[i] is None:
            self.got[i] = self.resolve(i)
        return self.got[i]

    def resolve(self, i):
        w, rows, n = self.w, self.rows, len(self.per_sigma)
        p = f"blocks.{i}."
        mods = [block_mod(w, i, te) for te, _ in self.per_sigma]     # per sigma: 6 x [rows, H]
        sh1 = torch.stack([mods[j][0][rows[j][k]] for j in range(n) for k in SEGS])
        sh2 = torch.stack([mods[j][3][rows[j][k]] for j in range(n) for k in SEGS])
        Wq = _deq(w[p + "attn.qkv_proj.weight"], w[p + "attn.qkv_proj.weight_scale"], 256, 0)
        bq = (sh1 @ Wq.t()).to(torch.bfloat16); del Wq
        W1 = _deq(w[p + "mlp.fc1.weight"], w[p + "mlp.fc1.weight_scale"], 256, 0)
        b1 = (sh2 @ W1.t()).to(torch.bfloat16); del W1
        n1, n2 = w[p + "norm1.weight"].float(), w[p + "norm2.weight"].float()
        out = []
        for j in range(n):
            sh1_, sc1, g1, sh2_, sc2, g2 = mods[j]
            d = {}
            for s, k in enumerate(SEGS):
                r = rows[j][k]
                d[k] = dict(n1=(n1 * (1 + sc1[r])).to(torch.bfloat16).contiguous(),
                            bq=bq[j * 3 + s].contiguous(), g1=g1[r].to(torch.bfloat16).contiguous(),
                            n2=(n2 * (1 + sc2[r])).to(torch.bfloat16).contiguous(),
                            b1=b1[j * 3 + s].contiguous(), g2=g2[r].to(torch.bfloat16).contiguous())
            out.append(d)
        return out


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
    blocks = BlockConstants(w, per_sigma, rows)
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
    t = read_tensors(path, lambda k: k.startswith(("token_refiner.", "condition_proj.")) and not k.endswith("comfy_quant"), device)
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
# clip out (those landing at odds 1/16 or less, `LAYOUT_ODDS`) still read the whole clip: with them on the window too, a 10 s
# clip drifted and grew a second boat by 8 s; with them reading the whole clip it kept the layout of the every-key clip at
# every time looked at. Either kind of launch goes through the sparse kernel where it has the keys for it (`sparse_kernel`). Those calls once ran on every second token in height and width as well. At 1344x768 that marked the picture
# (pale streaks; a pale fan with only the calls at 1/32 or less thinned), so every call is on every token.
CELL = 5                         # H3's own time cell: 5 latent frames = 17 frames
AUDIO_STEPS = 17 * 40.0 / 24.0   # audio latent steps in one cell (40 a second)
REACH = 3                        # a cell reads at least 3 cells either side of itself: 7 cells = 119 frames, the shortest clip H3 is trained on
REQUANT = 2660                   # the INT8 kernel prepares a key for a launch in the time it attends 2,660 queries to it (base20, 4090)
EVERY = (10 ** 6, 6)             # (reach, cells of queries a launch): the whole clip, through the same block


def int8_kernel(q, k, v, place):
    """[m, heads, dim] queries against [M, heads, dim] keys and values through Comfy Kitchen's INT8 kernel"""
    return ck.int8_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])[0].transpose(0, 1)


def dense_kernel(q, k, v, place):
    out = torch.empty_like(q)
    kh, vh = k.transpose(0, 1)[None], v.transpose(0, 1)[None]
    for r in range(0, q.shape[0], 1024):
        out[r:r + 1024] = F.scaled_dot_product_attention(q[r:r + 1024].transpose(0, 1)[None], kh, vh)[0].transpose(0, 1)
    return out


def sparse_kernel(q, k, v, place):
    """`sparse_attention` on a window. place: the key row the first query is, how many of the keys are the clip's, how many of
    the queries are. The clip's keys come first, in the clip's order, and its queries are a run of them, so every query has
    the blocks either side of its own; the text and sound behind them are read key by key by every query, and the sound
    rows, which come last among the queries, read every key themselves."""
    at, clip, m = place
    return ck.sol_attn(q[None], k[None], v[None], tau=1.3, sink_blocks=[clip // 64, -(-k.shape[0] // 64)],
                       sink_q=[m // 64, -(-q.shape[0] // 64)], token_aug=256, q_offset=at)[0]


KERNEL = {int8_attention: int8_kernel, dense_attention: dense_kernel}   # the walk's attention to its launch on a window


def _bmm(a, b):
    try:
        return torch.bmm(a, b)
    except RuntimeError:
        return torch.bmm(a.float(), b.float())


def spare_cells(width, hop):
    """Cells of room a window's buffer has past its width. The cells lie in the clip's order and each new one goes in behind
    the last, so the window slides along the buffer; when the room is used up the cells held move to its front."""
    return max(hop, width // 2)


def window_plan(lt, slot, reach):
    """(cells, hop, width) for a clip of lt latent frames whose whole cell is `slot` tokens"""
    cells = (lt + CELL - 1) // CELL
    if isinstance(reach, tuple):                                                 # (reach, hop): every key, a group of hop cells at a time
        reach, hop = reach
    else:
        hop = max(1, round(math.sqrt(2 * reach * REQUANT / slot)))
    return cells, hop, 2 * reach + hop


ROW = 86 * 1024     # the plain call's own bytes on the card for each row (q|k|v, the attention's output and the kernel's int8 copies), on top of
BASE = 2 ** 29      # the chunked GEMMs' buffers: peaks of 1.78 GiB at 15.6k rows and 3.60 at 37.9k
FOLD = 5 * 2 ** 27  # a block's qkv then fc1 weights as f32, while its constants are resolved in the first call


def working_bytes(shape, window=False, every_first=False):
    """The card memory a walk of this shape has in use at its peak, weights aside: what `Weights.settle` makes room for.
    shape = (L, lt, lh, lw, at). every_first: the walk opens with calls that read every key of a clip longer than the window.
    The window's terms were set against the peaks seen at 864x480 (2.13 / 2.46 / 3.46 GiB here for 2.15 / 2.40 / 3.23 at
    10 / 15 / 30 s), the every-key terms when those calls ran on a quarter of the tokens."""
    L, lt, lh, lw, at = shape
    n = (lh // 2) * (lw // 2)
    N, tail, slot = lt * n, L + 2 * at, CELL * n
    kv = 2 * HEADS * HD * 2                                                      # a key and its value, as a window holds them
    cells, hop, width = window_plan(lt, slot, REACH)
    if not window or cells <= width:
        fine = first = BASE + (N + tail) * ROW
    else:
        fine = (N * HIDDEN * 4 + (width * slot + tail) * (kv + 25 * 1024) + spare_cells(width, hop) * slot * kv
                + hop * slot * 70 * 1024 + slot * 45 * 1024)
        first = N * kv + N * (HIDDEN * 4 + 25 * 1024) + (6 * N // cells) * 70 * 1024   # every key and value, the stream, a launch
    return max(fine, (first if every_first else fine) + FOLD)


class Window:
    """One layout's cells and groups, their rotary rows, and the block that runs over them.
    Queries go to the kernel a group of `hop` cells at a time against one window of 2 reach + hop cells, so every cell has
    at least `reach` cells either side. The window's keys lie in the clip's order, as rows of [heads, dim], which is how the
    sparse kernel needs them. hop is where the every-key kernel's two costs balance: pairs grow with the window, key
    preparation falls with the hop, so hop = sqrt(2 reach REQUANT / tokens in a cell)."""
    def __init__(self, seg, lt, table, reach):
        L = seg["text"][1]
        a0, a1 = seg["audio"]
        at = (a1 - a0) // 2
        vb, ve = seg["video"]
        n = (ve - vb) // lt
        self.slot = CELL * n                                                     # tokens of a whole cell's video
        cells, self.hop, self.width = window_plan(lt, self.slot, reach)
        self.L, self.at, self.n, self.lt, self.cells = L, at, n, lt, cells
        self.reach = reach[0] if isinstance(reach, tuple) else reach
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
        self.tail = L + 2 * amax + (short if self.partial else 0)                # what lies behind the window's cells: a short last cell, text, sound
        self.spare = 0 if self.whole else spare_cells(self.width, self.hop)
        self.keys = min(self.width, cells) * self.slot + self.tail               # the most keys a launch reads
        self.cap = self.keys + self.spare * self.slot
        self.Kb = self.Vb = None                                                 # the window's keys and values, [rows, heads, dim], as the kernel reads them

    def span(self, c0, c1):
        """the cells the group [c0, c1) reads: `width` of them, reach either side, held at that width where the clip ends"""
        lo = max(0, min(c0 - self.reach, self.cells - self.width))
        return lo, min(self.cells - 1, lo + self.width - 1)

    def block(self, w, p, B, xt, xa, xv, kernel):
        L, at, n, S_, last = self.L, self.at, self.n, self.slot, self.cells - 1
        dev = xv.device
        qw, kw = w[p + "attn.q_norm.weight"], w[p + "attn.k_norm.weight"]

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
        Qt = q_t.transpose(0, 1).contiguous()                                    # [heads, L, dim]

        lse, part = [], []                                                       # the text reads the whole clip, a piece at a time:

        def text_reads(K, V):                                                    # each piece's share of the sum and its log weight
            logit = _bmm(Qt, K.permute(1, 2, 0)).float() * (HD ** -0.5)          # [heads, L, m]
            lse.append(torch.logsumexp(logit, -1))
            part.append(_bmm(torch.softmax(logit, -1).to(torch.bfloat16), V.transpose(0, 1)).float())

        text_reads(k_t, v_t)
        text_reads(k_a, v_a)
        if self.Kb is None:
            self.Kb = torch.empty(self.cap, HEADS, HD, dtype=torch.bfloat16, device=dev)
            self.Vb = torch.empty(self.cap, HEADS, HD, dtype=torch.bfloat16, device=dev)
        Kb, Vb = self.Kb, self.Vb
        first, at0, end, ready, Q, short = 0, 0, 0, 0, {}, None                  # the first cell held and its row, the row past the last, the next cell to come
        oa = torch.empty(2 * at, (HEADS * HD), dtype=torch.bfloat16, device=dev)
        for gi, (c0, c1) in enumerate(self.groups):
            lo, hi = self.span(c0, c1)
            at0, first = at0 + (lo - first) * S_, lo                             # a cell never comes back, so those below lo have left
            while ready <= hi:
                f0, f1 = self.frames[ready]
                q, k, v = roped(xv[f0 * n:f1 * n], B["video"], self.tab_video[ready])
                g2 = ready // self.hop
                d0, d1 = self.groups[g2]
                s, e = self.audio[d0][0], self.audio[d1 - 1][1]
                if g2 not in Q:                                                  # a group's queries: its video cells, then its audio
                    m = (self.frames[d1 - 1][1] - self.frames[d0][0]) * n
                    Q[g2] = torch.empty(m + 2 * (e - s), HEADS, HD, dtype=torch.bfloat16, device=dev)
                    Q[g2][m:m + e - s] = q_a[s:e]
                    Q[g2][m + e - s:] = q_a[at + s:at + e]
                off = (f0 - self.frames[d0][0]) * n
                Q[g2][off:off + q.shape[0]] = q
                if self.partial and ready == last:
                    short = (k.contiguous(), v.contiguous())
                    text_reads(*short)
                else:
                    if end + S_ + self.tail > self.cap:                          # no room behind the last cell: the cells held move to the front,
                        assert at0 >= S_                                         # one at a time, each to rows wholly ahead of its own
                        for c in range((end - at0) // S_):
                            Kb[c * S_:(c + 1) * S_] = Kb[at0 + c * S_:at0 + (c + 1) * S_]
                            Vb[c * S_:(c + 1) * S_] = Vb[at0 + c * S_:at0 + (c + 1) * S_]
                        at0, end = 0, end - at0
                    Kb[end:end + S_] = k
                    Vb[end:end + S_] = v
                    text_reads(Kb[end:end + S_], Vb[end:end + S_])
                    end += S_
                del q, k, v
                ready += 1
            s0, e1 = self.audio[lo][0], self.audio[hi][1]                        # behind the cells: a short last cell, then text and the window's audio
            ends = short is not None and hi == last
            tail = ([short] if ends else []) + [(k_t, v_t), (k_a[s0:e1], v_a[s0:e1]), (k_a[at + s0:at + e1], v_a[at + s0:at + e1])]
            mk = end
            for tk, tv in tail:
                Kb[mk:mk + tk.shape[0]] = tk
                Vb[mk:mk + tk.shape[0]] = tv
                mk += tk.shape[0]
            Qg = Q.pop(gi)
            s, e = self.audio[c0][0], self.audio[c1 - 1][1]
            m = Qg.shape[0] - 2 * (e - s)
            clip = end - at0 + (short[0].shape[0] if ends else 0)
            o = kernel(Qg, Kb[at0:mk], Vb[at0:mk], ((c0 - lo) * S_, clip, m)).reshape(Qg.shape[0], (HEADS * HD))
            oa[s:e] = o[m:m + e - s]
            oa[at + s:at + e] = o[m + e - s:]
            r0, r1 = self.frames[c0][0] * n, self.frames[c1 - 1][1] * n
            mlp(o[:m], xv[r0:r1], B["video"], out=xv[r0:r1])                     # its old rows were last read here, as the residual
            del o, Qg
        wts = torch.softmax(torch.stack(lse), 0).unsqueeze(-1)                   # [pieces, heads, L, 1]
        o_t = (wts * torch.stack(part)).sum(0).transpose(0, 1).reshape(L, (HEADS * HD)).to(torch.bfloat16)
        out = mlp(o_t, xt, B["text"]), mlp(oa, xa, B["audio"]), xv
        return out


def call_windowed(w, Cw, j, video_x, audio_x, context, kernel, reach, last=None):
    """`call`, each block run a group of cells at a time over its window (reach EVERY: over every key). The video stream is
    held once and brought in and out a chunk of rows at a time, so memory follows the window, not the clip.
    last: the launch of the last block, where it is another."""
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
        txt, aud, vid = win.block(w, f"blocks.{i}.", Bj[i], txt, aud, vid, last if last is not None and i == LAYERS - 1 else kernel)
    res = {}
    for name, x, head in (("video", vid, "final_layer.video_out"), ("audio", aud, "final_layer.audio_out")):
        scale, shift = Cw["finals"][j][name]
        res[name] = torch.cat([F.linear((rms(x[r:r + ROWS], w["final_layer.norm.weight"]) * (1.0 + scale) + shift).float(),
                                        w[head + ".weight"], w[head + ".bias"]) for r in range(0, x.shape[0], ROWS)])
    del vid
    v = unpatchify(res["video"], lt, lh // 2, lw // 2)
    a = res["audio"].reshape(2, at, -1).permute(2, 0, 1).unsqueeze(0)
    return -v.to(video_x.dtype), -a.to(audio_x.dtype)


LAYOUT_ODDS = 1.0 / 16.0   # a call landing at odds (1 - sigma) / sigma no finer than this lays the clip out: on a clip longer than
                           # the window it reads the whole clip


def walk(w, text, noise_v, noise_a, sigmas, log=print, step_cb=None, attention=None, window=False):
    """Each stream walks on its own sigma (audio's is the video's, shifted 12 -> 3), first order:
    x' = x + (sigma' - sigma) * velocity. Latents stay f32 between calls, in the streams' own units. Every call is on
    every token.
    window: where the clip is longer than the window (9 cells = 153 frames at 864x480), the calls after the ones that lay the
    clip out (`LAYOUT_ODDS`) read a window of fixed width (`Window`), and those read the whole clip a group of cells at a
    time. A clip the window covers runs as the plain call.
    With the INT8 attention, every launch on `SPARSE_ROWS` keys or more reads the blocks of keys it routes to key by key and
    the rest pooled (`sparse_attention`, `sparse_kernel`), in all but the last block."""
    sv = [float(s) for s in sigmas]
    sa = [float(time_shift_sigma(torch.tensor(s, dtype=torch.float64), SHIFT_V, SHIFT_A)) if s > 0 else 0.0 for s in sv]
    n = sum(1 for s in sv[:-1] if s > 0)
    shape = (text.shape[1],) + tuple(noise_v.shape[2:]) + (noise_a.shape[-1],)
    t0 = time.perf_counter()
    early = [sv[j + 1] > 0 and (1.0 - sv[j + 1]) / sv[j + 1] <= LAYOUT_ODDS * (1 + 1e-9) for j in range(n)]   # the calls that lay the clip out
    kept = w.settle(working_bytes(shape, window, early[0])) if hasattr(w, "settle") else LAYERS
    if kept < LAYERS:
        log(f"{LAYERS - kept} of the {LAYERS} blocks' weights pass through the card on every call; the clip needs the room")
    Cw = walk_constants(w, sv[:n], shape)
    kernel = KERNEL.get(attention or dense_attention) if window else None
    if kernel is not None:
        win = Cw[("window", REACH)] = Window(Cw["seg"], shape[1], Cw["table"], REACH)
        kernel = None if win.whole else kernel
    rows = Cw["seg"]["video"][1]
    has = attention in SPARSE and getattr(ck, "sol_attn_is_available", lambda device: False)(noise_v.device)   # without the kernel, every key
    sparse = SPARSE[attention] if has and kernel is None and rows >= SPARSE_ROWS else None
    routed = {EVERY: has and rows >= SPARSE_ROWS, REACH: has and win.keys >= SPARSE_ROWS} if kernel is not None else {}
    torch.cuda.synchronize(); log(f"walk laid out for {n} sigmas: {time.perf_counter() - t0:.2f}s"
                                  + (f"; {sum(early)} calls read the whole clip, {n - sum(early)} a window of {win.width} of its {win.cells} cells" if kernel else "")
                                  + ("; a launch reads its routed blocks of keys key by key and the rest pooled" if sparse or any(routed.values()) else ""))
    xv, xa = noise_v.float() * sv[0], noise_a.float() * sa[0]
    t0 = time.perf_counter()
    for j in range(n):
        if kernel is not None:
            reach = EVERY if early[j] else REACH
            mv, ma = call_windowed(w, Cw, j, xv.to(torch.bfloat16), xa.to(torch.bfloat16), text,
                                   sparse_kernel if routed[reach] else kernel, reach, last=kernel if routed[reach] else None)
        else:
            mv, ma = call(w, Cw, j, xv.to(torch.bfloat16), xa.to(torch.bfloat16), text, attention=sparse or attention)
        xv = xv + (sv[j + 1] - sv[j]) * mv.float()
        xa = xa + (sa[j + 1] - sa[j]) * ma.float()
        if step_cb is not None:
            step_cb(j, n)
        if kernel is not None and j + 1 < n and early[j] and not early[j + 1]:
            Cw.pop(("window", EVERY), None)      # the whole-clip calls are over: their keys and values leave the card
        if j == 0 or (kernel is not None and j + 1 < n and early[j] != early[j + 1]):
            torch.cuda.empty_cache()             # what the weights' arrival and the constants left pooled goes back to the card, and so do the
                                                 # every-key calls' buffers before the window's calls take theirs, which are other sizes
        if j in (0, 1, n - 1):
            torch.cuda.synchronize()
            log(f"  call {j}: done at {time.perf_counter() - t0:.1f}s, reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB")
    torch.cuda.synchronize(); log(f"walk: {n} calls in {time.perf_counter() - t0:.1f}s")
    return xv, xa
