"""H3 fast decode: H3's video VAE decoder with its tiles combined inside each block.

ComfyUI's decode cuts the latent into overlapping tiles (16 x 16 tokens, over chunks of 7 latent frames: a cell of 5
and the next 2), runs all 36 blocks of the decoder on every tile on its own, and cross-fades the finished pixels
across the overlaps. So every token goes through every block once for each tile that holds it: 3.3 times at 864x480.

This node uses the same tiles, the same global rows and the same cross-fade weights, but applies the cross-fade to
each block's attention output instead of to the pixels. Attention is the only step that depends on which tile a token
is in. So one stream is kept for the clip: q, k, v are made once per token, every tile attends within itself exactly
as ComfyUI's does, a token's attention output is the cross-fade of what its tiles gave it, and the out-projection and
MLP (nine tenths of a block) run once per token.

The picture is close to VAE Decode's, not identical. A latent this does not cover (a still, another VAE, a clip too
long for the card) goes to ComfyUI's own decode."""
import torch
import comfy.model_management as mm
import comfy.ops
import comfy.utils

CELL = 5       # latent frames in H3's time cell (17 frames); the first of a cell keeps one of its four frames
CHUNK = 7      # latent frames a tile spans: a cell and the 2 after it
ROWS = 16384   # rows a linear launch
MAXB = 16      # tiles an attention launch


def axis_weights(fsm, tokens):
    """ComfyUI's cross-fade along one axis, per token: (first token of each tile, tokens a tile, weights [tiles, tokens]).
    It blends tile k into what is already there with a ramp over their whole overlap, one tile after another."""
    r = fsm.vae_ratio
    starts, lens, overlaps = fsm.split_tiles(tokens * r)
    u = torch.arange(tokens * r, dtype=torch.float64)
    ramp = [torch.ones_like(u)] + [((u - s) / o).clamp(0, 1) for s, o in zip(starts[1:], overlaps)]
    w = []
    for k in range(len(starts)):
        wk = ramp[k].clone()
        for m in range(k + 1, len(starts)):
            wk = wk * (1 - ramp[m])
        w.append(wk.view(tokens, r).mean(1))
    return [s // r for s in starts], lens[0] // r, torch.stack(w).float()


def time_weights(first, last):
    """A tile's 7 latent frames: the next cell's first one keeps a single frame and takes it from this chunk; its second
    is ComfyUI's 5-frame cross-fade, half from each chunk."""
    return [1.0 if first else 0.0, 1.0 if first else 0.5, 1.0, 1.0, 1.0, 1.0, 1.0 if last else 0.5]


def covers(fsm, lat):
    """H3's stock video decoder on a clip of 5k + 2 latent frames"""
    dec = getattr(fsm, "decoder", None)
    return (lat.ndim == 5 and lat.shape[2] >= CHUNK and lat.shape[2] % CELL == CHUNK - CELL
            and type(dec).__name__ == "ViT3DDecoder" and not getattr(fsm, "noncausal", False) and bool(getattr(fsm, "tiling", False))
            and getattr(fsm, "tokens_chunk_size", 0) == CELL and getattr(fsm, "token_overlap", -1) == CHUNK - CELL
            and getattr(fsm, "vae_ratio_t", 0) == 4 and getattr(fsm, "frame_pre_padding", -1) == 3 and dec.patch_size_t == 4)


def memory_needed(fsm, shape, dtype):
    """bytes on the card beside the weights: the clip's stream, one chunk's q, k, v and cross-fade, one attention launch"""
    a = fsm.decoder.transformer_blocks[0].attn
    D, b, (T, H, W) = a.heads * a.dim_head, torch.empty(0, dtype=dtype).element_size(), shape[2:]
    return int(T * H * W * D * b * 1.2 + CHUNK * H * W * D * (3 * b + 8) + MAXB * 1800 * D * (4 * b + 12) + 2 ** 29)


def decode(fsm, z, step=None):
    """z: normalized latents [1, 24, T, H, W] on the decoder's device and dtype -> float32 pixels [1, 3, F, 16H, 16W] in [0, 1]."""
    from comfy.ldm.minimax.vae import unpatchify
    dec = fsm.decoder
    z = z * fsm.latents_std.view(1, -1, 1, 1, 1).to(z) + fsm.latents_mean.view(1, -1, 1, 1, 1).to(z)
    z = fsm.post_quant_conv(z)
    _, C, T, H, W = z.shape
    a0 = dec.transformer_blocks[0].attn
    heads, dh = a0.heads, a0.dim_head
    D, S, HW, dev, dt = heads * dh, 1 + dec.num_register_tokens, H * W, z.device, z.dtype
    n, N = T // CELL, T * HW                                     # chunks; tokens
    ys, th, wy = axis_weights(fsm, H)
    xs, tw, wx = axis_weights(fsm, W)
    tiles = [(iy, ix) for iy in range(len(ys)) for ix in range(len(xs))]
    nt = len(tiles)

    # positions at ComfyUI's steps (only differences enter the attention); a tile's global rows sit at its middle, as there
    ids = torch.stack(torch.meshgrid((torch.arange(T) + 0.5) * 2 / CHUNK, (torch.arange(H) + 0.5) * 2 / th,
                                     (torch.arange(W) + 0.5) * 2 / tw, indexing="ij"), -1).reshape(1, -1, 3).to(dev)
    table = dec.pos_embed(ids).to(dt)
    rid = torch.tensor([[(CELL * i + CHUNK / 2) * 2 / CHUNK, (ys[iy] + th / 2) * 2 / th, (xs[ix] + tw / 2) * 2 / tw]
                        for i in range(n) for iy, ix in tiles]).repeat_interleave(S, 0)[None].to(dev)
    rtable = dec.pos_embed(rid).to(dt)
    del ids, rid

    x = torch.empty(N + S * n * nt, D, dtype=dt, device=dev)     # one stream: the clip's tokens, then five global rows a tile a chunk
    zt = z[0].permute(1, 2, 3, 0).reshape(-1, C)
    for r in range(0, N, ROWS):
        x[r:min(N, r + ROWS)] = dec.x_embedder(zt[r:r + ROWS])
    x[N:] = torch.cat([comfy.ops.cast_to_input(dec.register_tokens[0], x), x.new_zeros(1, D)], 0).repeat(n * nt, 1)
    del zt, z

    # a block's q, k, v for the 7 latent frames of the chunk at hand (frame t in slot t % 7), then that chunk's global rows
    Q, K, V = (torch.empty(CHUNK * HW + nt * S, heads, dh, dtype=dt, device=dev) for _ in range(3))
    acc = torch.zeros(CHUNK * HW, D, dtype=torch.float32, device=dev)      # the chunk's cross-faded attention output
    grid = torch.arange(HW).view(H, W)
    cell = [grid[ys[iy]:ys[iy] + th, xs[ix]:xs[ix] + tw].reshape(-1) for iy, ix in tiles]
    space = torch.stack([(wy[iy][ys[iy]:ys[iy] + th, None] * wx[ix][None, xs[ix]:xs[ix] + tw]).reshape(-1) for iy, ix in tiles])
    cache = {}

    def plan(i):
        """for chunk i: rows of Q each tile asks from, rows of K and V it reads, where its answers go in acc, and their weights"""
        first, last, phase = i == 0, i == n - 1, (CELL * i) % CHUNK
        if (first, last, phase) not in cache:
            p0 = 0 if first else 1                               # a later chunk's first frame takes nothing from it
            wt = time_weights(first, last)
            reg = [CHUNK * HW + k * S + torch.arange(S) for k in range(nt)]
            ki = torch.stack([torch.cat([((phase + p) % CHUNK) * HW + g for p in range(CHUNK)] + [reg[k]]) for k, g in enumerate(cell)])
            qi = torch.stack([torch.cat([((phase + p) % CHUNK) * HW + g for p in range(p0, CHUNK)] + [reg[k]]) for k, g in enumerate(cell)])
            to = torch.stack([torch.cat([p * HW + g for p in range(p0, CHUNK)]) for g in cell])
            w = torch.cat([space * wt[p] for p in range(p0, CHUNK)], 1)
            cache[(first, last, phase)] = tuple(t.to(dev) for t in (qi, ki, to, w))
        return cache[(first, last, phase)]

    blocks = dec.transformer_blocks
    for j, blk in enumerate(blocks):
        attn = blk.attn
        r = comfy.ops.linear_input_act(attn.to_qkv, x[N:], "rms_norm", act_weight=blk.norm1).view(1, -1, heads, 3 * dh)
        rq, rk, rv = r.chunk(3, -1)
        rq, rk = attn.rms_rope(rq, rk, rtable)
        rout = torch.empty(n * nt, S, D, dtype=dt, device=dev)
        done = 0                                                 # latent frames whose q, k, v for this block are in the ring
        for i in range(n):
            c0 = CELL * i
            while done < c0 + CHUNK:                             # made from the stream as it enters the block
                e = min(c0 + CHUNK, done + max(1, ROWS // HW))
                o = comfy.ops.linear_input_act(attn.to_qkv, x[done * HW:e * HW], "rms_norm", act_weight=blk.norm1)
                qq, kk, vv = o.view(1, -1, heads, 3 * dh).chunk(3, -1)
                qq, kk = attn.rms_rope(qq, kk, table[:, done * HW:e * HW])
                for t in range(done, e):
                    src, dst = slice((t - done) * HW, (t - done + 1) * HW), slice((t % CHUNK) * HW, (t % CHUNK + 1) * HW)
                    Q[dst], K[dst], V[dst] = qq[0, src], kk[0, src], vv[0, src]
                done = e
                del o, qq, kk, vv
            g = slice(i * nt * S, (i + 1) * nt * S)
            Q[CHUNK * HW:], K[CHUNK * HW:], V[CHUNK * HW:] = rq[0, g], rk[0, g], rv[0, g]
            qi, ki, to, w = plan(i)
            for b0 in range(0, nt, MAXB):                        # every tile attends within itself, as ComfyUI's does
                b1 = min(nt, b0 + MAXB)
                o = attn.attention(Q[qi[b0:b1]].transpose(1, 2), K[ki[b0:b1]].transpose(1, 2), V[ki[b0:b1]].transpose(1, 2))
                acc.index_add_(0, to[b0:b1].reshape(-1), (o[:, :-S].float() * w[b0:b1, :, None]).reshape(-1, D))   # the cross-fade
                rout[i * nt + b0:i * nt + b1] = o[:, -S:]
                del o
            keep = CHUNK if i == n - 1 else CELL                 # these frames have heard from every chunk that holds them
            for r0 in range(0, keep * HW, ROWS):
                r1 = min(keep * HW, r0 + ROWS)
                x[c0 * HW + r0:c0 * HW + r1] = blk.post_attention(acc[r0:r1].to(dt), x[c0 * HW + r0:c0 * HW + r1])
            if i < n - 1:
                acc[:(CHUNK - CELL) * HW] = acc[CELL * HW:].clone(); acc[(CHUNK - CELL) * HW:] = 0
            else:
                acc.zero_()
        x[N:] = blk.post_attention(rout.view(-1, D), x[N:])
        del r, rq, rk, rv, rout
        if step is not None:
            step(j, len(blocks))
    del Q, K, V, acc

    p, pt = dec.patch_size, dec.patch_size_t
    frames = sum(pt if t % CELL else 1 for t in range(T))
    out = torch.empty(1, dec.out_channels, frames, H * p, W * p, dtype=torch.float32, device=mm.intermediate_device())
    f = 0
    for t in range(T):
        y = unpatchify(dec.proj_out(dec.norm_out(x[t * HW:(t + 1) * HW]))[None], 1, 1, H, W, dec.out_channels, pt, p)
        if t % CELL == 0:
            y = y[:, :, pt - 1:]
        out[:, :, f:f + y.shape[2]].copy_(fsm._finalize_pixels(y))
        f += y.shape[2]
    return out


def _stock(vae, lat):
    images = vae.decode(lat)
    return images.reshape(-1, *images.shape[-3:]) if images.ndim == 5 else images


class H3FastDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("LATENT", {"tooltip": "H3's video latent, or the H3 Fast Sampler's output (its video part is decoded)"}),
                             "vae": ("VAE", {"tooltip": "H3's video VAE"})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "MilitantAI/Switchblade/Generation"

    def decode(self, samples, vae):
        lat = samples["samples"]
        if lat.is_nested:
            lat = lat.unbind()[0]
        fsm = vae.first_stage_model
        if not covers(fsm, lat):
            return (_stock(vae, lat),)
        need = memory_needed(fsm, lat.shape, vae.vae_dtype)
        blocks = len(fsm.decoder.transformer_blocks)
        pbar = comfy.utils.ProgressBar(blocks * lat.shape[0])
        with torch.no_grad():
            mm.load_models_gpu([vae.patcher], memory_required=need, force_full_load=getattr(vae, "disable_offload", False))
            if need > vae.patcher.get_free_memory(vae.device):
                return (_stock(vae, lat),)
            out = []
            for b in range(lat.shape[0]):
                def step(j, total, b=b):
                    mm.throw_exception_if_processing_interrupted()
                    pbar.update_absolute(b * blocks + j + 1, blocks * lat.shape[0])
                out.append(decode(fsm, lat[b:b + 1].to(device=vae.device, dtype=vae.vae_dtype), step))
        images = torch.cat(out).to(getattr(vae, "output_device", mm.intermediate_device())).movedim(1, -1)
        return (images.reshape(-1, *images.shape[-3:]),)


NODE_CLASS_MAPPINGS = {"H3FastDecode": H3FastDecode}
NODE_DISPLAY_NAME_MAPPINGS = {"H3FastDecode": "H3 Fast Decode"}
