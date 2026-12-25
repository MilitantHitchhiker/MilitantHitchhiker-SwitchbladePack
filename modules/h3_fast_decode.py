"""H3 fast decode: H3's video VAE decoder with a chunk's tiles combined inside each block.

ComfyUI's decode cuts the latent into chunks of 7 latent frames (a cell of 5 and the next 2) and each chunk into
overlapping tiles of 16 x 16 tokens, runs all 36 blocks of the decoder on every tile on its own, and cross-fades the
finished pixels across the overlaps: tile into tile across the picture, and chunk into chunk over the 5 frames two
chunks share. So every token goes through every block once for each tile that holds it: 3.3 times at 864x480.

This node keeps the chunks and their cross-fade in time exactly as ComfyUI has them. Inside a chunk it uses the same
tiles, the same global rows and the same cross-fade weights across the picture, but applies that cross-fade to each
block's attention output instead of to the pixels. Attention is the only step that depends on which tile a token is in.
So a chunk is one stream: q, k, v are made once per token, every tile attends within itself exactly as ComfyUI's does,
a token's attention output is the cross-fade of what its tiles gave it, and the out-projection and MLP (nine tenths of
a block) run once per token of the chunk.

Up to pack 1.6.2 the chunks were combined inside the blocks too, with one weight for each latent frame. A latent frame
is four frames of picture, so where ComfyUI's fade runs 0, 0.2, 0.4, 0.6, 0.8 over the five shared frames, that one ran
0, 0.5, 0.5, 0.5, 0.5: the picture stepped going into the second and the sixth frame of every 17-frame cell.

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


def covers(fsm, lat):
    """H3's stock video decoder on a clip of 5k + 2 latent frames"""
    dec = getattr(fsm, "decoder", None)
    return (lat.ndim == 5 and lat.shape[2] >= CHUNK and lat.shape[2] % CELL == CHUNK - CELL
            and type(dec).__name__ == "ViT3DDecoder" and not getattr(fsm, "noncausal", False) and bool(getattr(fsm, "tiling", False))
            and getattr(fsm, "tokens_chunk_size", 0) == CELL and getattr(fsm, "token_overlap", -1) == CHUNK - CELL
            and getattr(fsm, "vae_ratio_t", 0) == 4 and getattr(fsm, "frame_pre_padding", -1) == 3 and dec.patch_size_t == 4)


def memory_needed(fsm, shape, dtype):
    """bytes on the card beside the weights: a chunk's stream, its q, k, v and cross-fade, one attention launch, and the
    pixels of a chunk and of the frames it shares with the next"""
    a = fsm.decoder.transformer_blocks[0].attn
    D, b, (T, H, W) = a.heads * a.dim_head, torch.empty(0, dtype=dtype).element_size(), shape[2:]
    pixels = (4 * CHUNK + 10) * 3 * (fsm.decoder.patch_size ** 2) * H * W * 4
    return int(CHUNK * H * W * D * (4.2 * b + 8) + MAXB * 1800 * D * (4 * b + 12) + 2 * pixels + 2 ** 29)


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
    n, M = T // CELL, CHUNK * HW                                 # chunks; tokens of a chunk
    ys, th, wy = axis_weights(fsm, H)
    xs, tw, wx = axis_weights(fsm, W)
    tiles = [(iy, ix) for iy in range(len(ys)) for ix in range(len(xs))]
    nt = len(tiles)

    # a chunk's positions at ComfyUI's steps; a tile's global rows sit at its middle, as there
    ids = torch.stack(torch.meshgrid((torch.arange(CHUNK) + 0.5) * 2 / CHUNK, (torch.arange(H) + 0.5) * 2 / th,
                                     (torch.arange(W) + 0.5) * 2 / tw, indexing="ij"), -1).reshape(1, -1, 3).to(dev)
    table = dec.pos_embed(ids).to(dt)
    rid = torch.tensor([[1.0, (ys[iy] + th / 2) * 2 / th, (xs[ix] + tw / 2) * 2 / tw]
                        for iy, ix in tiles]).repeat_interleave(S, 0)[None].to(dev)
    rtable = dec.pos_embed(rid).to(dt)
    del ids, rid

    # for each tile: the rows it asks from and reads (its tokens in the chunk's 7 latent frames, then its global rows),
    # where its answers go in the chunk, and the cross-fade weights across the picture
    grid = torch.arange(HW).view(H, W)
    cell = [grid[ys[iy]:ys[iy] + th, xs[ix]:xs[ix] + tw].reshape(-1) for iy, ix in tiles]
    space = torch.stack([(wy[iy][ys[iy]:ys[iy] + th, None] * wx[ix][None, xs[ix]:xs[ix] + tw]).reshape(-1) for iy, ix in tiles])
    to = torch.stack([torch.cat([p * HW + g for p in range(CHUNK)]) for g in cell]).to(dev)
    ki = torch.cat([to, torch.stack([M + k * S + torch.arange(S) for k in range(nt)]).to(dev)], 1)
    w = space.repeat(1, CHUNK).to(dev)

    x = torch.empty(M + nt * S, D, dtype=dt, device=dev)         # one stream a chunk: its tokens, then five global rows a tile
    Q, K, V = (torch.empty(M + nt * S, heads, dh, dtype=dt, device=dev) for _ in range(3))
    acc = torch.empty(M, D, dtype=torch.float32, device=dev)     # the chunk's cross-faded attention output
    rout = torch.empty(nt, S, D, dtype=dt, device=dev)
    blocks = dec.transformer_blocks
    p, pt = dec.patch_size, dec.patch_size_t
    cell_frames, shared = 1 + (CELL - 1) * pt, 1 + (CHUNK - CELL - 1) * pt       # 17 frames a cell; 5 that two chunks both decode
    out = torch.empty(1, dec.out_channels, n * cell_frames + shared, H * p, W * p, dtype=torch.float32, device=mm.intermediate_device())
    ramp = (torch.arange(shared, dtype=torch.float32, device=dev) / shared).view(1, 1, -1, 1, 1)   # ComfyUI's fade over those 5

    def pixels(t0, t1):
        """the chunk's latent frames t0 .. t1 - 1 as picture; the first of them is a cell's first and keeps its last frame"""
        ys_ = []
        for t in range(t0, t1):
            y = unpatchify(dec.proj_out(dec.norm_out(x[t * HW:(t + 1) * HW]))[None], 1, 1, H, W, dec.out_channels, pt, p)
            ys_.append((y[:, :, pt - 1:] if t == t0 else y).float())
        return torch.cat(ys_, 2)

    tail = None                                                  # the frames the chunk before decoded of this one's cell
    for i in range(n):
        zt = z[0, :, CELL * i:CELL * i + CHUNK].permute(1, 2, 3, 0).reshape(-1, C)
        for r0 in range(0, M, ROWS):
            x[r0:min(M, r0 + ROWS)] = dec.x_embedder(zt[r0:r0 + ROWS])
        x[M:] = torch.cat([comfy.ops.cast_to_input(dec.register_tokens[0], x), x.new_zeros(1, D)], 0).repeat(nt, 1)
        del zt
        for j, blk in enumerate(blocks):
            attn = blk.attn
            for r0 in range(0, M, ROWS):
                r1 = min(M, r0 + ROWS)
                o = comfy.ops.linear_input_act(attn.to_qkv, x[r0:r1], "rms_norm", act_weight=blk.norm1)
                qq, kk, vv = o.view(1, -1, heads, 3 * dh).chunk(3, -1)
                qq, kk = attn.rms_rope(qq, kk, table[:, r0:r1])
                Q[r0:r1], K[r0:r1], V[r0:r1] = qq[0], kk[0], vv[0]
                del o, qq, kk, vv
            r = comfy.ops.linear_input_act(attn.to_qkv, x[M:], "rms_norm", act_weight=blk.norm1).view(1, -1, heads, 3 * dh)
            rq, rk, rv = r.chunk(3, -1)
            rq, rk = attn.rms_rope(rq, rk, rtable)
            Q[M:], K[M:], V[M:] = rq[0], rk[0], rv[0]
            del r, rq, rk, rv
            acc.zero_()
            for b0 in range(0, nt, MAXB):                        # every tile attends within itself, as ComfyUI's does
                b1 = min(nt, b0 + MAXB)
                o = attn.attention(Q[ki[b0:b1]].transpose(1, 2), K[ki[b0:b1]].transpose(1, 2), V[ki[b0:b1]].transpose(1, 2))
                acc.index_add_(0, to[b0:b1].reshape(-1), (o[:, :-S].float() * w[b0:b1, :, None]).reshape(-1, D))   # the cross-fade
                rout[b0:b1] = o[:, -S:]
                del o
            for r0 in range(0, M, ROWS):
                r1 = min(M, r0 + ROWS)
                x[r0:r1] = blk.post_attention(acc[r0:r1].to(dt), x[r0:r1])
            x[M:] = blk.post_attention(rout.view(-1, D), x[M:])
            if step is not None:
                step(i * len(blocks) + j, n * len(blocks))
        own = pixels(0, CELL)                                    # this cell's 17 frames
        if tail is not None:                                     # its first 5 fade in from the chunk before, as ComfyUI's do
            own[:, :, :shared] = tail * (1 - ramp) + own[:, :, :shared] * ramp
        out[:, :, i * cell_frames:(i + 1) * cell_frames].copy_(fsm._finalize_pixels(own))
        tail = pixels(CELL, CHUNK)
        del own
    out[:, :, n * cell_frames:].copy_(fsm._finalize_pixels(tail))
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
        blocks = len(fsm.decoder.transformer_blocks) * (lat.shape[2] // CELL)   # a block of a chunk is a step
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
