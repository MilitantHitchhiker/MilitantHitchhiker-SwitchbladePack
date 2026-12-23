"""H3 fast sampler: MiniMax H3 text-to-video+audio walked by our own forward of the pruned int8-convrot weights.
Takes the H3 text conditioning and an Empty MiniMax H3 AV Latent; returns the latent for H3's video and audio VAEs.
It loads the diffusion weights itself (ComfyUI's copy of the model is never loaded), so no MODEL input."""
import torch
import comfy.model_management as mm
import comfy.utils
import folder_paths

try:   # the pack's loader skips a module only on ImportError, so whatever H3 lacks on this machine has to arrive as one
    import comfy.nested_tensor
    import h3_forward as hf
except Exception as e:
    raise ImportError(f"H3 Fast Sampler needs a ComfyUI with MiniMax H3 and Comfy Kitchen's CUDA backend ({type(e).__name__}: {e})") from e

_CACHE = {}


def _release():
    w = _CACHE.pop("w", None)
    if w is not None:
        w.close()
    _CACHE.clear()


def _weights(path):
    if _CACHE.get("path") != path:
        _release()
        mm.unload_all_models(); mm.soft_empty_cache()
        _CACHE.update(path=path, w=hf.Weights(path))
    return _CACHE["w"]


class H3FastSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "unet_name": (folder_paths.get_filename_list("diffusion_models"),
                              {"tooltip": "the pruned int8-convrot H3 checkpoint"}),
                "positive": ("CONDITIONING",),
                "latent": ("LATENT", {"tooltip": "from Empty MiniMax H3 AV Latent"}),
                "noise_seed": ("INT", {"default": 1, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
                "schedule": (["octaves", "steps", "levels"], {"default": "octaves",
                             "tooltip": "octaves: one evaluation per doubling of the odds, run to sigma 0 (10 at 864x480, 12 at 2560x1440); steps: H3's own schedule with the steps below; levels: one evaluation per level of the token grid (7 at 864x480), stopping at sigma 0.8"}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 200, "tooltip": "used only when schedule is steps"}),
                "attention": (["int8", "bf16"], {"default": "int8",
                              "tooltip": "int8: Comfy Kitchen's INT8 kernel (as 'comfy kitchen attention'); bf16: PyTorch's flash kernel"}),
                "keep_loaded": ("BOOLEAN", {"default": False,
                                            "tooltip": "keep the 18 GB of weights on the card between runs (the VAEs then have less room)"}),
            },
            "optional": {"sigmas": ("SIGMAS", {"tooltip": "overrides steps; video sigmas, the audio stream's follow by H3's shift"})},
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "sample"
    CATEGORY = "MilitantAI/Switchblade/Generation"

    def sample(self, unet_name, positive, latent, noise_seed, schedule, steps, attention, keep_loaded, sigmas=None):
        if len(positive) != 1:
            raise ValueError("H3 fast sampler: one conditioning entry expected")
        states, extra = positive[0][0], positive[0][1]
        if extra.get("minimax_keyframes") or extra.get("minimax_refs"):
            raise ValueError("H3 fast sampler: text-to-video only (no keyframes or references yet)")
        tags = extra.get("minimax_token_tags")
        if tags is not None and not bool((tags == 1).all()):
            raise ValueError("H3 fast sampler: text with mixed token tags is not handled yet")
        lat = latent["samples"]
        if not lat.is_nested or "noise_mask" in latent:
            raise ValueError("H3 fast sampler: needs an unmasked Empty MiniMax H3 AV Latent")
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        noise_v, noise_a = comfy.sample.prepare_noise(lat, noise_seed).unbind()
        if sigmas is not None:
            sig = [float(s) for s in sigmas]
        elif schedule == "octaves":
            sig = hf.octave_sigmas(noise_v.shape[-2], noise_v.shape[-1])
        elif schedule == "levels":
            sig = hf.level_sigmas(noise_v.shape[-2], noise_v.shape[-1])
        else:
            sig = hf.h3_sigmas(steps)
        n = sum(1 for s in sig[:-1] if s > 0)
        pbar = comfy.utils.ProgressBar(n)

        def step(j, total):
            mm.throw_exception_if_processing_interrupted()
            pbar.update_absolute(j + 1, total)

        try:
            with torch.no_grad():
                mm.unload_all_models(); mm.soft_empty_cache()
                w = _weights(path)
                w.ahead()                                # the weights start for the card while the text is refined
                text = hf.refine_text(states[0], path)
                xv, xa = hf.walk(w, text, noise_v.cuda(), noise_a.cuda(), sig, log=lambda s: print("[h3fast]", s), step_cb=step,
                                 attention=hf.ATTENTION[attention], window=True)
                del text, w
            out = comfy.nested_tensor.NestedTensor((xv.to(mm.intermediate_device()), xa.to(mm.intermediate_device())))
            del xv, xa
        except BaseException:
            _release()                                   # an interrupted run leaves nothing on the card and nothing being read
            mm.soft_empty_cache()
            raise
        if not keep_loaded:
            _release()
        mm.soft_empty_cache()
        return ({"samples": out},)


import comfy.sample  # noqa: E402  (after comfy is initialised by the loader)

NODE_CLASS_MAPPINGS = {"H3FastSampler": H3FastSampler}
NODE_DISPLAY_NAME_MAPPINGS = {"H3FastSampler": "H3 Fast Sampler (our walk)"}
