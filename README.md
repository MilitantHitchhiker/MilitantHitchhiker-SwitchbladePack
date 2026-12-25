# Militant Hitchhiker's Switchblade Pack (v1.6.4)

Militant Hitchhiker's Switchblade Pack is a set of multi-function custom nodes for ComfyUI, covering text processing, prompt enhancement, model analysis/quantisation, and advanced scheduling/sampling.

This release reflects Switchblade v1.6.4 (as initialised in the loader). It adds the H3 Fast Sampler and H3 Fast Decode nodes for MiniMax H3 video, alongside the nodes for GOD/ARC/ODE EMA, Flux quant, and a Groq-powered prompt enhancer.

## Installation

1. Open a terminal/PowerShell.
2. Navigate to your ComfyUI `custom_nodes` directory.
3. Clone the repo:
   ```bash
   git clone https://github.com/MilitantHitchhiker/MilitantHitchhiker-SwitchbladePack.git
   ```
4. Restart ComfyUI.

Notes
- The Groq node needs the `groq` Python package (0.13.0 or newer), listed in `requirements.txt`. ComfyUI Manager installs it; after a manual clone run `pip install -r requirements.txt` with ComfyUI's Python. Without it the pack still loads and only that node is skipped.
- `H3 Fast Sampler` asks the driver how much of the card other programs hold, through NVML's Python package `nvidia-ml-py`, also listed in `requirements.txt`. Without it the sampler still runs, on PyTorch's own figure, which under Windows leaves other programs' share out.
- Loaded modules are defined in `__init__.py` and a `nodes.log` file is written at startup for quick discovery.

## Configuration (Groq)

If you plan to use the Groq API Prompt Enhancer, set your API key and optional default system prompt in `modules/groq_config.json`.

- `api_key`: your Groq API key
- `system_prompt`: optional default system prompt used unless overridden per-node

You can also provide an `override_system_prompt` input on the node to temporarily replace the default.

## Nodes

### Text Processing

#### Text Appender (`TextAppender_v2`)
Concatenate up to five text inputs; control how they’re joined and optionally append the result to a file in ComfyUI’s output directory.

- Inputs (optional): `text1`..`text5`, `input_delimiter` (e.g. `\n`), `output_delimiter` (e.g. `\n`), `output_file` ("none" to disable)
- Output: `STRING` (the concatenated text)
- Category: `MilitantAI/Switchblade/Text Processing`

Typical use
1. Provide any of `text1`..`text5`.
2. Use `\n` to represent newlines for delimiters.
3. Set `output_file` to a filename to append the result; otherwise it only returns the text.

#### Prompt Generator (Dictionary) (`IntegratedRandomPromptGenerator`)
Randomly selects one item from up to four dictionary files and joins them.

- Dictionaries folder: `ComfyUI/input/Dictionaries` (recursively scanned)
- Inputs: `dict1_file`..`dict4_file` (or "none"), `enable_dict1`..`enable_dict4`, `dict1_delimiter`..`dict4_delimiter` (default `;`), `output_delimiter` (default `, `), `seed`
- Output: `STRING`
- Category: `MilitantAI/Switchblade/Text Processing`

Tip: Use `;` as the default item delimiter inside your `.txt` dictionaries.

#### Groq API Prompt Enhancer (`GroqAPIPromptEnhancer`)
Send text to Groq chat models to enhance prompts.

- Models: `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`
- Inputs: `model`, `text`, optional `override_system_prompt`
- Output: `STRING` (enhanced text)
- Config file: `modules/groq_config.json`
- Category: `MilitantAI/Switchblade/Text Processing`

### Model Insight and Utilities

#### Model Analyser (`ModelAnalyserNode`)
Analyses a model’s state dict and returns a JSON summary.

- Input: `model`
- Output: `STRING` (JSON: structure, size, blocks, dtypes, totals)
- Category: `MilitantAI/Switchblade/Model Merging`

#### Flux Quant Node (`FluxQuantNode`)
Converts the model’s tensors to a selected precision, analyses them, and saves the processed model to ComfyUI’s output directory.

- Inputs: `model`, `precision` (`auto`, `float32`, `float16`, `bfloat16`, `float8_e5m2`, `float8_e4m3fn`)
- Output: `STRING` (analysis JSON; also prints save status)
- Saved file name: `<ckpt_or_unknown>_<precision>.safetensors`
- Category: `MilitantAI/Switchblade/Model Merging`

### Generation (Schedulers and Samplers)

#### ARC Scheduler (`ARC Scheduler`)
Deterministic, gently warped descendent schedule; returns `SIGMAS` suitable for advanced samplers.

- Inputs: `model`, `steps`, `denoise`
- Output: `SIGMAS`
- Category: `MilitantAI/Switchblade/Generation`

#### GOD Scheduler (Advanced)
Produces a baseline descending `SIGMAS` schedule (high → low) with denoise control.

- Inputs: `model`, `steps`, `denoise`
- Output: `SIGMAS`
- Category: `MilitantAI/Switchblade/Generation`

#### GOD Sampler (Advanced)
Returns a `SAMPLER` wrapping a GOD-Flow sampler with synergy-adapted step behaviour.

- Output: `SAMPLER`
- Category: `MilitantAI/Switchblade/Generation`

#### GOD Sampler (Advanced) Ext.
Like the GOD Sampler (Advanced) but with a `god_strength` control.

- Inputs: `god_strength`
- Output: `SAMPLER`
- Category: `MilitantAI/Switchblade/Generation`

#### ODE EMA Sampler
Detail-aware ODE sampler with EMA-stabilised cone shaping and late-step detail emphasis.

- Inputs: `stats_downsample`, `detail_gain_max`, `detail_power`, `detail_schedule_power`
- Output: `SAMPLER`
- Category: `MilitantAI/Switchblade/Generation`

#### H3 Fast Sampler (`H3FastSampler`)
Walks MiniMax H3 text-to-video+audio with the pack's own forward of the pruned int8-convrot checkpoint. It loads the diffusion weights itself, so it takes no `MODEL` input, and returns the latent for H3's video and audio VAEs.

- Inputs: `unet_name` (the pruned int8-convrot H3 checkpoint in `models/diffusion_models`), `positive` (H3 text conditioning), `latent` (from `Empty MiniMax H3 AV Latent`), `noise_seed`, `schedule`, `steps`, `attention` (`int8`, `bf16`), `keep_loaded`; optional `sigmas`
- Schedules:
  - `octaves` (default): one evaluation per doubling of the odds `(1 - sigma) / sigma`, run to sigma 0. 10 evaluations at 864x480, 12 at 2560x1440.
  - `steps`: H3's own schedule with the given number of steps.
  - `levels`: one evaluation per level of the token grid, stopping at sigma 0.8.
- Long clips: every evaluation runs on every video token. Where the clip is longer than 9 of H3's time cells (153 frames at 864x480), the evaluations that land at odds `(1 - sigma) / sigma` above 1/16 read, for each group of cells, a window of fixed width around it (at least 3 cells, 51 frames, either side) and all of the text, so their work grows with the clip's length and not with its square. The evaluations before those (4 of the 10 at 864x480) lay the clip out and read the whole clip, which is what keeps its layout in one piece. On shorter clips every evaluation reads the whole clip. 1344x768, 243 frames (10 s) on a 4090 with other programs busy on the card, `octaves`: 227 s, against 354 s in 1.6.2, with 43 of the 50 blocks of weights passing through the card in both.
- Sparse reading: with `int8` attention, every launch of the attention on 12,288 keys or more goes through Comfy Kitchen's block-sparse kernel (`sol_attn`, the kernel behind ComfyUI's `Model Sparse Attention` node) at that node's settings. That is every evaluation of a short clip, and on a long clip both the evaluations that read the whole clip and the window's. Keys lie in blocks of 64 rows, in the clip's order; each 64 queries read key by key the blocks their scores pick out, the blocks either side of their own and the 256 highest-scoring single keys outside those, and read every other block as one pooled key, so everything the launch covers still counts in the softmax. The text and sound rows are read key by key by every query and read every key themselves, and the last block reads every key. On H3's own rows at 1344x768 the clip's rows come out 0.05 to 0.20 off the exact read, against 0.003 to 0.015 through the every-key kernel. 1344x768, 124 frames on a 4090 with other programs busy on the card: 80 s, against 132 s in 1.6.2, which read every key. Where Comfy Kitchen or the card lacks the kernel (0.2.42 has it; it needs an RTX 30 series card or later), on launches under 12,288 keys, and with `bf16` attention, every key is read.
- Weights: the 18 GB of weights stay in the checkpoint file and are read onto the card by threads that run ahead of the walk, so the first evaluation starts when its first block has arrived, not after the whole file has been copied. As many of the 50 blocks as fit beside the walk's own working memory stay on the card for the run. On a clip too large for all of them, the rest pass through the card on every evaluation, each read while the block before it runs, into the memory of the block the walk has just left. The latents are the same, byte for byte, either way. On a 4090 with `keep_loaded` off, in 1.6.2, which read every key: 864x480, 124 frames in 27 s (35 to 39 s in 1.6.1, which ran its first 4 evaluations on a quarter of the tokens); 1344x768, 124 frames, where the weights and the walk's working memory together are more than the card holds, in 100 s with 19 of the 50 blocks passing through (142 s with other programs busy on the card). With `keep_loaded` on, only the first generation gains: later ones already had the weights on the card.
- Output: `LATENT`
- Needs: an NVIDIA card and Comfy Kitchen's CUDA backend (ships with ComfyUI). Tested on a 24 GB card
- Limits: text-to-video only (no keyframes or references yet)
- Category: `MilitantAI/Switchblade/Generation`

The `octaves` schedule follows *Time as Measure, Not Ontology* (https://doi.org/10.5281/zenodo.21856533): sigma and the step index only order the evaluations, so the evaluations are placed on the content's own clock.

#### H3 Fast Decode (`H3FastDecode`)
Decodes H3's video latent with H3's own video VAE, combining a chunk's tiles inside each block instead of at the pixels.

- What ComfyUI's `VAE Decode` does with this VAE: it cuts the latent into chunks of 7 latent frames and each chunk into overlapping tiles of 16 x 16 tokens, runs all 36 blocks of the decoder on every tile on its own, and cross-fades the finished pixels across the overlaps: tile into tile across the picture, chunk into chunk over the 5 frames two chunks share. Every token goes through every block once for each tile that holds it: 3.3 times at 864x480.
- What this node does: the chunks and their cross-fade in time are ComfyUI's. Inside a chunk it uses the same tiles, the same global rows and the same cross-fade weights across the picture, with that cross-fade applied to each block's attention output. Attention is the only step that depends on which tile a token is in, so the matrices before and after it (nine tenths of a block) run once per token of the chunk. Up to 1.6.2 the chunks were combined inside the blocks as well, with one weight for a latent frame, which is four frames of picture: the picture stepped going into the second and the sixth frame of every 17-frame cell (on one 1344x768 latent those two frames were 2.8 and 3.4 of 255 from `VAE Decode`'s where the others were 1.4 to 2.1; now all are 1.1 to 1.4).
- Inputs: `samples` (H3's video latent, or the `H3 Fast Sampler`'s output, whose video part is decoded), `vae` (H3's video VAE, `minimax_h3_video_vae_int8_convrot`)
- Output: `IMAGE`
- Speed: at 1344x768 on a 4090, a 5 s clip in 8.8 s where `VAE Decode` took 9.4 s in the same process (one run each; 7.3 s as 1.6.2 had it).
- The picture is close to `VAE Decode`'s, not identical (1.24 of 255 a pixel on average on that clip).
- A still, another VAE, or a clip whose stream does not fit on the card goes to ComfyUI's own decode.
- Category: `MilitantAI/Switchblade/Generation`

### Typical Wiring Examples

- Use `GOD Scheduler (Advanced)` or `ARC Scheduler` → connect to `KSampler (Advanced)` `sigmas` input.
- Use `GOD Sampler (Advanced)` or `GOD Sampler (Advanced) Ext.` → connect to `SamplerCustom` `sampler` input.
- Use `ODE EMA Sampler` → connect to `SamplerCustom` `sampler` input.
- Use `Flux Quant Node` and `Model Analyser` → connect their `model` input to your loaded model.
- Use `H3 Fast Sampler` with H3's text conditioning and `Empty MiniMax H3 AV Latent` → decode its `LATENT` with H3's video and audio VAEs (`H3 Fast Decode` for the video).
- `examples/H3_fast_text_to_video.json` is that H3 wiring as a workflow: text to video with sound at 1344x768, with the prompt, the size and the length on `MiniMax H3 Reference to Video`, which also hands the sampler its empty latent. ComfyUI lists it under the pack's name in its template browser.
- Use `Text Appender` and `Prompt Generator (Dictionary)` for pre/post text tasks in your workflow.

## Contributing

Contributions are welcome! Please open an issue or PR on the [GitHub repository](https://github.com/MilitantHitchhiker/MilitantHitchhiker-SwitchbladePack).

## Changelog

v1.6.4
- H3 Fast Sampler: reads how much of the card other programs hold through NVML's Python package (`nvidia-ml-py`, now in `requirements.txt`) and no longer calls `nvidia-smi`, the call the Comfy Registry flagged 1.6.2 for

v1.6.3
- H3 Fast Decode: the clip's chunks are cross-faded in the pixels over the 5 frames they share, as ComfyUI's decode does; the picture no longer steps twice in every 17 frames, which showed as artifacting and shifting in the background
- H3 Fast Sampler: with `int8` attention the clip is read through Comfy Kitchen's block-sparse kernel in every evaluation (1344x768 on a 4090: 5 s in 80 s against 132 s, 10 s in 227 s against 354 s)
- Added a workflow, `examples/H3_fast_text_to_video.json`: H3 text to video with sound through both nodes

v1.6.2
- H3 Fast Sampler: the weights stay in the checkpoint file and are read onto the card ahead of the walk, so a generation no longer waits for them to load, and clips too large to fit beside them (1344x768 on a 24 GB card) now run
- H3 Fast Sampler: every evaluation runs on every video token; the first ones no longer run on every second token, which marked the picture at 1344x768

v1.6.1
- Groq API Prompt Enhancer: no longer installs `groq` at import (it is in `requirements.txt`), and lists Groq's current models in place of the three retired ones

v1.6
- Added the H3 Fast Sampler and H3 Fast Decode nodes for MiniMax H3 video

v1.5
- Updated GOD and ODE-EMA samplers, and ARC scheduler to use Comfy registrations so they can be used in default nodes

## License

MIT