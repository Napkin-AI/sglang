# SGLang: Fast inference for LLMs and multimodal models

## MiniMax-H3 A5

Use the [A5 finalists handoff](A5_FINALISTS.md) for the C3-A0, C2-A0 and W3 device recipes.

### Historical combined-branch recipes (E1–E4)

Use a fresh shell for each experiment with the existing A5 environment, offline-merged
FlashGen4 and LightVAE12. Replace the inline model paths and sparse policy with
verified values. All cases use 8 A5 NPUs, TP1/SP8 and MXFP8 DiT weights.
E1 uses latent continuation with one final AV decode; E2–E4 retain temporal
windowing. All four commands enable compatible Phase 6/7 AdaLN and output
optimizations. E2/E3 use the report's fastest measured A3 window geometry (W3,
LLLL, shifted, overlap .05); E4 uses the same overlap with four windows. The
combined A5 recipes have not been benchmarked or quality-validated.

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SPARSE_CONFIG='{"sparse_type":"rf_v3","precision":"mxfp4","block_size":256,"sparsity":0.6,"skip_first_steps":0,"skip_last_steps":0}'
export SGLANG_H3_A5_STACK=1 SGLANG_H3_LOG_DENOISE=1
export SGLANG_H3_NPU_FRAME_TRANSFER=1 SGLANG_H3_NPU_FUSED_MODULATION=1
export SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2
export SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK=1
export SGLANG_H3_DENOISE_RUNGS=1000,700,400,150
```

**E1 — MXFP8 weights + MXFP4 sparse latent continuation, 15-second request:**

```bash
export SGLANG_H3_LATENT_CONTINUATION=1
export SGLANG_H3_CONTINUATION_WINDOW_FRAMES=141
export SGLANG_H3_CONTINUATION_OVERLAP_FRAMES=22
sglang serve --model-path /models/FlashGen4-merged --served-model-name minimax-h3-a5 \
  --model-type diffusion --model-variant fl2va --host 127.0.0.1 --port 30088 --master-port 30090 \
  --num-gpus 8 --tp-size 1 --sp-degree 8 --ulysses-degree 8 --ring-degree 1 \
  --dit-cpu-offload false --component-residency text_encoder=layerwise-offload \
  --pin-cpu-memory true --minimax-h3-adaln-online true \
  --component-quantizations.transformer mxfp8 \
  --component-quantization-ignored-layers.transformer token_refiner final_layer condition_proj adaln_proj \
  --minimax-h3-lightvae-decoder-path /models/LightVAE12 --vae-config.decoder-tile-batch 2 \
  --component-attention-backends video-vae=fa --warmup-steps 4 --warmup-mode server \
  --enable-breakable-cuda-graph false --enable-torch-compile false \
  --attention-backend ascend_sparse_attn --attention-backend-config "$SPARSE_CONFIG" \
  --output-path "/results/h3-a5-combined/E1/server-media"
```

**E2 — Dense MXFP8 attention + three windows (4 updates / 12 forwards):**

```bash
export SGLANG_H3_WINDOW_MODE=global-local SGLANG_H3_WINDOW_COUNT=3
export SGLANG_H3_WINDOW_POLICY=LLLL SGLANG_H3_SEAM_POLICY=shifted
export SGLANG_H3_WINDOW_WORKSPACE=1 SGLANG_H3_WINDOW_OVERLAP=0.05
sglang serve --model-path /models/FlashGen4-merged --served-model-name minimax-h3-a5 \
  --model-type diffusion --model-variant fl2va --host 127.0.0.1 --port 30088 --master-port 30090 \
  --num-gpus 8 --tp-size 1 --sp-degree 8 --ulysses-degree 8 --ring-degree 1 \
  --dit-cpu-offload false --component-residency text_encoder=layerwise-offload \
  --pin-cpu-memory true --minimax-h3-adaln-online true \
  --component-quantizations.transformer mxfp8 \
  --component-quantization-ignored-layers.transformer token_refiner final_layer condition_proj adaln_proj \
  --minimax-h3-lightvae-decoder-path /models/LightVAE12 --vae-config.decoder-tile-batch 2 \
  --component-attention-backends video-vae=fa --warmup-steps 4 --warmup-mode server \
  --enable-breakable-cuda-graph false --enable-torch-compile false \
  --attention-backend fa --attention-backend-config '{"precision":"mxfp8"}' \
  --output-path "/results/h3-a5-combined/E2/server-media"
```

**E3 — MXFP4 sparse + three windows (4 updates / 12 forwards):**

```bash
export SGLANG_H3_WINDOW_MODE=global-local SGLANG_H3_WINDOW_COUNT=3
export SGLANG_H3_WINDOW_POLICY=LLLL SGLANG_H3_SEAM_POLICY=shifted
export SGLANG_H3_WINDOW_WORKSPACE=1 SGLANG_H3_WINDOW_OVERLAP=0.05
sglang serve --model-path /models/FlashGen4-merged --served-model-name minimax-h3-a5 \
  --model-type diffusion --model-variant fl2va --host 127.0.0.1 --port 30088 --master-port 30090 \
  --num-gpus 8 --tp-size 1 --sp-degree 8 --ulysses-degree 8 --ring-degree 1 \
  --dit-cpu-offload false --component-residency text_encoder=layerwise-offload \
  --pin-cpu-memory true --minimax-h3-adaln-online true \
  --component-quantizations.transformer mxfp8 \
  --component-quantization-ignored-layers.transformer token_refiner final_layer condition_proj adaln_proj \
  --minimax-h3-lightvae-decoder-path /models/LightVAE12 --vae-config.decoder-tile-batch 2 \
  --component-attention-backends video-vae=fa --warmup-steps 4 --warmup-mode server \
  --enable-breakable-cuda-graph false --enable-torch-compile false \
  --attention-backend ascend_sparse_attn --attention-backend-config "$SPARSE_CONFIG" \
  --output-path "/results/h3-a5-combined/E3/server-media"
```

**E4 — MXFP4 sparse + four windows (4 updates / 16 forwards):**

```bash
export SGLANG_H3_WINDOW_MODE=global-local SGLANG_H3_WINDOW_COUNT=4
export SGLANG_H3_WINDOW_POLICY=LLLL SGLANG_H3_SEAM_POLICY=shifted
export SGLANG_H3_WINDOW_WORKSPACE=1 SGLANG_H3_WINDOW_OVERLAP=0.05
sglang serve --model-path /models/FlashGen4-merged --served-model-name minimax-h3-a5 \
  --model-type diffusion --model-variant fl2va --host 127.0.0.1 --port 30088 --master-port 30090 \
  --num-gpus 8 --tp-size 1 --sp-degree 8 --ulysses-degree 8 --ring-degree 1 \
  --dit-cpu-offload false --component-residency text_encoder=layerwise-offload \
  --pin-cpu-memory true --minimax-h3-adaln-online true \
  --component-quantizations.transformer mxfp8 \
  --component-quantization-ignored-layers.transformer token_refiner final_layer condition_proj adaln_proj \
  --minimax-h3-lightvae-decoder-path /models/LightVAE12 --vae-config.decoder-tile-batch 2 \
  --component-attention-backends video-vae=fa --warmup-steps 4 --warmup-mode server \
  --enable-breakable-cuda-graph false --enable-torch-compile false \
  --attention-backend ascend_sparse_attn --attention-backend-config "$SPARSE_CONFIG" \
  --output-path "/results/h3-a5-combined/E4/server-media"
```

Send a T2VA request to model `minimax-h3-a5`, without conditions, with four steps,
shifts 12/3, seed 1101, `quality="lossless"`, 768p and 16:9. Use saved-file delivery
(`save_output=true`, `return_file_paths_only=true`), no raw frames, interpolation
or upscaling; compact NPU output requires this path. Set
`target.duration_seconds=15` for E1–E4. E1's native 17n+5 frame grid
rounds 15 seconds up to 362 frames (15.08 seconds at 24 FPS): three latent chunks,
four updates per chunk (12 updates/forwards total), one final AV decode/mux.
No RGB chunk client or intermediate AV encode/decode is used.
Server-internal warmup remains native; the first normal 15-second request exercises
the latent continuation path.
Change `sparsity` in `SPARSE_CONFIG`, window overlap with
`SGLANG_H3_WINDOW_OVERLAP`, and window count with `SGLANG_H3_WINDOW_COUNT`.
Use the same accepted RFv3 MXFP4 policy for E1/E3/E4; omit `num_steps` and runtime
geometry. These commands select .05 overlap, which produced 25.84 s median in
three A3 runs; .15 produced 27.36 s over ten runs and is the report's stability
candidate. Neither setting establishes A5 quality. Change the overlap export to
.15 when evaluating that candidate. Media goes under `/results/h3-a5-combined/E1`–`E4`;
dispatch receipts and
logs use the server terminal. Per-rank loader precision auditing is omitted from
these minimal commands. Dense MXFP8 and RFv3 MXFP4 require compatible MindIE-SD support;
no BF16 or Sparse MIX substitution. Latent guide conditioning on the T2VA/FL2VA
checkpoint, MXFP8/MXFP4 dispatch, 15-second HBM fit and quality remain unvalidated;
no A5 latency or quality winner has been measured.

Online AdaLN rebuilds from native-layout merged weights and supports this online
MXFP8 configuration with the listed protected projections. The NPU MXFP8 adapter
accepts BF16 activations, so the existing NPU fused modulation path remains legal;
this does not enable the separate prequantized-tuple fast path. The inherited
LightVAE rotary cache, NPU RMSNorm/RoPE paths, QKV packing and synchronization
reductions remain in the branch. Tile batch 2, pinned CPU memory and layerwise
text-encoder offload are retained. Window workspace reuse is enabled for E2–E4.
The stage-NaN scan is disabled as in the Phase 7 performance recipe.

The groups=2 setting enables available NPU QKV packing; actual collective head
pipelining and direct postprocessing in the Phase 7 NPU implementation require
Laser, so they are not claimed for FA/RFv3. AdaLN memo is separate from online
AdaLN, is bypassed by its cache, and regressed in the report; it is not enabled.
Graph capture, rectangular VAE tiles, W8A8-specific fusion and other regressed or
incompatible experiments are not part of these MXFP8 recipes. No new kernels,
dependencies or device measurements are introduced.

<p align="center" id="sglangtop">
<img src="https://raw.githubusercontent.com/sgl-project/sglang/main/assets/logo.png" alt="SGLang" width="400">
</p>

<p align="center">
  <a href="https://pypi.org/project/sglang/"><img src="https://img.shields.io/pypi/v/sglang?style=flat&amp;label=PyPI&amp;labelColor=555555&amp;color=orange" alt="PyPI version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat&amp;labelColor=555555" alt="License: Apache 2.0"></a>
  <a href="https://pypistats.org/packages/sglang"><img src="https://img.shields.io/pypi/dm/sglang?style=flat&amp;label=Downloads&amp;labelColor=555555&amp;color=blue" alt="PyPI downloads per month"></a>
</p>

<p align="center">
  <a href="https://docs.sglang.io/">Docs</a> |
  <a href="https://cookbook.sglang.io/">Cookbook</a> |
  <a href="https://www.sglang.io/">Website</a> |
  <a href="https://lmsys.org/blog/">Blog</a> |
  <a href="https://slack.sglang.io/">Slack</a>
</p>

SGLang is an open-source inference framework for large language, vision-language, and diffusion models, optimized for agentic workloads, large-scale serving, and RL rollouts. [SGLang Diffusion](https://docs.sglang.io/docs/sglang-diffusion) is its built-in engine for image, video, audio, and action generation, included in this repository and the `sglang` Python package.

👋 Get started below, or meet the community at [SGLang Events](https://www.sglang.io/events), including meetups, developer meetings, workshops, and office hours.

> **[SGLang Summit 2026: Meet the builders of open AI](https://www.sglang.io/summit)**<br>
> **Our flagship annual gathering · November 12–13 · San Francisco**
>
> Go deep on inference, training, and AI hardware through technical talks, live demos, and hands-on workshops. Bring your deployment challenges and meet the engineers and researchers building the stack.

## Get Started

Pull the Docker image, which includes SGLang and its dependencies:

```bash
docker pull lmsysorg/sglang:latest
```

Alternatively, install SGLang in an activated Python environment with uv:

```bash
uv pip install --prerelease=allow sglang
```

Next, launch your model:

- [Quickstart](https://docs.sglang.io/docs/get-started/quickstart): Run your first model and send a request.
- [Cookbook](https://cookbook.sglang.io/): Choose your model and hardware to get a ready-to-run launch command.

## Supported Hardware

SGLang supports a wide range of GPUs, TPUs, NPUs, CPUs, and Apple Silicon platforms.

| Platform | Representative hardware |
| --- | --- |
| [NVIDIA](https://docs.sglang.io/docs/hardware-platforms/nvidia-gpus) | B200/B300/GB200/GB300; H100/H200/H800/H20; A100; RTX 30/40/50 series, RTX 6000 Ada / PRO 6000; DGX Spark, Jetson Orin |
| [AMD](https://docs.sglang.io/docs/hardware-platforms/amd_gpu) | Instinct MI300X, MI325X, MI350X, MI355X |
| [Google TPU](https://docs.sglang.io/docs/hardware-platforms/tpu) | v6e, v7; [SGLang-TorchTPU](https://github.com/sgl-project/sglang-torchtpu) / [SGL-JAX](https://github.com/sgl-project/sglang-jax) |
| Intel ([GPU](https://docs.sglang.io/docs/hardware-platforms/xpu) / [CPU](https://docs.sglang.io/docs/hardware-platforms/cpu_server)) | Arc / Arc Pro B-Series GPUs, Xeon CPUs |
| [Apple Silicon](https://docs.sglang.io/docs/hardware-platforms/apple_metal) | Macs via Metal / MLX |
| [Huawei Ascend](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation) | A2, A3, 950PR/DT NPUs |
| [Moore Threads](https://docs.sglang.io/docs/hardware-platforms/mthreads_gpu) | MTT S5000 GPUs |

Integrations in progress: AWS Trainium, [Alibaba T-Head PPU](https://github.com/sgl-project/sglang/issues/37519), [Cambricon MLU](https://github.com/sgl-project/sglang/pull/26898), Qualcomm QAIC, MetaX, Hygon HCU/DCU, Iluvatar CoreX, and more.

SGLang-TorchTPU brings the SGLang serving engine to Google TPUs through PyTorch, torch_tpu, and Pallas kernels. It supports LLM and vision-language serving on TPU7x (Ironwood), including tensor and expert parallelism across hosts. SGL-JAX provides the JAX-based TPU serving path.

See the [Cookbook](https://cookbook.sglang.io/) and platform guides for model compatibility and setup.

## SGL Ecosystem

| Area | Projects | Purpose |
| --- | --- | --- |
| Diffusion | [SGLang Diffusion](https://docs.sglang.io/docs/sglang-diffusion/installation) | Built into SGLang for image, video, audio, and action generation. |
| Audio | [SGLang Omni](https://github.com/sgl-project/sglang-omni) | Audio model serving for text-to-speech (TTS) and automatic speech recognition (ASR). |
| Speculative Decoding | [SpecForge](https://github.com/sgl-project/SpecForge) | Train draft models for speculative decoding and deploy them with SGLang. |
| RL and Post-Training | [Miles](https://github.com/radixark/miles), [slime](https://github.com/THUDM/slime), [AReaL](https://github.com/inclusionAI/AReaL), [Tunix](https://github.com/google/tunix), [verl](https://github.com/volcengine/verl) | Training frameworks that integrate SGLang for rollout generation. |
| Deployment and Orchestration | [RBG](https://github.com/sgl-project/rbg), [llm-d](https://llm-d.ai/docs/dev/operations/disaggregation/sglang), [Ray Serve](https://docs.ray.io/en/latest/serve/llm/user-guides/sglang.html), [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/backends/sg-lang/reference-guide) | Deploy and scale SGLang inference services with routing, load balancing, and cluster orchestration. |
| Education | [Mini-SGLang](https://github.com/sgl-project/mini-sglang), [zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang), [DeepLearning.AI course](https://www.deeplearning.ai/short-courses/efficient-inference-with-sglang-text-and-image-generation/) | Learn inference engine design and efficient text and image generation through code and hands-on courses. |

## Development and Contributing

Contributions are welcome, from bug fixes and documentation to model support and performance improvements.

### Development setup

Start from the `lmsysorg/sglang:dev` Docker image, which provides development tools and most dependencies. Clone or mount your SGLang checkout inside the container, then install it in editable mode from the repository root so tests use your local Python changes:

```bash
pip install -e "python"
```

In an activated virtual environment, you can use `uv pip install --prerelease=allow -e "python"` instead. See the [development guide](https://docs.sglang.io/docs/developer_guide/development_guide_using_docker) for container setup and testing.

### Contribute

1. Fork the repository and create a branch for your changes. For larger changes, discuss your proposal in a [GitHub issue](https://github.com/sgl-project/sglang/issues) or on [Slack](https://slack.sglang.io/).
2. Make your changes, run the relevant tests, and add regression coverage for fixes or new behavior. Run `pre-commit run --all-files` before submitting.
3. Open a pull request describing the change and how you tested it. Include benchmarks or accuracy evaluations when relevant.

See the [contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide) for formatting, testing, and pull request instructions. Documentation contributors can start with the [docs guide](docs/README.md).

## Community and Sponsorship

SGLang is hosted by [LMSYS](https://lmsys.org/about/), a non-profit open-source organization.

- **Community discussions:** Join [Slack](https://slack.sglang.io/) for technical questions and development discussions.
- **Events:** Find meetups, workshops, and office hours on [SGLang Events](https://www.sglang.io/events).
- **Updates:** Follow [X](https://x.com/lmsysorg) and [LinkedIn](https://www.linkedin.com/company/sgl-project/) for project updates, and the [LMSYS Blog](https://lmsys.org/blog/) for release announcements and technical articles.
- **Project resources:** Explore the [documentation](https://docs.sglang.io/), [Cookbook](https://cookbook.sglang.io/), [roadmap](https://roadmap.sglang.io/), [release notes](https://github.com/sgl-project/sglang/releases), [issue tracker](https://github.com/sgl-project/sglang/issues), and [contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide).
- **Contact Us:** For enterprise adoption and deployment, technical consulting, sponsorship, or partnership inquiries, please contact [sglang@lmsys.org](mailto:sglang@lmsys.org).
- **Contributor sponsorship:** Long-term active SGLang contributors are eligible for coding agent sponsorship, including Cursor, Claude Code, or OpenAI Codex. To apply, email [sglang@lmsys.org](mailto:sglang@lmsys.org) with links to your key commits or pull requests.

## Trusted by Industry and Research

SGLang serves production workloads across AI labs, cloud platforms, enterprises, and universities.

<img src="assets/adoption.png" alt="Organizations adopting SGLang" width="800">

## Acknowledgment
We learned the design and reused code from the following projects: [Guidance](https://github.com/guidance-ai/guidance), [vLLM](https://github.com/vllm-project/vllm), [LightLLM](https://github.com/ModelTC/lightllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [Outlines](https://github.com/outlines-dev/outlines), and [LMQL](https://github.com/eth-sri/lmql).
