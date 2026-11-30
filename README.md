# SGLang: Fast inference for LLMs and multimodal models

## MiniMax-H3: four A5 combined experiments

Experimental branch `research/h3-a5-combined`, based on A5 commit `a74b82ca45`.
Run directly in the existing A5 environment with this checkout mounted. No launcher
or benchmark framework is needed. Required: 8 Ascend 950/A5 NPUs, compatible
torch_npu/CANN/MindIE-SD, existing ffmpeg/ffprobe, an **offline-merged FlashGen4**
checkpoint and **LightVAE12** decoder. The verified manifest's `model` and
`decoder.path` must point to those local model paths; runtime LoRA is prohibited.

| Experiment | DiT weights | Attention | Temporal execution |
| --- | --- | --- | --- |
| E1 | MXFP8, protected conditioning/final projections | MXFP4 RFv3 | Three sequential RGB continuation chunks, existing raw AV stitching |
| E2 | Same | Dense MXFP8 FA via MindIE-SD | W3, LLLL, shifted, .08; 4 updates / 12 forwards |
| E3 | Same | MXFP4 RFv3 | W3, LLLL, shifted, .08; 4 updates / 12 forwards |
| E4 | Same | MXFP4 RFv3 | W4, LLLL, shifted, .08; 4 updates / 16 forwards |

### Setup (same shell for server and client)

Replace the three input paths. Use the **same accepted sparse policy** for E1/E3/E4;
it must enable all four steps. Its actual MXFP4 scales/provider need device validation.
The sparse policy file is an existing JSON object with `sparse_type: "rf_v3"`,
`precision: "mxfp4"`, `block_size: 256`, `sparsity`, accepted scale settings and
`skip_first_steps: 0`, `skip_last_steps: 0`. Sparse MIX is not MXFP4.

```bash
set -euo pipefail
export MANIFEST=/models/flashgen4-manifest.json
export RECEIPT=/models/flashgen4-verified-receipt.json
export SPARSE_POLICY=/models/a5-rfv3-mxfp4-policy.json
export OUT=/tmp/h3-a5-combined-$(date +%Y%m%d-%H%M%S)
export PROMPT='A curious raccoon explores a garden, with ambient sound.'
export RESEARCH=test/manual/minimax_h3_realtime/research
export PYTHONPATH="$PWD/python:$PWD/$RESEARCH${PYTHONPATH:+:$PYTHONPATH}"
for key in ${!H3_@} ${!SGLANG_@} ${!MINDIE_SD_@}; do unset "$key"; done
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
identity_env=$(python3 - <<'PY'
import os, shlex
from checkpoint_contract import digest, load_verified, model_id
m = load_verified(os.environ['MANIFEST'], os.environ['RECEIPT'], expected_family='flashgen4')
if not m['decoder'].get('path'):
    raise ValueError('Use the verified FlashGen4 + LightVAE12 manifest')
for key, value in dict(MODEL=m['model'], LIGHTVAE=m['decoder']['path'],
                       ID=digest(m), SERVED=model_id(digest(m))).items():
    print('export ' + key + '=' + shlex.quote(value))
PY
)
eval "$identity_env"
SPARSE_CONFIG=$(python3 - <<'PY'
import json, os
p = json.load(open(os.environ['SPARSE_POLICY']))
if p.pop('num_steps', 4) != 4 or p.get('precision') != 'mxfp4' or p.get('sparse_type') != 'rf_v3':
    raise ValueError('Use a four-step RFv3 MXFP4 policy')
if p.get('skip_first_steps', 0) != 0 or p.get('skip_last_steps', 0) != 0:
    raise ValueError('E1/E3/E4 require sparse attention at every step')
p.update(skip_first_steps=0, skip_last_steps=0)
print(json.dumps(p))
PY
)
export SPARSE_CONFIG
export SGLANG_H3_A5_STACK=1 SGLANG_H3_LOG_DENOISE=1
export SGLANG_H3_RESEARCH_FAMILY=flashgen4 SGLANG_H3_RESEARCH_STEPS=4
export SGLANG_H3_RESEARCH_VIDEO_SHIFT=12 SGLANG_H3_RESEARCH_AUDIO_SHIFT=3
export SGLANG_H3_DENOISE_RUNGS=1000,700,400,150
export SGLANG_H3_QUANT_METHOD=mxfp8 SGLANG_H3_QUANT_CHECKPOINT="$ID"
export SGLANG_H3_QUANT_SOURCE=$(git rev-parse HEAD)
export SGLANG_H3_QUANT_PLACEMENT="$ASCEND_RT_VISIBLE_DEVICES:TP2:SP4:Ulysses4:Ring1"
mkdir -p "$OUT"
printf 'export OUT=%q PROMPT=%q SERVED=%q ID=%q PYTHONPATH=%q\n' \
  "$OUT" "$PROMPT" "$SERVED" "$ID" "$PYTHONPATH" > "$OUT/client-env.sh"
echo "Client terminal: source $OUT/client-env.sh"
python3 "$RESEARCH/quantization_cases.py" Q5 "$ID" "$SGLANG_H3_QUANT_PLACEMENT" \
  "$SGLANG_H3_QUANT_SOURCE" "$OUT/quantization-selection.json" > "$OUT/weight-selection.txt"
for experiment in E1 E2 E3 E4; do
  mkdir "$OUT/$experiment"
  cp "$OUT/quantization-selection.json" "$OUT/$experiment/"
done
common=(--model-path "$MODEL" --served-model-name "$SERVED"
  --model-type diffusion --model-variant fl2va --host 127.0.0.1 --port 30088 --master-port 30090
  --num-gpus 8 --tp-size 2 --sp-degree 4 --ulysses-degree 4 --ring-degree 1
  --dit-cpu-offload false --component-residency text_encoder=layerwise-offload
  --pin-cpu-memory true --minimax-h3-adaln-online false
  --component-quantizations.transformer mxfp8
  --component-quantization-ignored-layers.transformer token_refiner final_layer condition_proj adaln_proj
  --minimax-h3-lightvae-decoder-path "$LIGHTVAE" --vae-config.decoder-tile-batch 2
  --component-attention-backends video-vae=fa --warmup-steps 4 --warmup-mode server
  --enable-breakable-cuda-graph false --enable-torch-compile false)
```

### Start one server

Run **one** command below in the setup shell. It occupies that terminal; run the
client in another terminal after running the printed `source .../client-env.sh`
command. Stop the server before changing experiments. Per-command window
variables do not persist into another case. Generic server warmup does not cover
the real window/chunk workload; use the corresponding client once for warmup
before recording a measured request (use fresh client output paths).

E1 — sparse RGB continuation server:

```bash
SGLANG_H3_QUANT_AUDIT="$OUT/E1" SGLANG_H3_WINDOW_WORKSPACE=0 \
sglang serve "${common[@]}" --attention-backend ascend_sparse_attn \
  --attention-backend-config "$SPARSE_CONFIG" --output-path "$OUT/E1/server-media" \
  2>&1 | tee "$OUT/E1/server.log"
```

E2 — **dense** quantized attention, no sparse backend or fallback:

```bash
SGLANG_H3_QUANT_AUDIT="$OUT/E2" SGLANG_H3_WINDOW_MODE=global-local \
SGLANG_H3_WINDOW_COUNT=3 SGLANG_H3_WINDOW_POLICY=LLLL \
SGLANG_H3_SEAM_POLICY=shifted SGLANG_H3_WINDOW_OVERLAP=0.08 SGLANG_H3_WINDOW_WORKSPACE=1 \
sglang serve "${common[@]}" --attention-backend fa \
  --attention-backend-config '{"precision":"mxfp8"}' --output-path "$OUT/E2/server-media" \
  2>&1 | tee "$OUT/E2/server.log"
```

E3 — three sparse windows:

```bash
SGLANG_H3_QUANT_AUDIT="$OUT/E3" SGLANG_H3_WINDOW_MODE=global-local \
SGLANG_H3_WINDOW_COUNT=3 SGLANG_H3_WINDOW_POLICY=LLLL \
SGLANG_H3_SEAM_POLICY=shifted SGLANG_H3_WINDOW_OVERLAP=0.08 SGLANG_H3_WINDOW_WORKSPACE=1 \
sglang serve "${common[@]}" --attention-backend ascend_sparse_attn \
  --attention-backend-config "$SPARSE_CONFIG" --output-path "$OUT/E3/server-media" \
  2>&1 | tee "$OUT/E3/server.log"
```

E4 — four sparse windows:

```bash
SGLANG_H3_QUANT_AUDIT="$OUT/E4" SGLANG_H3_WINDOW_MODE=global-local \
SGLANG_H3_WINDOW_COUNT=4 SGLANG_H3_WINDOW_POLICY=LLLL \
SGLANG_H3_SEAM_POLICY=shifted SGLANG_H3_WINDOW_OVERLAP=0.08 SGLANG_H3_WINDOW_WORKSPACE=1 \
sglang serve "${common[@]}" --attention-backend ascend_sparse_attn \
  --attention-backend-config "$SPARSE_CONFIG" --output-path "$OUT/E4/server-media" \
  2>&1 | tee "$OUT/E4/server.log"
```

### Generate video with audio

E1 client — existing sequential FL2VA continuation, three chunks, direct AV stitch:

```bash
python3 - <<'PY' > "$OUT/E1/chunks.json"
import json, os
d = dict(family='flashgen4', manifest_sha256=os.environ['ID'])
print(json.dumps(dict(mode='continuation', duration_s=15, window_frames=124,
    overlap_frames=1, stitch_raw=True, expected_canvas=[1344, 768], deployment=d,
    endpoints=[dict(url='http://127.0.0.1:30088', devices=list(range(8)), deployment=d)],
    request=dict(model=os.environ['SERVED'], prompt=os.environ['PROMPT'], seed=1101,
        num_inference_steps=4, flow_shift=12, audio_flow_shift=3, quality='lossless',
        target=dict(short_edge=768, aspect_ratio='16:9')))))
PY
python3 test/manual/minimax_h3_realtime/research/h3_chunks.py \
  "$OUT/E1/chunks.json" --output "$OUT/E1/client"
```

E2/E3/E4 client — change `EXPERIMENT` to match the running server:

```bash
export EXPERIMENT=E2
python3 - <<'PY'
import json, os, time
from pathlib import Path
from threading import Event
from checkpoint_contract import assert_endpoint, validate_request
from h3_chunks import Client
out = Path(os.environ['OUT']) / os.environ['EXPERIMENT'] / 'client'
out.mkdir(exist_ok=False)
client = Client('http://127.0.0.1:30088', 1800)
assert_endpoint(client, os.environ['SERVED'])
request = dict(model=os.environ['SERVED'], prompt=os.environ['PROMPT'], task='t2va',
    conditions=[], target=dict(short_edge=768, aspect_ratio='16:9', duration_seconds=15),
    num_outputs_per_prompt=1, num_inference_steps=4, flow_shift=12, audio_flow_shift=3,
    seed=1101, quality='lossless')
validate_request(request, 'flashgen4', os.environ['SERVED'])
(out / 'request.json').write_text(json.dumps(request, indent=2))
started = time.perf_counter()
response = client.generate(request, out / 'video.mp4', Event())
result = dict(e2e_s=time.perf_counter() - started, response=response)
(out / 'result.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
PY
```

Change `sparsity` in the accepted policy JSON and regenerate `SPARSE_CONFIG` to
change sparsity (higher means more sparsity); keep it identical for E1/E3/E4.
Change `SGLANG_H3_WINDOW_OVERLAP` for overlap, measured against nominal F/N window
length, and `SGLANG_H3_WINDOW_COUNT` for 3/4 windows. E1 chunk overlap uses
`overlap_frames` instead. These four definitions use the values in the table.

Outputs: `$OUT/E*/client/`, server media under `$OUT/E*/server-media/`, logs under
`$OUT/E*/server.log`, per-rank weight receipts `precision-rank-*.json` beside them.
Logs retain window geometry, actual update/forward counts and sparse dispatch
receipts. The FA log must identify `provider=mindiesd, precision=mxfp8` for E2.
Provider-owned sparse quantized operands/scales are not directly observed by the
existing receipts. Missing MindIE-SD `quant_attention`/native MXFP8 support blocks
E2; missing explicit RFv3 MXFP4 video-span support blocks E1/E3/E4. Do not substitute
BF16 or Sparse MIX. HBM fit, AV quality, dispatch and performance remain unverified;
no tests, inference, profiling or device checks were run for this branch.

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
