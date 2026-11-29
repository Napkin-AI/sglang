# Phase 7 Task 04 — one independent VDN candidate

Implementation is experimental and device-validation-pending. No model download,
installation, hardware run or overnight queue. C1 keeps its FlashGen4 checkpoint,
four-step schedule, pinned LightVAE12 and original flags. No C1/model combination
was added. Source triage completed against live upstream PRs on 2026-11-29.

| Candidate | Exact upstream source | Readiness and decision |
|---|---|---|
| VDN-H3 | [SGLang #45181](https://github.com/sgl-project/sglang/pull/45181) head `3c158dc8703202ba46e756a917ae2ff50c350a8b`, open, three files | Selected bounded adaptation into Phase 7. Existing model/linear branch/overlay retained; NPU FIA segments, dense refiner and ordered Ulysses return paths added. Untested on NPU. |
| pi-H3 | [#52223](https://github.com/sgl-project/sglang/pull/52223) merged as `c3fb73c7f7e55344034141cb5ee216673ae1b504`, head `369e11f28a0292e7b20c577064b63876c28e4fd9`, 20 files | DWD explicitly requires PyTorch CUDA varlen attention. Independent ready upstream lane, not ported. `4step-vae`/`2step-vae` can be considered separately; NPU compatibility unverified. |
| TAEH3 | [#37998](https://github.com/sgl-project/sglang/pull/37998) head `3a5975bd86e9e7f372f0e4357ff7a91bd152f3c2`, open, four files | Needs TAEHV package and exact `taeh3.pth`. Neither local availability nor NPU contract established. Deferred, no generic `taehv.pth` substitution. |
| LiveVAE | [LiveVAE README](https://github.com/MeiGen-AI/LiveVAE/blob/main/README.md) at main, inspected 2026-11-29 | README says inference code and weights are coming later. Not a ready integration; no kernel/dependency work. Published figures are not LightVAE12/A3 measurements. |
| FastH3 Dense | [Omni #7149](https://github.com/vllm-project/vllm-omni/pull/7149) merged as `817f5d0e4d12751020a2ed8d7886b821eb605467`, head `74726e6bd049233e58693ec6eca0dcdd0406fdfe` | Independent existing Omni recipe only. Native base FL2VA plus `FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA`, `dense-datafree/adapter_model.safetensors`, mixed fusion with `validate_fully_applied()`. Native sigma ladder `[0.999,0.749,0.5,0.25,0]`; no FlashGen manifest or second LoRA merge. |

## VDN implementation and provenance

The selected changes adapt the three Apache-2.0 SGLang PR #45181 deltas, without
merging/cherry-picking its branch: Ascend varlen FIA in the softmax decomposition,
Ascend FA for dense token-refiner calls, NPU backend resolution and sequential
current-stream softmax/linear work with both ordered return all-to-alls retained.
The existing trained softmax gates, Video Delta branch, spatial/temporal convs,
absolute positions, TP projections and scheduler are retained. No new sparse
kernel, quantized attention, MXFP or graph support was developed.

Additional admission fixes restrict this new NPU lane to unquantized components
and reject indivisible Ulysses head shards before any exchange. The CUDA path
remains as before. H3 has 56 heads: initial 8 devices / TP2 / SP4 / Ring1 gives
28 local heads / 4 = 7. Sixteen devices / TP2 / SP8 would require padding;
VDN has no Laser-padding contract and that topology is rejected. Do not reuse
C1's padded-head flags or assume 16 devices are admitted.

Model: `OpenVDN/vdn-minimax-h3`, stage-dmd-step-250, eight steps. Existing SGLang
overlay `kevin-mi/VDN-H3-overlay` is pinned to
`7de18275dddfe59da36a234e222bcdd274963bc3`; it assembles the native base, linear
branch and default/turbo adapters. Require existing materialized overlay metadata
and verify source/base/adapter file hashes; do not add runtime LoRA again.
Sampling uses the existing VDN eight-update schedule with video/audio shifts
12/3, not FlashGen4 rungs. T2VA first, original 24-FPS AV; no windowing, lowered
FPS, online AdaLN, INT8, LightVAE replacement or Cache-DiT in this screen.

SGLang code and upstream VDN code are Apache-2.0. VDN weights are separate
MiniMax-H3 derivatives under the MiniMax-H3 Community License Agreement, as
stated in the [upstream VDN License section](https://github.com/OpenVDN/vdn-minimax-h3#license). pi-H3 weights also retain
the MiniMax-H3 Community License Agreement. No external implementation or model
license is implicitly replaced by this code change.

## Prepared VDN launch and request — device agent only

Use a fresh shell and separate process/output directory. Set VDN_MODEL to an
EXISTING fully materialized native VDN overlay with architecture metadata,
never the plain base H3 or a FlashGen manifest. No automatic model preparation
is authorized. Offline resolution must fail if required files are absent.
Record source SHA/clean diff, all model/overlay hashes and installed ABIs.

```bash
cd "${PHASE7_REPO:?Set the final clean Phase 7 checkout}"
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_H3_LOG_DENOISE=1
# Fresh shell: only the receipt log above; no H3 experiments or Cache-DiT controls.
sglang serve --model-path "${VDN_MODEL:?Existing materialized VDN overlay}" \
 --served-model-name vdn-h3-phase7 --num-gpus 8 --tp-size 2 --ulysses-degree 4 --ring-degree 1 \
 --attention-backend hybrid_window_attn_h3 \
 --component-attention-backends video-vae=fa \
 --enable-torch-compile false --enable-breakable-cuda-graph false --port 30104
```

In a separate client shell with the same checkout import path and offline env:

```bash
python3 - "${VDN_OUTPUT:?Absolute MP4 path outside checkout}" <<'PYVDN'
from pathlib import Path
import sys
from threading import Event
sys.path.insert(0, 'test/manual/minimax_h3_realtime/research')
from h3_chunks import Client
output = Path(sys.argv[1])
if not output.is_absolute():
    raise SystemExit('VDN_OUTPUT must be absolute')
payload = dict(model='vdn-h3-phase7',
    prompt='A curious raccoon explores a quiet forest in one continuous shot.',
    task='t2va', conditions=[], target=dict(short_edge=768, aspect_ratio='16:9',
    duration_seconds=15), num_outputs_per_prompt=1, num_inference_steps=8,
    flow_shift=12.0, audio_flow_shift=3.0, seed=1101, quality='exact')
print(Client('http://127.0.0.1:30104', 1800).generate(payload, output, Event()))
PYVDN
```

Require actual HYBRID_WINDOW_ATTN_H3 transformer resolution, dense Ascend FIA
segments AND a nonzero trained linear branch at non-full-cover geometry, plus
ordered HCCL returns and both output projections. Dense refiner attention is
expected; a global SDPA result is not hybrid execution. The CUDA-specialized
VDN kernels stay ineligible on NPU, so the linear branch uses existing eager
PyTorch operators: FP32 frame statistics, Cholesky and solve_triangular. Their
installed NPU support, absence of CPU fallback, memory fit and useful E2E remain
blockers until probed by the authorized device agent. No device outcome exists.

Check full 1344x768 / 362 frames / 24 FPS / complete audio and AV sync. Compare
against Phase 7 native and C1, retaining the fact that this is another trained
model and the initial VDN lane uses its native video VAE, not LightVAE12. Timing
must include all work; no native36-to-LightVAE12 extrapolation or NFE speedup.
Use one warm screen, then only promising repeats and multi-prompt/seed quality
review. If unsupported, retain the working C1 and report the exact failed ABI;
do not switch to dense attention and label it VDN.

## Independent upstream alternatives, not enabled in Phase 7

pi-H3: use a separate existing checkout at merge
`c3fb73c7f7e55344034141cb5ee216673ae1b504`. Its overlay pins source
`4a864589b0fac3d14768f932c930c4dcf1a17b56` and overlay
`b3a0e7fd604b449e8f7a5cd4621eecc0cc3d7e5d`. Native raw knots are exactly
2-step `[0.93,0.34875]`, 4-step `[0.96,0.693333333333,0.426666666667,0.16]`,
then terminal zero and independent shifts 12/3. Overlay applies adapters and base
replacements once; upstream explicitly says not to pass --lora-path. This
supersedes the earlier assumption that the ready recipe needed runtime LoRA.
DWD needs CUDA; do not label it NPU-ready. With already cached artifacts, the
upstream reference command is `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 sglang serve
--model-path Lakonik/pi-H3 --model-variant 4step --port 30105` on supported CUDA.
A separate NPU feasibility probe may use `4step-vae`; no A3 claim is established.

FastH3 Dense: use an existing Omni checkout at
`817f5d0e4d12751020a2ed8d7886b821eb605467` and the existing verified prefused native
FL2VA directory. The exact offline preparation and launch recipe is in #7149;
its preparation uses component symlinks, so it is not the FlashGen self-contained
manifest contract. No --lora-path after fusion. No preparation/download ran here.
TAEH3 remains an external PR checkout requiring exact taeh3 weights; LiveVAE
remains unreleased. Optional quality=high/cache work was skipped to preserve
correction/integration reserve.
