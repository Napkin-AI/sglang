# Phase 7 device handoff — prepared, not executed

Do not launch a queue without separate device-agent authorization. Keep a clean
Phase 6 checkout at `04e3fbec96f51a838f150e02e938ed2000635580` and a separate
clean Phase 7 checkout. Use the same existing verified offline-merged FlashGen4
manifest/receipt and pinned 12-layer LightVAE. No runtime LoRA, Cache-DiT,
rectangular tile, Q2, sparse or MXFP controls in C1.

Use the source/checkpoint/container/device setup in frozen `FINAL_DEVICE_HANDOFF.md`.
For each case reset environment in a fresh shell/container execution: unset all
`H3_*` and `SGLANG_H3_*` inherited experiment controls before setting the explicit
contract, source SHA, topology and selected case. Also explicitly unset
`SGLANG_DIFFUSION_SYNC_STAGE_PROFILING`, set
`SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=0`, disable Cache-DiT, and retain the
full visible-device list. Do not modify a running server queue or its script.
The historical Phase 6 final candidate command includes a rectangular tile:
**omit it** when reproducing the actual reported C1 below.

```bash
launcher=test/manual/minimax_h3_realtime/research/run_a3_windowing.sh
# Required in both checkouts: existing checkpoint manifest/receipt, container
# checkout path, source SHA, artifact prefix outside source; see frozen guide.
export H3_NUM_GPUS=16 H3_SP_SIZE=8 H3_RING_SIZE=1 H3_LASER16=1
export H3_PROMPT='A curious raccoon explores a quiet forest in one continuous shot.'
export H3_SEED=1101 H3_QUALITY=lossless H3_PROFILE=0 H3_REPEATS=3
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
bash "$launcher" B0 "${H3_ARTIFACT_PREFIX:?}/native"
H3_ADALN_ONLINE=true H3_WINDOW_POLICY=LLLL H3_SEAM_POLICY=shifted \
 SGLANG_H3_WINDOW_WORKSPACE=1 SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2 \
 SGLANG_H3_NPU_FRAME_TRANSFER=1 SGLANG_H3_LASER_DIRECT_POSTPROCESS=1 \
 SGLANG_H3_NPU_FUSED_MODULATION=1 \
 bash "$launcher" W2 "$H3_ARTIFACT_PREFIX/c1"
```

Run matched Phase 6/7 native and C1 first. Compare identical saved latents before
codec for restored VAE FP32 boundaries, plus PCM, full frame order/count and AV
sync. Admission: T2VA, 15 requested seconds, 1344x768, 362 frames / 24 FPS.
Each C1 ablation removes only one workspace/groups/direct-Laser/fused-norm flag.
Profile normal/slow C1 pairs separately with `H3_PROFILE=1`; retain all rank
step/window traces, memory snapshots, actual operator dispatch and 4 updates /
8 logical calls. Profiled requests are excluded from latency aggregates.

Failure probes: use a disposable encoder `ffmpeg` wrapper that exits nonzero
only for the targeted request, confirm all ranks fail and partial MP4 is removed,
restore normal encoder and complete another request on the same server. Submit a
second long request and invoke the server's actual cancellation route while
VAE/encoding is active; confirm cancellation receipt, bounded queue/event cleanup
and subsequent successful request. Abandoning polling is not cancellation.
Malformed owner audio normalization must propagate through the AV error broadcast
after video collectives. Host source review does not validate distributed failure.

Then 10 sequential warmed C1 requests on one server; record every slow success.
Record full source SHA/clean diff, checkpoint/manifest hashes, topology, installed
ABIs, actual depth/dtypes/dispatch, raw E2E, stages (possibly overlapping), rank
NFE and allocated/reserved/free HBM. One warm screen, three promising repeats,
five final repeats; median/mean/max/n, full AV and multi-prompt/seed human review.
No source-based acceleration, quality acceptance or stall-elimination claim.

## Task 02 temporal screens

Use `PHASE7_CASES.json` as the compact case manifest. Explicitly reset the new
`SGLANG_H3_WINDOW_COUNT` on every case, including native/Phase 6; no inherited
experimental env. The existing launcher is the executor; this manifest does not
start any job. Keep default 24 FPS and original four rungs and shifts throughout.

Use this explicit C1 wrapper in a fresh shell after the checkpoint/container/
topology setup above. It resets the changed controls for every invocation and
accepts only per-case overrides before calling the existing launcher:

```bash
run_c1_case() {
    local name=$1
    shift
    env -u H3_QUANT_CASE -u H3_QUANT_REFERENCE -u SGLANG_H3_VAE_TILE_SHAPE \
      -u SGLANG_H3_VAE_TILE_MIN_FREE_BYTES -u SGLANG_DIFFUSION_SYNC_STAGE_PROFILING \
      H3_ADALN_ONLINE=true H3_WINDOW_POLICY=LLLL H3_SEAM_POLICY=shifted \
      H3_QUALITY=lossless H3_PROFILE=0 H3_SEED=1101 \
      H3_PROMPT='A curious raccoon explores a quiet forest in one continuous shot.' \
      SGLANG_H3_WINDOW_COUNT=2 SGLANG_H3_WINDOW_OVERLAP=0.08 \
      SGLANG_H3_WINDOW_WORKSPACE=1 SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2 \
      SGLANG_H3_NPU_SWIGLU_QUANT=0 \
      SGLANG_H3_NPU_FRAME_TRANSFER=1 SGLANG_H3_LASER_DIRECT_POSTPROCESS=1 \
      SGLANG_H3_NPU_FUSED_MODULATION=1 "$@" \
      bash "$launcher" W2 "${H3_ARTIFACT_PREFIX:?}/$name"
}
run_c1_case c1
run_c1_case c1-overlap05 SGLANG_H3_WINDOW_OVERLAP=0.05
run_c1_case three-fixed SGLANG_H3_WINDOW_COUNT=3 H3_SEAM_POLICY=fixed
# After fixed geometry/output admission, screen deterministic shifted seams.
run_c1_case three-shifted SGLANG_H3_WINDOW_COUNT=3
```

PHASE7_CASES.json enumerates the same common settings and case overrides; each
case env overrides its common env. Profiling is a separate replay of a selected
case, excluded from timing. C1/two-window LLLL must show 4 updates/8 calls;
three-window LLLL 4/12, GLLL 4/10. Native B0 is 4/4. Count actual per-rank forwards.

Canonical F=107: two-window 8% rounds to 9 overlap latents, 5% to 5;
three-window 8% rounds to 3 per seam, 5% to 2. Verify actual video/audio ranges
and offsets in the geometry receipt. Check token counts and absolute temporal
coordinates, byte order, final frame/audio count and AV sync. Three windows
remain approximate/quality-pending even with `quality=exact`. Adaptive/context/
cosine, repack and single-window with count=3 must fail; no quantized/window
combination or 12-FPS combination was enabled. Retain native/C1 as fallback.

### Native 12 FPS blocker and bounded next experiment

No launch command exists in this branch for reduced native FPS. Do not shorten
the request, decimate a 24-FPS result, relabel FPS or enable generic RIFE as a
claim of token reduction. A future separately authorized implementation must
first establish the pinned stretch/band/cache contract for FlashGen4, then a
locally available approved interpolation backend and cancellation/output policy.

For the 15-second request, final delivery remains 362/24 s, with target frame
timestamps j/24 for j=0..361. Legal H3 native geometry is 17n+5 RGB / 5n+2 latent
frames. Aligning ceil((362/24)*12) gives 192 native RGB / 57 latent times, not
181/182; at 12 FPS these native timestamps cover more than final delivery.
The future implementation must deliberately interpolate/crop to the target grid,
retain original audio cadence/sample count (603 latent times for this control),
and record every endpoint decision. Existing 2x RIFE yields 383 frames from 192;
its generic FPS multiplication is insufficient. These are geometry requirements,
not an admitted runtime or an external-model quality prediction.

Screen native global 12->24 separately before window combinations, including
all transfers, interpolation, encode/mux and resource costs in client E2E. Any
CPU/separate-GPU backend must be identified. Require fast-motion/speech/camera/
fine-detail prompts and human AV/seam/interpolation review before promotion.

## Task 03 — selective INT8, prepared only

Implementation `42cdc9a61b`; run Q0 and quantized candidates from the SAME final
clean source SHA/checkpoint/placement. Refresh Q0 after every source change.
Q3 is a numerical lane even if the request quality string is `exact`. Attention
remains BF16. Start standalone B0, then screen C1 and three-window combinations
individually; do not run a full cross product. No LightVAE quantization was added.

First inspect the installed source/runtime ABI without launching a model:

```bash
python3 - <<'PYABI'
import torch
import torch_npu
print('torch:', torch.__version__, 'torch_npu:', torch_npu.__version__)
for name in ('npu_dequant_swiglu_quant', 'npu_dynamic_quant', 'npu_quant_matmul'):
    packet = getattr(torch.ops.npu, name, None)
    print(name, getattr(getattr(packet, 'default', None), '_schema', None))
PYABI
```

Compare the installed CANN/TorchNPU versions and schemas to the pinned source
provenance in PHASE7_CODE_STATE.md. Runtime schema/shape admission is implemented;
missing/ineligible producer takes the plain path before launch, with zero actual
producer counts. Once selected, operator errors propagate. The primary
`npu_swiglu_quant` API's width cap is too small for canonical TP2; this branch uses
`npu_dequant_swiglu_quant` with no group or dequant/smoothing scales, BF16 input,
left gate and dynamic INT8. Expected output: [M,K] INT8 + [M] FP32 dequant scale.
No grouped-MoE ABI, reciprocal-scale assumption or custom kernel was introduced.

After the same-checkout Q0 B0 run, set H3_QUANT_REFERENCE to its exact
precision-rank-0.json. Keep the Q0 path and all-rank maps as evidence. Generate
reproducible Q3 recipes from that inventory, without global dimension guesses:

```bash
python3 - "${H3_QUANT_REFERENCE:?}" "${H3_ARTIFACT_PREFIX:?}" <<'PYRECIPES'
import json
import os
from pathlib import Path
import subprocess
import sys
reference = json.loads(Path(sys.argv[1]).read_text())
source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
root = Path(sys.argv[2])
root.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, H3_QUANT_REFERENCE=sys.argv[1])
env.pop('H3_QUANT_ALLOWLIST', None)
for name, projections in [('fc1', ['mlp.fc1']), ('fc2', ['mlp.fc2']),
                          ('ffn', ['mlp.fc1', 'mlp.fc2']), ('qkv', ['attn.qkv_proj'])]:
    subprocess.run([sys.executable,
        'test/manual/minimax_h3_realtime/research/quantization_cases.py',
        'Q3', reference['checkpoint_manifest_sha256'], reference['placement'],
        source, str(root / (name + '.json')), '--allowlist-only',
        '--projections', *projections], env=env, check=True,
        stdout=subprocess.DEVNULL)
PYRECIPES
# Standalone native controls, in a fresh explicitly reset experiment shell.
H3_QUANT_CASE=Q3 H3_QUANT_ALLOWLIST="$H3_ARTIFACT_PREFIX/fc2.json" \
 H3_ADALN_ONLINE=false SGLANG_H3_NPU_SWIGLU_QUANT=0 \
 bash "$launcher" B0 "$H3_ARTIFACT_PREFIX/fc2-plain"
H3_QUANT_CASE=Q3 H3_QUANT_ALLOWLIST="$H3_ARTIFACT_PREFIX/fc2.json" \
 H3_ADALN_ONLINE=false SGLANG_H3_NPU_SWIGLU_QUANT=1 \
 bash "$launcher" B0 "$H3_ARTIFACT_PREFIX/fc2-fused"
```

Screen FC1-only and QKV-only with their generated lists and fusion=0, then combine
only winning projections. For online C1, use the explicit Task 02 run_c1_case
wrapper, refreshed Q0 in that lane and named overrides:

```bash
run_c1_case c1-q0 H3_QUANT_CASE=Q0 SGLANG_H3_NPU_SWIGLU_QUANT=0
# Set H3_QUANT_REFERENCE to this exact same-source/checkpoint/placement Q0 map,
# regenerate recipe files above, then pass reference explicitly through wrapper.
run_c1_case c1-fc2-plain H3_QUANT_CASE=Q3 \
 H3_QUANT_REFERENCE="$H3_QUANT_REFERENCE" \
 H3_QUANT_ALLOWLIST="$H3_ARTIFACT_PREFIX/fc2.json" SGLANG_H3_NPU_SWIGLU_QUANT=0
run_c1_case c1-fc2-fused H3_QUANT_CASE=Q3 \
 H3_QUANT_REFERENCE="$H3_QUANT_REFERENCE" \
 H3_QUANT_ALLOWLIST="$H3_ARTIFACT_PREFIX/fc2.json" SGLANG_H3_NPU_SWIGLU_QUANT=1
```

Three-window screening adds SGLANG_H3_WINDOW_COUNT=3 to the otherwise matched
C1 command after standalone acceptance. Q0/Q2/Q3 W1–W4 are admitted; other
quantized window cases remain rejected. Online W8A8 must explicitly protect all
sensitive roots and edge blocks; stale Q0 or partial logical projections fail.
Fusion=1 needs at least one selected FC2; FC1/QKV-only uses fusion=0.

For shapes, use H3_PROFILE=1 H3_QUANT_CASE=Q0 H3_QUANT_CAPTURE=<existing JSON list
of 1–32 selected whole projections>. The list must be a diagnostic subset;
full Q3 lists may exceed this bound. Capture/replay remain diagnostic-only.
`shapes-rank-*.jsonl` reports true local M/N/K, strides, dtypes, packed video/audio
rows, request/step and pre-TP-reduce location for every captured forward. The
bounded replay .safetensors file still saves the first sampled tensors per step;
it does not imply every window or full M was replayed. Match shape receipts and
ordered profiler windows; profile actual two/three-window shapes separately.

Require all-rank actual precision/scale/weight format and protected-layer maps,
`H3 W8A8 producer ... dispatches=...` for selected FC2s, and profiler evidence of
`npu_dequant_swiglu_quant` followed by quantized GEMM without another activation
quant at FC2. Zero counts mean no fused producer dispatch. Counts establish
queued dispatch, not completed kernel correctness. Verify FC2 output remains
BF16 and TP reduction ordering/ownership matches control. Diagnostics must break
out activation quant, layout copies, FC1/FC2 GEMMs, SwiGLU, output all-reduce and
combined producer-to-consumer cost. Event-only matmul timing is insufficient.

Before promotion, compare plain/fused INT8 against BF16 at actual captured shapes
(including zero and large BF16 inputs); inspect dequant scale convention and
rounding, pre-codec RGB/PCM, multi-prompt motion/speech/AV sync, E2E and peak HBM.
All transfers, interpolation if ever added, encoding and mux belong in E2E.
No source-based speedup or bit-exact assertion. Retain C1/plain INT8 fallback.


## Task 04 — independent ready-model candidate

Use PHASE7_READY_MODELS.md for the exact prepared VDN launch/request and upstream
alternatives. VDN uses a separate trained model and process, 8 devices / TP2 /
SP4 / Ring1, unquantized components, eight native steps with shifts 12/3 and
24-FPS AV. Do not pass FlashGen manifests, LightVAE12, C1 padding/window/fusion/
online-AdaLN controls, INT8/MXFP or Cache-DiT. Six host dispatch/admission checks
passed; no NPU execution or quality acceptance. Screen only after current C1
controls; fail on missing installed operators or hybrid dispatch. Existing
Cholesky/triangular-solve NPU support is a concrete outstanding probe. Sixteen
VDN devices are not admitted via C1's Laser padding. Native 12 FPS stays blocked.
