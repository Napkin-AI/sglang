# Phase 7.1 — final device handoff

Prepared only. Device correctness, quality, memory fit, stall elimination and
speedup are NOT accepted. No device/benchmark, model download, installation,
server modification or overnight queue was executed by this coding session.

Research branch: `feat/minimax-h3-phase7-final-fixes` in OrangeRedeng/sglang.
Frozen Phase 7 control: `1900c266e1cc44318d7548498ef9413f9d339d6d`.
Phase 7.1 runtime optimizations through `8f63b4131e`; the final commit also fixes
the VDN recipe and extends the manifest. The full final SHA is in
`PHASE71_DELIVERY.json` beside the checkout and the delivered copy of this handoff.
Use the full final SHA in the delivery receipt, not a moving branch name.
Clean Phase 6 reference: `04e3fbec96f51a838f150e02e938ed2000635580`.
Keep separate checkouts. The original Phase 6/historical refs are unchanged.

All FlashGen cases use the same verified offline-merged FlashGen4 manifest and
receipt, pinned 12-layer LightVAE, rungs 1000/700/400/150 and shifts 12/3. No
runtime LoRA. Request 15 seconds, canonical prompt below, seed 1101; require
1344x768, 362 delivered frames at 24 FPS, complete synchronized audio. Windowed
and INT8 cases remain numerical/quality-pending even with quality="exact".
Native 12 FPS is NOT implemented; omit it from the queue.

## Phase 7.1 changes and admission

- Three-window workspace fusion copies three exclusive regions and writes two
  disjoint FP32 lerp seams directly into final request-owned video/audio buffers.
  No full merged FP32 intermediate. Requires the existing workspace=1 admission:
  eager global-local T2VA, three valid windows, fixed/shifted disjoint seams,
  matching shapes/dtypes and one consumer stream. Workspace=0 retains the nested
  reference. Two-window fusion, absolute positions and audio channel order remain.
- Audio index rows become contiguous once per window plan; later flattening is
  a view. No new cache lifetime, stream, synchronization or scheduler change.
- LightVAE/native ViT NPU rotary tables retain existing trigonometry and cache
  the existing consumer cast for FP16/BF16. Actual NPU autocast dtype participates
  in cache identity; module `_apply` still invalidates caches. FP32 embedding,
  output projection and normalization policies remain. Check same-latent parity
  at each admitted dtype, with cache hits and dtype/device transitions.
- Existing NPU RMSNorm/RMSNormNoWeight, SiluAndMul and USPAttention dispatch are
  already used by LightVAE12's retained ViT blocks; no parallel backend added.
  Persistent block linear preparation, positional-grid cache and compact frame
  transfer already exist. Remaining FP32 normalization casts and canonical frame
  copies preserve precision and encoder layout; no speculative removal.
- Dense INT8 producer/FC2 audit found no second activation quantization or
  per-call format conversion in the tuple path. ABI, ND/BF16/shape/K guards,
  pre-launch fallback, selected-op error propagation and per-rank dispatch
  receipts remain. Require installed ABI and actual receipt/trace evidence.
- [Omni #10253](https://github.com/vllm-project/vllm-omni/pull/10253), reviewed at
  `e5d40fa09b0fd8e289821cd66fcd04d9411397aa`, uses compatible BigVGAN-style
  FP32 FIR ingredients, but dense channel packing/polyphase FIR and stage
  ConvTranspose rewrites change contraction order, caches and crop/bias handling.
  No small exact-rounding subset was established for this decoder on NPU.
  Deferred within the final correction budget; no audio rewrite imported.

Focused CPU regressions compare direct workspace with the unchanged nested
reference exactly for FP32/BF16, unequal shifted window lengths, both modalities
and three consecutive reuses. Mocked NPU table preparation checks the existing
FP16/BF16 consumer rounding; it does not execute NPU rotary or verify device dtype
transitions. Device correctness and performance still require the matched runs.

## Controls and isolation

Run the final Phase 7.1 HOST launcher for each checkout; H3_CONTAINER_REPO selects
which matching INSIDE launcher/server source executes. This keeps the new host
isolation for clean Phase 6 comparisons without modifying Phase 6 code. Set
H3_SOURCE_SHA to the corresponding full SHA. The inside launcher verifies it;
Phase 7 also rejects tracked changes, untracked files and artifacts inside source.
Manually verify the same clean-source/artifact conditions for frozen Phase 6.

First compare frozen Phase 7 with final Phase 7.1: native against native and C1
against C1, then the identical three-shifted overlap=0.05 configuration on both.
Keep container, checkpoint/LightVAE hashes, topology, prompt/seed, schedule,
precision, encoder/quality settings and warm-up count identical. Set source SHA
to each exact clean checkout; leave all other controls matched. Record complete
client E2E median/mean/max/n, stage times and all slow successes; profile separately.
Compare RGB/PCM from the same saved latents and review seams/AV on multiple prompts
and seeds. New workspace source equivalence is host evidence only. NPU parity,
peak memory, late-step timing and speedup remain unmeasured. Historical Phase 6
controls remain available below, and must not be mixed with this matched pair.

The host wrapper clears inherited container H3_, SGLANG_H3_, SGLANG_CACHE_DIT_
and SGLANG_LORA controls, Ulysses pipeline groups and profiler controls. It
restores only explicitly forwarded values as literal env arguments. Direct
--inside invocation bypasses that isolation and needs a clean caller environment.
No running server or queue script is changed. Remote server ledgers/traces were
unavailable locally; do not assume their historical env fixes match this launcher.

Set the existing container/checkpoint/artifact paths first. H3_ARTIFACT_PREFIX is
an absolute writable path outside both checkouts in the execution container.
Keep a complete visible-device list and verify physical-card/visible-device mapping.
Record installed CANN, TorchNPU, MindIE-SD, sgl-kernel-npu and attention versions.
The following functions discard host experiment state per case too:

```bash
launcher="${PHASE7_REPO:?Final Phase 7 host checkout}/test/manual/minimax_h3_realtime/research/run_a3_windowing.sh"
export H3_NUM_GPUS=16 H3_SP_SIZE=8 H3_RING_SIZE=1 H3_LASER16=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
run_phase7_control() (
    local lane=$1 name=$2
    shift 2
    local prefix=${H3_ARTIFACT_PREFIX:?} key
    local -a context=() controls=()
    for key in H3_CONTAINER H3_CONTAINER_REPO H3_CHECKPOINT_MANIFEST H3_CHECKPOINT_RECEIPT \
        H3_SOURCE_SHA H3_NUM_GPUS H3_SP_SIZE H3_RING_SIZE H3_LASER16 \
        H3_PORT H3_MASTER_PORT H3_STARTUP_TIMEOUT H3_REQUEST_TIMEOUT ASCEND_RT_VISIBLE_DEVICES; do
        [[ ! -v "$key" ]] || context+=("$key=${!key}")
    done
    for key in ${!H3_@} ${!SGLANG_H3_@} ${!SGLANG_CACHE_DIT_@} ${!SGLANG_LORA@}; do unset "$key"; done
    unset SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS SGLANG_DIFFUSION_SYNC_STAGE_PROFILING
    unset SGLANG_DIFFUSION_TORCH_PROFILER_DIR SGLANG_PROFILE_RECORD_SHAPES
    controls=(H3_QUALITY=lossless H3_PROFILE=0 H3_REPEATS=3 H3_SEED=1101
        'H3_PROMPT=A curious raccoon explores a quiet forest in one continuous shot.'
        SGLANG_H3_NPU_ADALN_MEMO=0 SGLANG_H3_WINDOW_COUNT=2 SGLANG_H3_WINDOW_OVERLAP=0.08
        SGLANG_H3_NPU_SWIGLU_QUANT=0 SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK=1)
    local case_id=B0
    if [[ "$lane" == c1 ]]; then
        case_id=W2
        controls+=(H3_ADALN_ONLINE=true H3_WINDOW_POLICY=LLLL H3_SEAM_POLICY=shifted
            SGLANG_H3_WINDOW_WORKSPACE=1 SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2
            SGLANG_H3_NPU_FRAME_TRANSFER=1 SGLANG_H3_LASER_DIRECT_POSTPROCESS=1
            SGLANG_H3_NPU_FUSED_MODULATION=1)
    elif [[ "$lane" == native ]]; then
        controls+=(H3_ADALN_ONLINE=false SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=0)
    else
        echo 'Expected native or c1 control' >&2; exit 2
    fi
    env "${context[@]}" "${controls[@]}" "$@" bash "$launcher" "$case_id" "$prefix/$name"
)
run_native_case() { run_phase7_control native "$@"; }
run_c1_case() { run_phase7_control c1 "$@"; }

# First set H3_CONTAINER_REPO and H3_SOURCE_SHA to the clean Phase 6 checkout/SHA.
run_native_case phase6-native
run_c1_case phase6-c1
# Then set BOTH to the clean final Phase 7 checkout and delivered full SHA.
run_native_case phase7-native
run_c1_case phase7-c1
```

Each command creates a new timestamped artifact directory and one server, excludes
its initial warmup and retains every slow success. Do not run them concurrently
on shared devices. Native is 4 scheduler updates/4 logical DiT calls; C1 is 4/8.
No tile override, INT8, Cache-DiT, MXFP or sparse controls in either C1 reference.
The historical Phase 6 final candidate command included a rectangular tile;
that is NOT the reported clean C1. Use the explicit control above.

## Gated proposed queue

PHASE7_CASES.json carries case definitions, expected counts and queue gates.
The device agent may create a detached deterministic queue/ledger only after
separate execution authorization. Capture an immutable copy of its scripts and
manifest outside source, persistent IDs, timeouts, cleanup, health and failure
status, and resume only complete validated receipts. Never overwrite a running
queue. Stop optional screens when quality/E2E gates fail; preserve working C1.

1. Refresh matched Phase 6/7 native and C1. Check repaired FP32 VAE boundaries
   on identical video/audio latents before codec; compare RGB bytes/order/count
   and PCM. The restored FP32 boundaries may change NPU RGB; record differences
   and evaluate the intended FP32 reference and quality, without a bit-exact claim.
   No same-latent replay tool was added here: provision existing verified
   capture/replay assets first, otherwise report this gate blocked.
2. Replay native and C1 on Phase 7 with
   `SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK=0` passed as a case override.
   These validation runs are marked diagnostic and excluded from timing. The
   historical launcher timing default remains disabled checks (=1), now recorded
   in comparison.json. Stage validators check NaNs, not every Inf: require separate
   isfinite checks on captured pre-codec RGB/PCM/latents/scales. Then profile
   separate normal/slow C1 requests, prioritizing late steps 3–4 and all
   ranks. Existing step memory snapshots and per-window prepare/DiT/fusion ranges
   remain available. H3_PROFILE=1 requests and other diagnostics never enter
   latency aggregates. Five historical clean samples do not prove a stall fix.
3. True encoder failure and cancellation followed by successful requests on the
   SAME server; then 10 sequential warmed C1 requests when feasible. For a
   timing-only stability case use `run_c1_case stability H3_REPEATS=10`.
4. One-at-a-time C1 flag removals: workspace=0, Ulysses groups=0, direct Laser=0,
   fused modulation=0. Do not infer isolated wins from cumulative older samples.

```bash
run_c1_case no-workspace SGLANG_H3_WINDOW_WORKSPACE=0
run_c1_case no-pipeline SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=0
run_c1_case no-direct-laser SGLANG_H3_LASER_DIRECT_POSTPROCESS=0
run_c1_case no-fused-modulation SGLANG_H3_NPU_FUSED_MODULATION=0
run_native_case native-validation SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK=0
run_c1_case c1-validation SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK=0
run_c1_case c1-profile H3_PROFILE=1 H3_REPEATS=1
```
5. Temporal screens, only after control acceptance:

```bash
run_c1_case overlap05 SGLANG_H3_WINDOW_OVERLAP=0.05
run_c1_case three-fixed SGLANG_H3_WINDOW_COUNT=3 H3_SEAM_POLICY=fixed
run_c1_case three-shifted SGLANG_H3_WINDOW_COUNT=3
run_c1_case three-shifted-overlap05 SGLANG_H3_WINDOW_COUNT=3 \
 H3_SEAM_POLICY=shifted SGLANG_H3_WINDOW_OVERLAP=0.05
run_c1_case three-glll SGLANG_H3_WINDOW_COUNT=3 H3_WINDOW_POLICY=GLLL
```

Two windows interpret overlap as a fraction of full latent T; three use nominal
T/3 window length. Canonical T=107: 8%/5% gives 9/5 shared latents for two windows,
3/2 per seam for three. Actual rounded video/audio ranges are authoritative.
Three-window fixed/shifted only; no adaptive/context/cosine, empty regions or
triple overlap. LLLL is 4/12 calls, GLLL 4/10. Original two-window arithmetic is
retained. Require motion/speech/camera/fine-detail seam and AV review.

6. Selective INT8: diagnostic shapes first, standalone native Q0/Q3 before C1
   or three-window combinations. Use fresh SAME-SHA/checkpoint/placement Q0 maps
   and protect refiner/final/condition/AdaLN/edge blocks on every rank. The Q3
   generator below emits fc1, fc2, FFN and QKV lists without global-shape guesses.
   Run this tool where the reference-map/artifact paths are mounted:

```bash
python3 - "${H3_QUANT_REFERENCE:?Exact fresh precision-rank-0.json}" "${H3_ARTIFACT_PREFIX:?}" <<'PYQ3'
import json, os, subprocess, sys
from pathlib import Path
reference = json.loads(Path(sys.argv[1]).read_text())
source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
root = Path(sys.argv[2]); root.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, H3_QUANT_REFERENCE=sys.argv[1]); env.pop('H3_QUANT_ALLOWLIST', None)
for name, projections in [('fc1', ['mlp.fc1']), ('fc2', ['mlp.fc2']),
                          ('ffn', ['mlp.fc1', 'mlp.fc2']), ('qkv', ['attn.qkv_proj'])]:
    subprocess.run([sys.executable, 'test/manual/minimax_h3_realtime/research/quantization_cases.py',
        'Q3', reference['checkpoint_manifest_sha256'], reference['placement'], source,
        str(root / (name + '.json')), '--allowlist-only', '--projections', *projections],
        env=env, check=True, stdout=subprocess.DEVNULL)
PYQ3
# Generate Q0 per lane first; set reference and regenerate the lists afterwards.
run_native_case native-q0 H3_QUANT_CASE=Q0
run_native_case native-fc2 H3_QUANT_CASE=Q3 H3_QUANT_REFERENCE="$H3_QUANT_REFERENCE" \
 H3_QUANT_ALLOWLIST="$H3_ARTIFACT_PREFIX/fc2.json"
run_native_case native-fc2-fused H3_QUANT_CASE=Q3 H3_QUANT_REFERENCE="$H3_QUANT_REFERENCE" \
 H3_QUANT_ALLOWLIST="$H3_ARTIFACT_PREFIX/fc2.json" SGLANG_H3_NPU_SWIGLU_QUANT=1
# Repeat fresh Q0/list generation in C1 before compatible online/window trials.
run_c1_case c1-q0 H3_QUANT_CASE=Q0
run_c1_case c1-fc2 H3_QUANT_CASE=Q3 H3_QUANT_REFERENCE="$H3_QUANT_REFERENCE" \
 H3_QUANT_ALLOWLIST="$H3_ARTIFACT_PREFIX/fc2.json"
```

FC1-only/QKV-only uses fusion=0. Screen combined projections only after standalone
quality/E2E acceptance. No LightVAE INT8 was added. Dense attention stays BF16.
The fused producer uses dense npu_dequant_swiglu_quant, standard left activation,
BF16 contiguous ND input and FP32 per-token dequant scales. Runtime schema/default,
shape/K/dtype/format admission precedes dispatch; ineligible paths stay plain.
Selected operator errors propagate. Tuple GEMM output is BF16, with existing FC2
TP reduction. Primary npu_swiglu_quant's width cap excludes canonical TP2.

After standalone window AND INT8 acceptance, retain the accepted window controls,
capture a fresh windowed Q0 map at the final SHA/checkpoint/placement, and generate
its own Q3 FC2 allowlist. For the explicit shifted three-window 0.05 candidate:

```bash
run_c1_case three05-q0 SGLANG_H3_WINDOW_COUNT=3 H3_SEAM_POLICY=shifted \
 SGLANG_H3_WINDOW_OVERLAP=0.05 H3_QUANT_CASE=Q0
# Generate fc2.json from this run's precision-rank-0.json using the recipe above.
run_c1_case three05-fc2 SGLANG_H3_WINDOW_COUNT=3 H3_SEAM_POLICY=shifted \
 SGLANG_H3_WINDOW_OVERLAP=0.05 H3_QUANT_CASE=Q3 \
 H3_QUANT_REFERENCE="$H3_QUANT_REFERENCE" H3_QUANT_ALLOWLIST="$H3_ARTIFACT_PREFIX/fc2.json"
# Only after plain Q3 passes, repeat with SGLANG_H3_NPU_SWIGLU_QUANT=1.
```

Combined acceptance is separate: compare against its matching windowed Q0,
review AV/seams and complete E2E again. Do not reuse a native/two-window Q0 map.

Check installed TorchNPU/CANN schemas against pinned source evidence in
PHASE7_CODE_STATE.md; torch_npu was absent locally. Require actual per-rank
`H3 W8A8 producer ... dispatches` plus kernel traces, not flag-only receipts.
Profiled Q0 H3_QUANT_CAPTURE accepts 1–32 whole projections. shapes-rank-*.jsonl
records true local M/N/K/strides/dtypes for each forward; replay stores bounded
first sampled rows per step, not full M or every window. Separate quant/layout/
SwiGLU/GEMM/TP reduce and combined costs; compare zeros/large BF16 inputs and
same-shape plain/fused numerics. Diagnostic traces never count as timing samples.

7. Independent VDN screen only if existing materialized weights/overlay and
   installed ABI checks pass. See PHASE7_READY_MODELS.md for the exact source,
   model/adapter licenses, native eight-step schedule and request. Eight visible
   devices, TP2/SP4/Ring1, unquantized model, no C1 combination. Actual hybrid
   FIA AND trained linear branch required; Cholesky/triangular solve, HCCL, HBM
   and quality are still open. Sixteen-device C1 padding is not supported. pi-H3,
   TAEH3 and FastH3 remain independent upstream recipes; LiveVAE is unreleased.
8. Promote only a configuration with matched complete E2E and human quality.
   One warm screen, three promising repeats, five final warmed repeats; report
   median/mean/max/n, retain slow successes and full outputs. Preserve sequential
   stability and multi-prompt/seed AV review. Optional best eight-device C1 scaling
   must explicitly change all topology/device fields. No exhaustive sweep.

## Failure/cancellation evidence

Use a dedicated diagnostic server started with H3_SERVE_ONLY=1 and the same C1
controls; retain it through failure and recovery. Exclude these runs from timing.
Source route: DELETE /v1/videos/{id}. Submit with raw POST /v1/videos, retain the
ID and raw job responses. Confirm it has not completed and observe the targeted
VAE/encoding phase before deleting. Retry HTTP 503 with the SAME ID after the
returned Retry-After interval. A "deleted" response proves control publication,
not worker termination: require all-rank cancellation/cleanup receipts, no partial
MP4, then a complete request on the same server. A missed cancellation window
must be recorded, not promoted. Client.generate's error cleanup attempts DELETE
but suppresses delivery errors, so TimeoutError alone is insufficient evidence.

For an encoder failure, a device agent can place a disposable ffmpeg wrapper in
an external directory, prepend it to the diagnostic server's PATH and preserve
an absolute real-ffmpeg path. The wrapper must fail exactly one libx264 pipe
encode after a marker is armed, then forward all subsequent invocations. Keep
the wrapper/marker in the same container namespace as the server. Example body:

```python
import os, sys
from pathlib import Path
marker = Path(os.environ['PHASE7_FAIL_ENCODER_ONCE'])
if 'libx264' in sys.argv and 'pipe:0' in sys.argv:
    try:
        marker.unlink()
    except FileNotFoundError:
        pass
    else:
        sys.stderr.write('phase7 injected encoder failure\n')
        raise SystemExit(73)
os.execv(os.environ['PHASE7_REAL_FFMPEG'], [os.environ['PHASE7_REAL_FFMPEG'], *sys.argv[1:]])
```

Warm normally, arm the marker, submit one target request. Require a failed job,
encoder error shared to all ranks after decode collectives, bounded queue/event
cleanup and partial-file removal. Record the raw failed response before client
cleanup deletes it. With marker consumed, complete another request on the same
server. Also probe malformed owner-audio postprocessing; host regression covers
ordering only. No injected failure or true cancellation has been device-validated.

## Required acceptance receipt

For every case: exact clean inside-container SHA, manifest/model/overlay hashes,
full device IDs/topology, actual backend/operator/precision and protected-layer
maps, raw E2E samples and full AV, per-rank updates/logical calls, peak allocated/
reserved/free HBM, memory/layout/dispatch receipts and stage/step traces where
requested. Component times may overlap; complete client E2E is primary. Keep
profiled/diagnostic/failed samples out of latency aggregates and retain failures
in the ledger. No new latency/quality/graph/HCCL claim follows from this freeze.
