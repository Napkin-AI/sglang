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
