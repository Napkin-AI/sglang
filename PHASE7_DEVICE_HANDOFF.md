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
