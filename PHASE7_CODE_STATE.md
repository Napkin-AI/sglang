# Phase 7 code state

Branch: `feat/minimax-h3-phase7-runtime`, based on frozen Phase 6
`04e3fbec96f51a838f150e02e938ed2000635580`. Historical refs unchanged.

## Task 01 — source-proven repairs

- `6af9939ebb`: `vae_vit.py` and `base_module.py` disable autocast using the
  actual tensor device for embedding/output precision islands and rotary math.
  Frozen NPU code left autocast enabled inside supposedly FP32 projections.
  Persistent block linear weights remain at the existing selected dtype;
  `_apply` already invalidates their preparation and rotary caches.
  Default defect fix; NPU output parity/quality must be checked before promotion.
- `5665facf4c`: `stages/decoding.py` defers owner-only audio normalization/trim
  errors until after video collectives, through the existing AV error broadcast.
  No new collective, audio stream, retry or output fallback.
- Regression in existing `test_minimax_h3_vae_fast_path.py`: actual CPU BF16
  autocast with FP32 projection and restoration of outer autocast. One passed;
  this does not establish NPU precision or performance.
- Scoped Ruff lint/format and whitespace checks passed. No device workload,
  benchmark, model download, installation or overnight launch.

## Task 01 audit and limits

C1 already precomputes host steps, device sigma/ratio tensors, AdaLN slots,
request-static refined prompt and per-plan RoPE. Shifted plans have distinct
position/layout caches. Workspace allocation is request-owned, shape/dtype keyed,
and rejects another consumer stream; scheduler consumes predictions on that
same stream before reuse. No new retention or cache purge change was justified.
Existing NPU step memory logs and `h3_window_s{step}_w{index}_{prepare,dit}` /
fusion profiler ranges cover late steps; use profiling separately from latency.

Pinned LightVAE replaces native `MiniMaxH3VideoVAE.decoder` blocks, retaining
ViT3DDecoder, dense attention and original audio. The loader validates checkpoint
architecture and reports actual depth; require the device receipt to confirm 12.
VAE dense FA/SDPA selection, NPU norm/SwiGLU, persistent linear preparation,
bounded uint8 transfer/events, encoder queues and error sharing already exist.
No duplicate FIA/Eagle/audio FIR port was added without a compatible ABI and
critical-path evidence. No owner-only gather, graph replay or sparse work.

Server evidence paths `/home/aibot/h3-phase6-20261129` and Phase 3 traces are
absent locally. Late-step stall cause is unresolved; no stall fix or speedup is
claimed. Encoder/cancellation, HCCL, memory and same-latent RGB/PCM need device
validation. Target installed operator inventory and checkpoint are unavailable.

Live upstream research included open SGLang, vLLM-Omni, vllm-ascend and
Ascend/MindIE-SD PR searches (including drafts). MindIE-SD search returned no
matches; that is a search limit, not proof of absence. SGLang #52547 gate fix
was inspected and is already represented by frozen NPU gate registration.
Omni #10262/#10297 remain optional ABI-dependent work; no imported code.

Task 02 follows Task 01; Tasks 03/04 have not started. Protected correction and
handoff scope is retained; optional ports are deferred.

## Task 02 — implemented windows, blocked native 12 FPS

`56157d60a9`: `windowing.py`, `stages/denoising.py`, research launcher and existing
`test_minimax_h3_denoise_loop.py`. New opt-in `SGLANG_H3_WINDOW_COUNT=3`:

- Only deterministic dense eager T2VA, global-local mode, fixed/shifted seams.
  Existing schedule, conditioning and precision admissions still apply.
- Two windows retain their original full-latent-time overlap and blend path.
  Three use `round(F/3 * overlap)` shared latent frames (minimum one) per seam.
  Centered boundaries shift together deterministically; endpoints remain fixed.
  No holes, triple overlaps, empty video/audio exclusive regions or nominal-FPS
  audio splitting. Audio boundaries use actual absolute packed timestamps.
- Pairwise normalized lerps join disjoint seams. Request-owned optional workspace
  supports three windows, retaining the existing one-stream lifetime check.
  Separate branch/layout/RoPE preparation for each window and shifted plan.
- Geometry receipts include all plans/ranges and overlap units; profiling adds
  per-seam disagreement, actual overlap counts, packed rows and absolute positions.
  Launcher forwards count, records count/overlap units and expects 12/10 logical
  calls for LLLL/GLLL (four updates). Existing all-rank observed counters remain
  the authority. Two-window 5% needs no new implementation: explicit overlap flag.
- 19 focused host cases passed (two/three windows, workspace on/off, 4/8 scheduler
  steps, absolute positions, geometry/admission); six independent weighted blend
  cases passed (107-frame latent geometry, 603 audio times, +/-5 shifted seams,
  channel order and four consecutive workspace uses). No device execution.
- Protected correction review added `842c8611c7`, one host regression proving
  owner audio postprocess failure reaches shared error handling after video.
  One passed. Together with the precision regression: 27 selected cases passed.

Native 12 FPS remains BLOCKED, with no runtime flag or readiness claim. Historical
P07 only audited the same 24-FPS coupled geometry. Rechecked pinned musubi source
at `073bb0e01953742feb218db3173acc58e22afe02`:
[packing.py](https://github.com/kohya-ss/musubi-tuner/blob/073bb0e01953742feb218db3173acc58e22afe02/src/musubi_tuner/minimax_h3/packing.py)
keys temporal stretch/audio geometry into layout;
[model.py](https://github.com/kohya-ss/musubi-tuner/blob/073bb0e01953742feb218db3173acc58e22afe02/src/musubi_tuner/minimax_h3/model.py)
uses separate native-position leading temporal bands. This is a different sampler,
not FlashGen4 acceptance. Gitea docs were readable; source navigation failed, so
the identical pinned GitHub mirror supplied the inspected implementation.

Our request resolver derives video/audio together at 24 FPS; packed time spans
encode the 1/4/4/4/4 VAE pattern. Correct 12 FPS needs independently preserved
audio, band-aware temporal RoPE/cache identity and exact timestamp resampling.
Existing RIFE is platform-selected, not CUDA-only, but no local approved weights
or A3 grid_sample/model ABI was established. It returns `2*(N-1)+1` frames,
materializes source frames, and generic output multiplies FPS; it does not meet
362-frame/24-FPS delivery automatically. No download or unvalidated silent
frame-count/FPS substitution was added. Optional 12-FPS architecture work stopped
at this compatibility gate to protect the correction/handoff reserve.

Tasks 03/04 are not started in this Task 01/02 delivery. No optional Eagle, FIR,
FIA, allocator, decoder replacement or interpolation-model port was attempted.
Publication is pending: network sandbox DNS failed; automatic approval review
rejected escalation twice, requiring explicit authorization for this GitHub
destination despite the supplied master source contract. Local commits and
patches are the delivery until a push and remote-head readback succeed.
