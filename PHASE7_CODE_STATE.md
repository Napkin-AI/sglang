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
