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

Task 02 follows Task 01; Task 03 is recorded below and Task 04 is recorded below. Protected correction and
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

Tasks 03/04 were not started in the Task 01/02 delivery; Task 03 is recorded below. No optional Eagle, FIR,
FIA, allocator, decoder replacement or interpolation-model port was attempted.
Task 01/02 publication was initially blocked by sandbox DNS and automatic approval
review. The user subsequently explicitly approved OrangeRedeng/sglang and this
branch; remote HEAD was verified at `8b0dda650697d704d04744a56c0f6bf191db043d`.
Task 03 publication is recorded in the final delivery receipt, after remote verification.

## Task 03 — selective W8A8 and dense producer

Implementation: `42cdc9a61b`; correction `3ecadfbb20` rejects runtime schemas
with required omitted arguments (focused schema regression passed). Numerical experiments,
DEVICE_VALIDATION_PENDING. Task 04 is recorded below.

- Q3 CLI `--projections mlp.fc1|mlp.fc2|attn.qkv_proj|attn.out_proj` plus
  `--allowlist-only` generates deterministic whole middle-block allowlists from
  the matching Q0 inventory. Reuses source/checkpoint/placement and complete-stack
  checks; protected roots and outer 10% of blocks remain floating.
- Online AdaLN + W8A8 now requires the actual online W8A8 config, native source
  files, explicit floating `token_refiner`, `final_layer`, `condition_proj`,
  `adaln_proj`, floating edge blocks and nonempty middle selection. It uses the
  exact config selector used to instantiate resident linears. AdaLN modules
  remain omitted and are rebuilt from native floating checkpoint weights.
  Quantized/unsupported sidecars, missing source and unsafe selection still fail.
  Existing floating/online FP8 admissions remain intact.
- Launcher admits Q0/Q2/Q3 with W1–W4, and online Q0/Q2/Q3. Existing dense/eager,
  schedule, checkpoint, sparse/cache/conditioning guards remain. All ranks still
  validate actual loaded precision against the requested selection. This enables
  source-compatible two/three-window + online cases; device acceptance is pending.
- `SGLANG_H3_NPU_SWIGLU_QUANT=1` is a new opt-in numerical lane, default zero.
  Only an actually quantized main-block FC2 uses dense `npu_dequant_swiglu_quant`:
  BF16 contiguous ND 2D input, local K match/alignment, row-parallel input, no bias,
  eager inference, installed schema matching checked keywords/defaults/returns.
  Standard left activation consumes H3's [gate, up]. Missing/ineligible ABI or
  shape falls back BEFORE launch. Operator errors or invalid result layout raise.
- Diffusion tuple consumer accepts only 2D INT8 plus FP32 per-token scales with
  BF16 layer output. Delegates to existing SRT dynamic-INT8 tuple GEMM, avoiding
  a second activation quantization. Original tensor FP16/BF16 path and FC2 TP
  reduction stay intact; SRT static INT8 and other consumers are unchanged.
- Per-rank per-request producer dispatch counts distinguish requested flag from
  actual use, including zero eligible calls. They are dispatch receipts, not
  device correctness/performance proof. Q0 diagnostic capture now appends true
  local M/N/K, strides/dtypes and pre-TP-reduce shape for EVERY captured forward,
  including later windows at the same step. Replay retains only bounded first
  sampled tensors per rank/step; sampled row counts are not true GEMM M.

### ABI evidence requested by user

Ascend/PyTorch .gitmodules names `https://gitcode.com/ascend/op-plugin.git`;
its inspected submodule revision is `5760de6f7c5b25a5cdafccce3fbab66cdc116afa`.
GitCode access timed out; official Ascend GitHub mirror supplied pinned sources:

- [SwiGLU quant wrapper](https://github.com/Ascend/op-plugin/blob/5760de6f7c5b25a5cdafccce3fbab66cdc116afa/op_plugin/ops/opapi/SwigluquantKernelNpuOpApi.cpp):
  input last dimension <=8192. H3 default FFN 14336 / TP2 gives gate+up width
  14336, so this primary candidate is ineligible for canonical C1. No column
  splitting was invented: independently quantizing chunks would change scales.
- [Dense dequant/SwiGLU wrapper](https://github.com/Ascend/op-plugin/blob/5760de6f7c5b25a5cdafccce3fbab66cdc116afa/op_plugin/ops/opapi/DequantSwigluQuantOpApi.cpp),
  [API](https://github.com/Ascend/op-plugin/blob/5760de6f7c5b25a5cdafccce3fbab66cdc116afa/docs/zh/custom_APIs/torch_npu/torch_npu-npu_dequant_swiglu_quant.md),
  [golden tests](https://github.com/Ascend/op-plugin/blob/5760de6f7c5b25a5cdafccce3fbab66cdc116afa/test/test_custom_ops/test_npu_dequant_swiglu_quant.py):
  BF16, no dequant/smooth/group tensors, INT8 rows and FP32 amax/127 scales.
  Source ABI verification is distinct from the server's installed TorchNPU/CANN
  and A3 numerical/runtime validation. `torch_npu` is not installed locally.

Live upstream searches included open/draft SGLang W8A8, Omni H3 INT8,
vllm-ascend SwiGLU and MindIE-SD quantization. SGLang #44738 already underlies
this runtime's online adapter; inspected Omni #9413 requires VAE-specific
loading/adapters. Optional LightVAE quantization is deferred to avoid changing
FP32 islands and decoder ownership without a narrow accepted adapter. No RMSNorm
quant fusion was used before AdaLN modulation. No attention quantization, MXFP,
sparse kernel, new kernel project, installation or model download.

Validation: 19 focused host regressions passed; ten extracted shell admission
cases passed. Scoped Ruff lint/format, AST, four launcher Python heredocs,
`bash -n`, Git whitespace checks passed. The initial AdaLN test file pulled a
socket-based distributed fixture forbidden by the sandbox; pure tests were
isolated into `test_minimax_h3_w8a8.py` and completed without that fixture.
No hardware benchmark, target execution or overnight run. All INT8/fusion
quality, complete E2E, scale/kernel ABI, HCCL and memory acceptance remain open.

## Task 04 — independent VDN-H3 lane

Implementation `2a68547724`: three adapted runtime paths from open SGLang
#45181 head `3c158dc8703202ba46e756a917ae2ff50c350a8b`, plus BF16-only NPU
admission and a pre-collective head-divisibility guard. No whole-branch import.
Existing CUDA/A5 paths and C1 defaults retained. No new kernels/dependencies.
See PHASE7_READY_MODELS.md for the five-candidate readiness matrix, exact
pi-H3/VDN/TAEH3/FastH3 revisions, lineage, licenses and independent recipes.

Initial VDN screen is 8 visible devices, TP2/SP4/Ring1, eight native updates,
shifts 12/3, unquantized trained VDN model/overlay and original AV output.
C1 TP2/SP8 padded heads are not compatible with VDN; no padding was added.
NPU Cholesky/triangular solve, FIA, HCCL, HBM and quality are still unvalidated.
pi-H3's DWD is CUDA-only upstream; LiveVAE code/weights are not yet released;
TAEH3 dependency/weights and alternate NPU decoder ABI were not established.
Only VDN was implemented. Optional high-quality/cache work was skipped.

Six focused host dispatch/admission regressions, scoped Ruff lint/format,
AST and whitespace checks passed. These checks do not execute FIA/HCCL or
validate the NPU linear branch. No hardware runs, benchmarks, downloads,
installation, model preparation or overnight launch. Phase 7's four bounded
coding tasks have delivered their supported scope; native 12 FPS remains blocked,
and all device acceptance gates remain open. No further feature expansion.
