# Phase 6 — frozen device handoff

Final branch: `feat/minimax-h3-final-integration` in `OrangeRedeng/sglang`.
Full implementation SHA: `5f484391f20cc47061f3a4766c847a8bda166691`.
Freeze revision: the commit containing this document; resolve with `git rev-parse HEAD`. Subsequent freeze changes are documentation only. The workspace copy at `/home/orangeredeng/code/H3_Ascend_Phase6/FINAL_DEVICE_HANDOFF.md` records the full remote-verified freeze SHA.

No merge into main, P10 or historical P/R branches. No hardware allocation or campaign has started. No CPU/NPU tests, benchmarks, profiling or downloads ran in this coding phase. Final static review passed AST/Ruff checks for all 27 changed Python files, all three launcher Python blocks, Bash syntax and Git whitespace checks. Device correctness, quality, memory fit and acceleration remain unaccepted.

## Source and checkpoint setup

Use a clean checkout of the final branch, with the same revision mounted inside the serving container. Local implementation worktree: `/home/orangeredeng/code/H3_Ascend_Phase6/sglang-h3-final`. Record the full checkout SHA before generating fresh checkpoint/precision receipts. Historical Phase 3/5/5.1 server patches were not recovered; do not infer source equivalence from the old ledger.

Require a self-contained, receipt-verified offline-merged FlashGen4 checkpoint and its pinned LightVAE file. The existing manifest family is `flashgen4`, with four rungs `1000,700,400,150` and video/audio shifts `12/3`. No runtime LoRA. Here “native control” means the global denoise path on this same checkpoint, not the separate Native50 model lane.

Primary allocation: 16 visible A3 devices, reported 64 GB/device. Confirm actual card/die mapping and installed CANN/torch_npu/MindIE-SD/attentions versions; the reported stack is not an ABI acceptance result. Secondary allocation: eight visible A3 devices. Do not assume physical cards equal visible devices.

Prepared commands for the separate device agent, **not executed**:

```bash
cd "${PHASE6_REPO:?Set the clean final checkout path}"
export H3_CONTAINER="${H3_CONTAINER:-sglang-a3-diffusion}"
export H3_CONTAINER_REPO="${H3_CONTAINER_REPO:?Set the checkout path inside the container}"
export H3_CHECKPOINT_MANIFEST="${H3_CHECKPOINT_MANIFEST:?Set the existing verified FlashGen4 manifest}"
export H3_CHECKPOINT_RECEIPT="${H3_CHECKPOINT_RECEIPT:?Set its matching verification receipt}"
export H3_SOURCE_SHA="$(git rev-parse HEAD)"
git diff --quiet HEAD
export H3_NUM_GPUS=16 H3_SP_SIZE=8 H3_RING_SIZE=1 H3_LASER16=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export H3_QUALITY=exact H3_PROFILE=0 H3_REPEATS=3
export SGLANG_H3_NPU_ADALN_MEMO=0 SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=0
unset H3_ADALN_ONLINE H3_QUANT_CASE H3_QUANT_REFERENCE H3_QUANT_CAPTURE H3_QUANT_REPLAY
unset H3_WINDOW_POLICY H3_SEAM_POLICY H3_FFN_ACTIVE_FRACTION H3_ATTENTION_BACKEND H3_ATTENTION_CONFIG
unset SGLANG_H3_WINDOW_WORKSPACE SGLANG_H3_VAE_TILE_SHAPE SGLANG_H3_NPU_FRAME_TRANSFER
unset SGLANG_H3_LASER_DIRECT_POSTPROCESS SGLANG_H3_NPU_FUSED_MODULATION
unset SGLANG_DIFFUSION_SYNC_STAGE_PROFILING SGLANG_H3_ATTN_DISPATCH_LOG SGLANG_H3_ADALN_MEMO_STATS SGLANG_H3_SELECTIVE_FFN_LOG
launcher=test/manual/minimax_h3_realtime/research/run_a3_windowing.sh
out="${H3_ARTIFACT_PREFIX:?Set an absolute writable artifact prefix inside the container, outside the checkout}"

# Priorities 1–3: native control, online AdaLN, then approximate window lanes.
bash "$launcher" B0 "$out/native"
H3_ADALN_ONLINE=true bash "$launcher" B0 "$out/online"
H3_ADALN_ONLINE=true H3_WINDOW_POLICY=GLLL H3_SEAM_POLICY=shifted bash "$launcher" W2 "$out/glll"
H3_ADALN_ONLINE=true H3_WINDOW_POLICY=LLLL H3_SEAM_POLICY=shifted bash "$launcher" W2 "$out/llll"

# Priority 4: currently compatible W8A8 lane, without online/windowing.
H3_ADALN_ONLINE=false H3_QUANT_CASE=Q0 bash "$launcher" B0 "$out/q0"
# Set this to precision-rank-0.json in the exact timestamped Q0 directory printed above.
export H3_QUANT_REFERENCE="${H3_QUANT_REFERENCE:?Set the same-SHA/checkpoint/placement Q0 map}"
H3_ADALN_ONLINE=false H3_QUANT_CASE=Q2 bash "$launcher" B0 "$out/q2"

# Priority 5: matched lossless VAE control, one rectangular candidate, compact output.
H3_ADALN_ONLINE=true H3_QUALITY=lossless SGLANG_H3_VAE_TILE_SHAPE=256x256 bash "$launcher" B0 "$out/tile-control"
export SGLANG_H3_VAE_TILE_MIN_FREE_BYTES="${SGLANG_H3_VAE_TILE_MIN_FREE_BYTES:?Set an admitted decode-memory budget}"
H3_ADALN_ONLINE=true H3_QUALITY=lossless SGLANG_H3_VAE_TILE_SHAPE=256x320 bash "$launcher" B0 "$out/tile-rect"
H3_ADALN_ONLINE=true SGLANG_H3_NPU_FRAME_TRANSFER=1 bash "$launcher" B0 "$out/compact"

# Priority 6: exactness candidate and separate numerical fusion lane/control.
H3_ADALN_ONLINE=true SGLANG_H3_LASER_DIRECT_POSTPROCESS=1 bash "$launcher" B0 "$out/laser-direct"
H3_ADALN_ONLINE=true H3_QUALITY=lossless bash "$launcher" B0 "$out/norm-control"
H3_ADALN_ONLINE=true H3_QUALITY=lossless SGLANG_H3_NPU_FUSED_MODULATION=1 bash "$launcher" B0 "$out/norm-fused"

# Priority 7: candidate only, after individual quality/device gates pass. No Q2.
H3_ADALN_ONLINE=true H3_QUALITY=lossless H3_WINDOW_POLICY=LLLL H3_SEAM_POLICY=shifted \
  SGLANG_H3_WINDOW_WORKSPACE=1 SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2 \
  SGLANG_H3_VAE_TILE_SHAPE=256x320 SGLANG_H3_NPU_FRAME_TRANSFER=1 \
  SGLANG_H3_LASER_DIRECT_POSTPROCESS=1 SGLANG_H3_NPU_FUSED_MODULATION=1 \
  bash "$launcher" W2 "$out/integrated-candidate"
```

Keep raw samples, including slow ones. Three repeats are screening, not promotion evidence. Select the best complete configuration only after matched measurement and quality acceptance. For eight-device controls use `H3_NUM_GPUS=8 H3_SP_SIZE=4 H3_RING_SIZE=1 H3_LASER16=0` and eight explicit device IDs.

## Implemented flags and restrictions

- Online AdaLN: `H3_ADALN_ONLINE=true`; native checkpoint projections are omitted from resident model modules and streamed to build exact timestep tables. Memo is disabled in this recipe; sidecars are mutually exclusive.
- Windowing: `H3_WINDOW_POLICY=GLLL|LLLL`, `H3_SEAM_POLICY=shifted`, case W2. Both remain approximate/quality-pending even with `H3_QUALITY=exact`. Optional `SGLANG_H3_WINDOW_WORKSPACE=1` reuses request-owned fusion buffers; not valid for native/single-window cases.
- Q2: middle-block FFN W8A8 with protected AdaLN/condition/refiner/final projections and a matching Q0 map. **Online+Q2 remains rejected by the constructor and launcher. Windowing+Q2 remains rejected by the B0-only launcher guard.** The final focused inspection confirmed protected selection and separate cache producers, but no compatibility change/proof was completed before the explicit freeze instruction. Do not bypass either guard or describe these combinations as implemented.
- Rectangular VAE: `SGLANG_H3_VAE_TILE_SHAPE=256x320|320x320`, lossless quality and a positive admitted free-memory threshold. One decode-group MIN agrees admission; low memory/query failure or exact quality uses reference geometry. This threshold is not an activation-memory estimator or an OOM guarantee. Preserve minimum 64-pixel overlap and stride 16. On this canvas, 320×320 yields only 15 spatial tasks: with 16 decode ranks, the existing small-task path switches to replicated local tiling. Prefer 256×320 for the primary screen; inspect actual ownership, not the requested flag.
- Compact output: `SGLANG_H3_NPU_FRAME_TRANSFER=1`; single saved video, file-path-only delivery, no raw-frame retention/output transforms/Torch compile. Warmup keeps the original path. Existing callbacks feed the encoder using producer events, bounded uint8 queues and pinned D2H staging. All ranks check cancellation after decode; owner encoder errors use the existing AV error broadcast. Verify completion, partial-file removal and subsequent-request cleanup.
- Direct Laser: `SGLANG_H3_LASER_DIRECT_POSTPROCESS=1`; eligible single-prefix layouts, crop-before-cast and existing Laser size/dtype guards. Preserve BF16 scaling, valid K/V slices and zero tails. Exactness candidate, unvalidated.
- Fused residual/norm2: `SGLANG_H3_NPU_FUSED_MODULATION=1` plus lossless quality; explicitly numerical. Exact quality keeps reference arithmetic. Requires the installed dense add/RMSNorm ABI, eager BF16 operands and compatible norm weights; Cache-DiT, selective FFN and prequantized MXFP8 input are unsupported. Linears retain their quantization dispatch. Standalone Q2 plus ports may be screened after their separate controls; online+Q2 remains unavailable.

## Required evidence

`comparison.json` and `samples.jsonl` must identify the final source, clean tracked diff, checkpoint receipt, complete visible-device list, topology and precision/optimization controls. Configuration fields are not execution proof. Require all ranks in `execution_counts.json`: four scheduler updates and 4/7/8 logical DiT evaluations for native/GLLL/LLLL. Also verify actual optimized operator/linear dispatch and protected-layer precision, rather than equating NFE with executed blocks/kernels.

Use identical captured video/audio latents to compare native versus callback normalized frames and pre-codec uint8 bytes, order/count and PCM. No new replay/export tool was integrated: use separate validation assets or recovered frozen P03 tooling. Verify final 1344×768 video, 362 frames, 24 FPS, complete synchronized audio and complete client delivery. Check actual tile shape/count/area/overlap/ownership in `H3 VAE execution`, memory fallback on every rank and the owner's `H3 compact output ... frames=362` receipt. Exercise failure/cancellation followed by another request.

Keep exact-quality/raw-parity candidates separate from windowing, new tile geometry, W8A8 and numerical norm-fusion quality lanes. Geometry/self-attention changes require multi-prompt seam/AV review. VAE stage timing now includes overlapped encoding/flush on the owner; historical VAE/transport timing boundaries are not interchangeable with complete client E2E.

## Priority 8 — FastH3 and other model lanes

FastH3 Dense is **not enabled in the frozen SGLang research launcher**. Existing manifest families are FlashGen4, Turbo8 and Native50; FastH3 needs an independent verified manifest and model-native schedule. Its mixed low-rank/full-rank adapter fusion was not established against a local SGLang converter before freeze. Generic LoRA fusion and Omni `base_schedule` metadata must not be assumed compatible. No model was downloaded or merged.

Known external deployment path: [vLLM-Omni #7149](https://github.com/vllm-project/vllm-omni/pull/7149), inspected head `74726e6bd049233e58693ec6eca0dcdd0406fdfe`. It uses native MiniMax-H3 FL2VA plus `FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA`, `dense-datafree/adapter_model.safetensors`, and `FastH3WeightFusion.validate_fully_applied()`. Its native sigma ladder is `[0.999, 0.749, 0.5, 0.25, 0]`, with model-native modality shifting. The published Diffusers full checkpoint is not its native DLO input; its preparation script symlinks unchanged components, which also conflicts with this launcher's self-contained manifest requirement. Use that pinned upstream preparation/serving recipe as a separate framework lane only after local artifacts and identity are approved. Do not reuse FlashGen manifests/rungs or compare its historical timings as matched SGLang evidence.

Turbo: existing SGLang `turbo8` deployment contract remains available with its verified clean-base/merge lineage and independent eight-step schedule; Turbo four-step was not established. VDN-H3 and FastH3 VSA have no admitted checkpoint/schedule/provider contract in this freeze; retain the existing catalogue references in `PORTS.md`, with architecture/sparse-provider compatibility unresolved. No new attention architecture or kernel was implemented.

The historical intermittent stall remains unexplained. Phase 5.1 ERR00100 probes and target MindIE indexed/sparse/MIX ABI inventory remain unavailable; provider ports and the dense fused SwiGLU/W8A8 producer remain blocked. No graph replay or owner-only gather was added. Historical P/R branches and baseline revisions remain unchanged. Phase 6 is frozen; hardware execution requires the separate campaign.
