# Stage 4 — bounded Ascend ports

CODE_COMPLETE / DEVICE_VALIDATION_PENDING for two opt-in ports. Sparse/provider-dependent candidates remain blocked. No project imports, tests, probes, model runs, downloads, profiling or benchmarks were executed.

| Commit | Implementation | Source / license |
|---|---|---|
| `7a5afdb658e128cb6ad04214652dd69ece711b4d` | `laser_attn.py`: direct real-prefix output write in the existing packed Laser branch | OrangeRedeng/sglang R05 `3eb13eac909662f3ff9182e9340e5002c2b20b5b`, same file; port of sgl-project/sglang #53105 at `b14183c4e3d8f05dd1f5b4d496b3566b946ec781`; Apache-2.0 |
| `9986dcd59906ad0e3444e86f329c9cdb3345c08b` | `models/dits/minimax_h3.py`: attention gated residual + RMSNorm before MLP | Bounded subset of the same R05 DiT source; reuse current `runtime/layers/layernorm.py::RMSNorm.forward_npu`; Apache-2.0 |

## Implemented paths

`SGLANG_H3_LASER_DIRECT_POSTPROCESS=1` selects direct output writing for one real segment plus alignment padding, equal Q/K/V shapes, FP16/BF16 inputs and at least the existing 2048-row Laser minimum. The same valid prefix of Q, K and V is sliced; preprocessing retains BF16 range compensation, softmax scaling and operator sequence/head padding. Value rescaling remains in the operator output dtype before conversion. Only real rows are copied/cast to the final output; padding is zeroed. Short/multi-document/ineligible layouts keep their existing attention path. Crop-before-cast is required. This is an exactness candidate, not an accepted parity result.

The integration already has generalized synthetic-head padding/trim, opt-in Ulysses pipelining and mask-free real-prefix attention. This port changes no RoPE, head ownership, reference/target positions, masks or collectives. It composes in source with the Stage 1 pipeline flag; combined device acceptance remains separate.

`SGLANG_H3_NPU_FUSED_MODULATION=1` plus `quality=lossless` selects the bounded R05 residual/norm2 fusion. The gate product still rounds to BF16. `self.norm2(gated, residual)` calls the existing dense NPU RMSNorm wrapper; indexed scale/shift and the MLP/output gate keep their existing dispatch. Fused add/norm can change intermediate rounding, so this is explicitly a **numerical quality lane**. `quality=exact` leaves the reference path active even when the flag is set. Defaults remain off.

Startup requires a callable installed `torch_npu.npu_add_rms_norm`. Execution rejects non-eager/grad-enabled calls, selective FFN, Cache-DiT preservation, prequantized MXFP8 MLP input, non-NPU/mismatched devices, non-BF16 operands or an incompatible norm module/weight. No cross-block norm1 fusion, new kernel or grouped-MoE ABI is introduced. Q2 still invokes `self.mlp` and its configured linear modules; protected-layer selection, precision maps and INT8 weight formats are unchanged. Online AdaLN and window plans supply the same compact parameters as before.

The source ABI evidence is the existing wrapper: `npu_add_rms_norm(residual, x, weight, variance_epsilon)` returns the normalized output and residual through `RMSNorm.forward_npu`. Read-only package metadata inspection found no `torch-npu`, `mindiesd`, `sgl-kernel-npu` or `attentions` in this interpreter. The target server ABI/binaries were unavailable; callable checking is not target ABI or execution validation. Confirm the reported target stack before acceptance. Recipes below cover primary-transformer T2VA; secondary-transformer Ref2VA quality mounting was not changed or claimed validated.

## Candidate comparison and stop decisions

| Candidate inspected | Finding / disposition |
|---|---|
| [SGLang #53105](https://github.com/sgl-project/sglang/pull/53105), head `b14183c4e3d8f05dd1f5b4d496b3566b946ec781` | Reuse the already-pinned R05 subset. Existing SwiGLU and QKV/pipeline paths are present; no duplicate port. New Triton QK-norm/RoPE kernels and broader fusions remain deferred. |
| [Omni #7235](https://github.com/vllm-project/vllm-omni/pull/7235), head `db89bbf8e9da9aee2cea225b1b03da278bf7b642` | Its RainFusion padding-mask capability flag is framework-specific. Local dense Laser already slices all Q/K/V prefixes and keeps padding independent. No capability flag or query-tail passthrough copied. |
| [Omni #6876](https://github.com/vllm-project/vllm-omni/pull/6876), head `0f313543c008d105ab237efccff6cbee886d3fd2` | Fixes an `F.linear(weight)` quantization bypass. Local H3 MLP already calls `fc1`/`fc2` modules; the new fusion preserves them. No duplicate INT8 dispatch fix or coverage expansion. |
| [Omni #6281](https://github.com/vllm-project/vllm-omni/pull/6281), head `7d74126f0723d355d82b47e98f820394320e1a4a` | FP32 fused modulation removes BF16 roundings; it supports the numerical classification, not exactness. Its Triton kernels were not imported. |
| [Omni #10263](https://github.com/vllm-project/vllm-omni/pull/10263), head `79f404af6547bdf99dc1d32e9150a73d60a50a80` | MindIE indexed modulation depends on particular SDK exports/fixes. Target exports and row-strided ABI evidence are unavailable: IMPLEMENTATION_BLOCKED for that provider port. |
| [Omni #6037](https://github.com/vllm-project/vllm-omni/pull/6037), head `e3e14d3fa127869a59c8ff755d63631824973b06` | RFv3/MIX results use an Ascend 950PR/dev-provider stack. No recovered Phase 5.1 ERR00100 probe or matching A3 provider inventory establishes a small fix: IMPLEMENTATION_BLOCKED; sparse code left unchanged. Dense fallback is not counted as sparse. |
| Dense SwiGLU + W8A8 producer fusion | Existing `srt/hardware_backend/npu/moe/activation.py::NPUSwigluDeepEPKernel` binds `sgl_kernel_npu.operators.activation.swiglu_quant` with grouped-MoE arguments, not the required H3 dense contract. No adapter guessed; IMPLEMENTATION_BLOCKED. Existing native SwiGLU remains available. |

Live searches included open SGLang H3 fusion/attention work and drafts, vLLM-Omni references, MindIE-SD and vllm-ascend modulation/fusion queries. The latter two returned no matching PRs for those queries; this does not establish absence of relevant work, including GitCode changes. No independent branch history was merged and no vendor-kernel debugging was attempted.

## Prepared acceptance recipes — not executed

In the [Stage 1 recipe environment](PHASE6_INTEGRATION.md), keep Stage 3 geometry/output controls unset and use the same verified checkpoint/topology. Each line launches a separate matched case:

```bash
unset SGLANG_H3_VAE_TILE_SHAPE SGLANG_H3_NPU_FRAME_TRANSFER
H3_ADALN_ONLINE=true H3_QUALITY=exact SGLANG_H3_LASER_DIRECT_POSTPROCESS=0 \
  SGLANG_H3_NPU_FUSED_MODULATION=0 bash "$launcher" B0 "$out/ports-reference"
H3_ADALN_ONLINE=true H3_QUALITY=exact SGLANG_H3_LASER_DIRECT_POSTPROCESS=1 \
  SGLANG_H3_NPU_FUSED_MODULATION=0 bash "$launcher" B0 "$out/laser-direct"

H3_ADALN_ONLINE=true H3_QUALITY=lossless SGLANG_H3_LASER_DIRECT_POSTPROCESS=0 \
  SGLANG_H3_NPU_FUSED_MODULATION=0 bash "$launcher" B0 "$out/norm-reference"
H3_ADALN_ONLINE=true H3_QUALITY=lossless SGLANG_H3_LASER_DIRECT_POSTPROCESS=0 \
  SGLANG_H3_NPU_FUSED_MODULATION=1 bash "$launcher" B0 "$out/norm-fused"
```

Also run exact quality with the fusion flag on as a reference-path control. After separate acceptance, compose the two flags, then Stage 1 pipeline/windowing or standalone Q2. Q2 requires a fresh same-SHA Q0 map and `H3_ADALN_ONLINE=false`; online+Q2 remains blocked. The launcher forwards flags, guards crop/order and Cache-DiT/selective-FFN conflicts, and records requested port controls and numerical classification in `comparison.json`. Those fields are configuration, not dispatch evidence.

The separate device agent must confirm actual dense `npu_add_rms_norm`/Laser dispatch on every rank, valid-row/raw output parity for direct writes (including padded heads/tails and BF16 outliers), numerical tolerance plus multi-prompt AV quality for fused norm, and unmodified quantized linear/protected-layer dispatch. Verify all-rank NFE/collective completion, failure guards, memory and complete client E2E on matched settings. Preserve slow samples. No quality or acceleration result is inferred from static review.

Validation here: Python AST inspection, scoped Ruff lint/format, launcher Bash and embedded Python syntax, whitespace and final call-chain/shape/config review. No tests or profiling. New paths remain DEVICE_VALIDATION_PENDING.
