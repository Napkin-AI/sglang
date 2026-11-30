# Phase 8 A5 compatibility and bounded matrix

Branch `research/h3-p8-a5`, independent base `f67ecf766b`. RGB timing/trim and
optional direct final stitching are ported from `168430eff6`; no branch merge.
No hardware probes, tests, inference, package changes or benchmarks ran here.

## Target and precision contract

Eight Ascend 950-class NPUs, TP2/SP4/Ulysses4/Ring1. H3's 56 heads give 28
TP-local heads, divisible by SP4; no synthetic Laser heads are required for FA.
`SGLANG_H3_A5_STACK=1` checks the selected runtime SoC and gates the new launcher
combinations. A3 keeps the existing backend/quantization/window admission rules;
the explicitly ported RGB timing correction is shared.

MXFP4 here means **sparse-attention Q/K/V operands**, not DiT weights. The
existing `Q5`/`Q5_FFN`/`Q5_ALLOWLIST` settings remain MXFP8 DiT-weight settings.
Retain the already accepted weight profile across the matrix; do not change
weight coverage or start another quantization campaign. Q0 is native BF16 with
the existing FP32 precision islands. No runtime LoRA.

Provider source inspected at **Ascend/MindIE-SD
`7df9a9896e38f6d99141c4b65e7884bc18c60837`**:
[public sparse API](https://github.com/Ascend/MindIE-SD/blob/7df9a9896e38f6d99141c4b65e7884bc18c60837/mindiesd/layers/flash_attn/sparse_flash_attn.py),
[RFv3 implementation](https://github.com/Ascend/MindIE-SD/blob/7df9a9896e38f6d99141c4b65e7884bc18c60837/mindiesd/layers/flash_attn/sparse_flash_attn_rf_v3.py).
The RFv3 MXFP4 branch rotates Q/K, creates packed FP4 E2M1 Q/K/V and E8M0
scales, and invokes `aclnnBlockSparseAttentionV3`. Q/K scales are
`[B,N,S,D/64,2]`; V scales `[B,N,ceil(S/64),D,2]`. Both use UINT8 storage with
explicit logical dtype codes. Zero `mxfp4_dst_type_max` selects OCP mode 2;
positive selects CX mode 3. No generic INT8/FP8 substitution was added.

These are **provider source contracts**, not observations of installed native
operands. Runtime receipts record actual public-API Q/K/V dtypes and successful
SDK call counts; internal quantized data/scales remain provider-owned and are
labelled unobserved. Confirm actual native dispatch/dtypes/scales in the device
agent's diagnostic trace before claiming MXFP4 execution. No SDK code was copied.

The upstream [950PR recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/MiniMaxAI/MiniMax-H3-NPU-950PR.md)
uses MXFP8 weights plus **mix** (INT8 Q/K + FP8 V) sparse attention. It is not an
MXFP4 sparse control. Local target metadata, installed A5 binaries and an accepted
four-step MXFP4 sparse policy were unavailable. **A5-0 is therefore not established
as a valid control. Start with native dense A5-D0 until the benchmark agent
confirms that exact environment and supplies the existing accepted policy.**
Do not upgrade shared packages to match the inspected source.

## Compatibility change

The explicit A5 lane admits RFv3/MXFP4 three-window execution only with Ring1,
256-token blocks and at least one sparse step in the actual four-step schedule.
Fifty-step start/end counts that make all four steps dense are rejected.
The installed public API must explicitly accept `precision`, `video_spans` and
both MXFP4 scale options; signature admission alone is not native-kernel proof.

Phase 7 already copies absolute AV RoPE IDs into each repacked window. Each
`_forward_dit` builds sparse metadata from that call's own `video_spans`, not
the full-video span. The SDK's multi-span route keeps non-video rows dense,
protects first-frame blocks and excludes trailing padding using real lengths.
Existing overlap merge and four global scheduler updates remain unchanged.
Three windows permit fixed/shifted seams, without disjoint context anchors.

## Launch matrix (device agent only)

Use the existing verified FlashGen4 + LightVAE12 manifest/receipt and ledger
prompt; 1344x768, 362 frames at 24 FPS, complete audio, four rungs
1000/700/400/150, shifts 12/3, seed 1101. Pin this branch's full source SHA and
keep source/checkpoint gates. Use an existing A5 container and the same accepted
residency/decoder/runtime settings for every row. No topology or policy sweeps.

| ID | Launcher case | Backend | Additional configuration |
|---|---|---|---|
| A5-D0 | B0 | fa | Native dense fallback control |
| A5-0 | B0 | ascend_sparse_attn | Exact accepted four-step MXFP4 policy |
| A5-1 | B0, serve-only | ascend_sparse_attn | Same policy/weights; RGB client below |
| A5-2 | W3 | fa | count=3, LLLL, shifted, overlap=.08 |
| A5-3 | W3 | ascend_sparse_attn | Same windows and accepted MXFP4 policy |
| A5-4 | W3 | ascend_sparse_attn | Same, overlap=.15; quality pending |

These commands run one case at a time. Before each command, set
`H3_QUANT_REFERENCE` to its same-SHA/checkpoint/placement Q0 map when the existing
weight profile requires one, and retain its exact `H3_QUANT_ALLOWLIST`. A Q0
reference from another attention placement is rejected by the existing gates.

```bash
launcher="$PHASE7_REPO/test/manual/minimax_h3_realtime/research/run_a3_windowing.sh"
: "${H3_CONTAINER:?Existing A5 container}" "${H3_CONTAINER_REPO:?This branch in container}"
: "${H3_CHECKPOINT_MANIFEST:?Verified merged manifest}" "${H3_CHECKPOINT_RECEIPT:?Verification receipt}"
: "${H3_PROMPT:?Exact ledger prompt}" "${H3_ARTIFACT_PREFIX:?Outside source checkout}"
export H3_SOURCE_SHA=$(git -C "$PHASE7_REPO" rev-parse HEAD)
export SGLANG_H3_A5_STACK=1 H3_NUM_GPUS=8 H3_SP_SIZE=4 H3_RING_SIZE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 H3_SEED=1101 H3_QUALITY=lossless
export H3_PROFILE=0 H3_REPEATS=1 SGLANG_H3_WINDOW_COUNT=2 H3_WINDOW_PARITY=0
export H3_QUANT_CASE="${H3_A5_WEIGHT_CASE:?Existing Q0/Q5/Q5_FFN/Q5_ALLOWLIST profile}"
unset H3_ATTENTION_CONFIG H3_WINDOW_POLICY H3_SEAM_POLICY H3_QUANT_CAPTURE H3_QUANT_REPLAY
unset H3_LASER_CROP_BEFORE_CAST H3_FFN_ACTIVE_FRACTION
H3_ATTENTION_BACKEND=fa H3_QUANT_REFERENCE="${H3_A5_NATIVE_DENSE_REFERENCE:-}" \
 bash "$launcher" B0 "$H3_ARTIFACT_PREFIX/A5-D0"
# Sparse rows remain blocked until this exact four-step policy is available.
policy="${H3_A5_SPARSE_POLICY:?Accepted RFv3 precision=mxfp4 JSON, not mix}"
H3_ATTENTION_BACKEND=ascend_sparse_attn H3_ATTENTION_CONFIG="$policy" H3_QUANT_REFERENCE="${H3_A5_NATIVE_SPARSE_REFERENCE:-}" \
 bash "$launcher" B0 "$H3_ARTIFACT_PREFIX/A5-0"
H3_ATTENTION_BACKEND=ascend_sparse_attn H3_ATTENTION_CONFIG="$policy" H3_SERVE_ONLY=1 H3_QUANT_REFERENCE="${H3_A5_NATIVE_SPARSE_REFERENCE:-}" \
 bash "$launcher" B0 "$H3_ARTIFACT_PREFIX/A5-1-server"
# Run A5-1's RGB client in a separate terminal against this resident server.
export SGLANG_H3_WINDOW_COUNT=3 H3_WINDOW_POLICY=LLLL H3_SEAM_POLICY=shifted
H3_ATTENTION_BACKEND=fa SGLANG_H3_WINDOW_OVERLAP=0.08 H3_QUANT_REFERENCE="${H3_A5_WINDOW_DENSE_REFERENCE:-}" \
 bash "$launcher" W3 "$H3_ARTIFACT_PREFIX/A5-2"
H3_ATTENTION_BACKEND=ascend_sparse_attn H3_ATTENTION_CONFIG="$policy" SGLANG_H3_WINDOW_OVERLAP=0.08 H3_QUANT_REFERENCE="${H3_A5_WINDOW_SPARSE_REFERENCE:-}" \
 bash "$launcher" W3 "$H3_ARTIFACT_PREFIX/A5-3"
H3_ATTENTION_BACKEND=ascend_sparse_attn H3_ATTENTION_CONFIG="$policy" SGLANG_H3_WINDOW_OVERLAP=0.15 H3_QUANT_REFERENCE="${H3_A5_WINDOW_SPARSE15_REFERENCE:-}" \
 bash "$launcher" W3 "$H3_ARTIFACT_PREFIX/A5-4"
# If the target provider rejects sparse windows, retain its error and use:
H3_ATTENTION_BACKEND=fa SGLANG_H3_WINDOW_OVERLAP=0.15 H3_QUANT_REFERENCE="${H3_A5_WINDOW_DENSE15_REFERENCE:-}" \
 bash "$launcher" W3 "$H3_ARTIFACT_PREFIX/A5-4-dense-fallback"
```

For A5-1, run `h3_chunks.py CONFIG --output NEW_DIRECTORY` **inside the container**
so boundary PNGs share paths with the server. CONFIG is the existing RGB schema:

```json
{
  "mode": "continuation", "duration_s": 15, "window_frames": 124,
  "overlap_frames": 1, "stitch_raw": true, "expected_canvas": [1344, 768],
  "deployment": {"family": "flashgen4", "manifest_sha256": "MANIFEST_SHA"},
  "endpoints": [{"url": "http://127.0.0.1:30088", "devices": [0,1,2,3,4,5,6,7],
    "deployment": {"family": "flashgen4", "manifest_sha256": "MANIFEST_SHA"}}],
  "request": {"model": "h3-research-MANIFEST_SHA", "prompt": "LEDGER_PROMPT",
    "num_inference_steps": 4, "flow_shift": 12, "audio_flow_shift": 3,
    "seed": 1101, "quality": "lossless",
    "target": {"short_edge": 768, "aspect_ratio": "16:9"}}
}
```

Replace MANIFEST_SHA with the verified manifest hash in all three positions and
LEDGER_PROMPT with the ledger prompt. The Phase 8 supplied manifest hash is
`14881f983aae500c03d3e9ad2ecbf4c3823ee2fbde616905b446f4b55e92be03`.
The RGB path stays T2VA then FL2VA boundary conditioning; native audio/sample
rounding and final mux are preserved, with no PCM-tail conditioning claim.

## Receipts and remaining validation

Preserve `comparison.json`, all-rank `precision-rank-*.json`,
`execution_counts.json`, `denoise.txt`, `npu-smi-*.txt`, samples and `summary.json`.
`H3 A5 attention ... receipts` in `server.log` separates returned sparse/dense SDK
calls per layer/rank/request and records the last actual SDK input/geometry.
Discovery uses `attn_impl` and distinct cached backend instances. Only H3's
custom attention class uses `_attention_impl`; shared instances are counted
once. Static review confirmed each window's local `video_spans` reaches
`_forward_dit` while RoPE IDs retain full-timeline coordinates. FA/sparse
W2–W4 and Q0/Q5 launcher combinations remain behind the explicit A5 gate.
Native expects 4 updates/4 forwards; W3 expects 4 updates/12 forwards. RGB has
three separate four-update requests; preserve its `windows.json`, `chunk-*.json`,
`result.json` and final MP4. No flags or SDK counters certify native MXFP4 kernels.

The latent path is not ported: phase-03 currently rejects sparse/quantized lanes.
No optional hybrid scheduling was added. Validate actual MXFP4 dispatch/scales,
matching weight selection, SP/head ownership, seam/audio quality, complete-file
playability, peak HBM and client E2E before comparing rows. Runtime correctness,
quality and acceleration remain unverified.
