# Stage 3 — VAE geometry and compact output

CODE_COMPLETE / DEVICE_VALIDATION_PENDING. Both controls are opt-in. No decoder, encoder, media generation, test, benchmark or profiling run was executed here. Stages 1–2, replicated tile all-gather and the eager VAE reference remain available.

| Commit | Changed files | Provenance |
|---|---|---|
| `8cb102ccbcdb190ad23de671b32e5db60af0fe28` | Video VAE wrapper, `klvae.py`, H3 decoding stage, research launcher | Existing split/assembly; P03 receipt schema from `b914a582c67f8261abca23ff875f59e746981e03` |
| `36dd5e7aedc070e6268c43b1d12c09c048b3e463` | `entrypoints/utils.py`, `entrypoints/npu_frame_transfer.py`, `encode_while_decoding.py`, H3 decoding stage | P03 bounded frame iterator plus the existing encoder, callback and AV output chain |

## Spatial geometry

`SGLANG_H3_VAE_TILE_SHAPE=256x320` or `320x320` changes decoder tiles only. `256x256` requests the reference geometry with receipts; leaving the variable unset preserves the original path. New shapes require NPU tiled video decode, spatial stride 16, and the native 256-pixel tile / 64-pixel minimum-overlap contract. Other configurations fail at VAE construction.

The native/LightVAE decoder has a 1×1 post-quantization projection, packs latent tokens at spatial stride one, and expands each token to a 16×16 pixel patch. Both alternatives therefore preserve integral latent slices and edge coverage. Existing partitioning redistributes overlaps in multiples of 16, with minimum overlap 64; assembly still blends vertically before horizontally. Temporal chunking, isolated frames, padding and temporal overlap are unchanged. Tile self-attention spans its whole tile: a 64-pixel overlap does not establish output equivalence after changing geometry. Both alternatives are **quality-pending**; exact quality falls back to 256×256.

For the 768×1344 canvas, source-derived spatial grids are 4×7 at 256×256, 4×5 at 256×320, and 3×5 at 320×320. These are planning counts, not measured execution or acceleration. The runtime receipt supplies actual counts and shapes for each temporal window.

New shapes also require a positive `SGLANG_H3_VAE_TILE_MIN_FREE_BYTES`, chosen by the separate device agent from an admitted decode-memory budget. The query runs after VAE placement/autocast preparation. One MIN reduction agrees the least free memory across the existing decode group before any tiles launch. Insufficient memory or an unavailable query selects the reference geometry on the entire group. This threshold is an admission policy, **not** an activation-memory estimator or a guarantee against OOM; account for tile batches, retained tiles, gather/assembly and encoder queues. There is no rank-local retry or new gather protocol.

`H3 VAE execution` logs the existing `h3.vae_execution.v1` schema on every rank: request ID, requested/effective shape, memory threshold and observed group minimum, fallback reason, and bounded per-window records with latent shape, actual tile shape/count, decoded spatial pixel area, overlaps, ownership and effective batch cap. Shape/receipt state is restored in `finally`. Actual area is per temporal-window spatial grid; use the recorded latent shape for temporal/batch interpretation.

## Compact AV output

`SGLANG_H3_NPU_FRAME_TRANSFER=1` activates NPU support in the existing MP4 encoder. H3's finished temporal callbacks normalize/crop frames on device, then the existing `×255 → clamp → uint8` conversion queues compact RGB chunks. A producer event orders a separate D2H stream; one pinned staging buffer and the existing bounded queue feed the existing ffmpeg process. Buffers remain live through copy completion and pipe writes, including failure cleanup. Codec, compression, x264 preset and audio normalization/mux arguments use the existing helpers.

Only replica output owner zero opens the encoder. After all decode collectives finish, all ranks reach the cancellation check; the owner closes the encoder and shares any output error through the existing AV error broadcast. Callback failures are retained until that point, preventing an owner exception from stranding peer collectives. The owner checks the emitted frame count, logs `H3 compact output`, and returns completed file paths. The existing output validator accepts paths and the worker skips tensor saving, removing the full-video CPU conversion/list/IPC path on the owner. Peers still decode real replicated tensors; no placeholders or owner-only gather were introduced.

Actual compact requests require a single saved video, file-path-only delivery, and no raw-frame retention, interpolation, upscaling, custom output transforms or compile mode. Unsupported requests fail explicitly. Warmup keeps the original decode path. The worker save path can also reuse P03's replayable `NpuFrameStream` when a tensor reaches normal file saving: bounded pinned uint8 chunks replace a complete CPU frame list, retaining the existing encoder/mux retry behavior. Without the flag, behavior is unchanged.

## Prepared recipes and acceptance

Use the verified checkpoint, container paths, topology and shell variables from [Stage 1](PHASE6_INTEGRATION.md). Run only in the separate device campaign:

```bash
H3_ADALN_ONLINE=true SGLANG_H3_VAE_TILE_SHAPE=256x256 \
  SGLANG_H3_NPU_FRAME_TRANSFER=0 bash "$launcher" B0 "$out/vae-reference"

# Set a measured/admitted per-rank free-memory threshold; no value is assumed here.
: "${SGLANG_H3_VAE_TILE_MIN_FREE_BYTES:?Set the admitted decode-memory budget}"
export SGLANG_H3_VAE_TILE_MIN_FREE_BYTES
H3_ADALN_ONLINE=true SGLANG_H3_VAE_TILE_SHAPE=256x320 \
  SGLANG_H3_NPU_FRAME_TRANSFER=0 bash "$launcher" B0 "$out/vae-256x320"
H3_ADALN_ONLINE=true SGLANG_H3_VAE_TILE_SHAPE=320x320 \
  SGLANG_H3_NPU_FRAME_TRANSFER=0 bash "$launcher" B0 "$out/vae-320x320"

H3_ADALN_ONLINE=true SGLANG_H3_VAE_TILE_SHAPE=256x256 \
  SGLANG_H3_NPU_FRAME_TRANSFER=1 bash "$launcher" B0 "$out/compact-reference"
```

First replay identical saved video/audio latents against the native full decode and callback decode; compare normalized frames, pre-codec uint8 bytes, frame order/count and PCM. No new latent export/replay tool was added. The separate agent must capture/replay through the existing decoder interfaces or recovered P03 tooling. Then inspect spatial/temporal seams and synchronized AV across multiple prompts for each new geometry. Verify all-rank receipts, exact-quality and low-memory fallback, encoder failure/cancellation cleanup, subsequent-request recovery, bounded host staging and peak HBM. Combine geometry and compact output only after their separate gates pass.

Compare matched complete client E2E, preserving slow samples. Encoding now overlaps decode and its final flush is inside the owner decoding stage; historical VAE/transport timers do not have identical boundaries. No new speed, memory-saving or quality result is claimed.

References inspected: [LightX2V tile selection](https://light-ai.top/LightX2V-BLOG/posts/MiniMax-H3-Inference-Optimization-EN/) uses 304×320 on RTX 5090 and excludes MP4/network time; its geometry/results were not copied as A3 acceptance. [SGLang #44807](https://github.com/sgl-project/sglang/pull/44807) overlaps tile validation; this patch narrowly guards the new shapes. [vLLM-Omni #7017](https://github.com/vllm-project/vllm-omni/pull/7017) documents temporal callbacks and error ownership; the existing local callback implementation was reused. Open SGLang/vLLM-Omni work, including drafts, and vllm-ascend references were searched. No upstream PR history, new kernel, VAE graph path or vendor operator was imported.

Static validation: Python AST, scoped Ruff lint/format checks, all launcher Python heredocs, `bash -n`, whitespace and source review of imports, ownership, callbacks, collective/error ordering and final worker delivery. Device validation remains pending.
