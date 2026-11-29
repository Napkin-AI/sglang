# Stage 1 configurations — prepared, not executed

Target: synchronized native AV, 1344×768, 24 FPS, 362 frames, four-step receipt-verified offline-merged FlashGen4 + LightVAE. Use the existing manifest/verification receipt; do not invent server checkpoint paths or rebuild/download weights in this coding phase. The manifest controls checkpoint identity, scheduler rungs and modality shifts.

Run future commands from this checkout on the Docker host. Set the four paths below to existing host/container locations; manifest and receipt paths must be readable inside the container. Use an absolute artifact prefix writable there. A separate test agent executes these recipes.

```bash
export H3_CONTAINER=sglang-a3-diffusion
export H3_CONTAINER_REPO=/absolute/container/path/to/sglang
export H3_CHECKPOINT_MANIFEST=/absolute/container/path/to/flashgen4-manifest.json
export H3_CHECKPOINT_RECEIPT=/absolute/container/path/to/verified-checkpoint-receipt.json
export H3_NUM_GPUS=16 H3_SP_SIZE=8 H3_RING_SIZE=1 H3_LASER16=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export H3_QUALITY=lossless H3_PROFILE=0 H3_REPEATS=3
export SGLANG_H3_NPU_ADALN_MEMO=0
export SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=0
unset H3_QUANT_CASE H3_QUANT_REFERENCE H3_QUANT_CAPTURE H3_QUANT_REPLAY
unset H3_ADALN_ONLINE H3_WINDOW_POLICY H3_SEAM_POLICY H3_ATTENTION_BACKEND H3_ATTENTION_CONFIG
launcher=test/manual/minimax_h3_realtime/research/run_a3_windowing.sh
out=/absolute/container/path/to/phase6-artifacts

# Native reference and native + online AdaLN.
bash "$launcher" B0 "$out/native"
H3_ADALN_ONLINE=true bash "$launcher" B0 "$out/native-online"

# Approximate attention lanes; AV/seam quality remains pending.
H3_ADALN_ONLINE=true H3_WINDOW_POLICY=GLLL H3_SEAM_POLICY=shifted \
  bash "$launcher" W2 "$out/glll-online"
H3_ADALN_ONLINE=true H3_WINDOW_POLICY=LLLL H3_SEAM_POLICY=shifted \
  bash "$launcher" W2 "$out/llll-online"

# Independent opt-in two-group Laser collective pipeline, same online lane.
H3_ADALN_ONLINE=true SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2 \
  bash "$launcher" B0 "$out/native-online-pipeline2"
```

The launcher passes `--minimax-h3-adaln-online true|false`, disables memo for online rebuild and retains the loader's sidecar/online mutual exclusion. Online AdaLN reads native checkpoint projections without constructing resident AdaLN projection modules. Request finalization clears prepared ownership. Window plans must match the global plan's exact host FP32 timestep bits before sharing cache slots. Scheduler updates remain once per step; real DiT invocations are counted separately (four updates/four evaluations for native; four/seven for GLLL; four/eight for LLLL).

TP2/SP8 means **16 visible devices**, ring1/Ulysses8. Local packed heads are expected to pad 28→32 with `H3_LASER16=1`; the receipt labels this expectation, not observed dispatch. Physical card/die mapping remains to be verified. Native default geometry, replicated VAE decode and eager execution are retained. Pipelining is off in the shared recipe and requires explicit `SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2`; divisibility/backend eligibility still applies. For secondary 8-visible-device recipes use `H3_NUM_GPUS=8 H3_SP_SIZE=4 H3_RING_SIZE=1 H3_LASER16=0`. TP8/SP2 on sixteen devices uses `H3_SP_SIZE=2`; it is a memory alternative, not an assumed faster setting.

## Standalone selective Q2

Q2 selects middle-block MLP projections from a matching Q0 precision map. Token refiner, final layer, condition and AdaLN projections stay protected. Checkpoint, source and placement identities must match; no Q0 map was available locally or generated here. Q0's load receipt includes the complete precision map; Q2 retains the existing quantized weight-format checks and receipts.

```bash
H3_QUANT_CASE=Q0 bash "$launcher" B0 "$out/q0"

# Set this to the exact timestamped Q0 artifact directory printed above.
export H3_QUANT_REFERENCE=/absolute/container/path/to/q0-B0-TIMESTAMP/precision-rank-0.json
H3_QUANT_CASE=Q2 bash "$launcher" B0 "$out/q2"
```

Q2 resolves to `--component-quantizations.transformer w8a8_int` and the selector's complete `--component-quantization-ignored-layers.transformer` list. It keeps resident BF16 AdaLN projections. The online-weight conversion is opt-in; existing SRT quantized checkpoint loading keeps `online_weights=False`.

| Requested combination | Availability |
|---|---|
| Native reference | Prepared above |
| Native+online | Prepared above; device parity pending |
| Native+online+Q2 | Unavailable: W8A8/online-AdaLN constructor guard |
| GLLL+online | Prepared above; attention quality pending |
| LLLL+online | Prepared above; attention quality pending |
| Best eligible windowing+online+Q2 | Unavailable under the same guard; no best lane selected without quality/device evidence |

## Separate device acceptance

Verify exact checkout SHA, clean tracked diff, checkpoint receipts, complete visible-device list and actual topology first. Establish the native baseline, then raw numerical/AV parity for online AdaLN, then window quality and standalone Q2. Check all-rank collective completion, cleanup after cancellation/error, true NFE versus updates, effective padding and pipeline dispatch. Screen pipelining separately before combining it with other candidates. Preserve slow samples and keep profiled/diagnostic runs out of performance aggregates. Compare complete client E2E on matched settings; historical timings are reference only.

Source overlap was checked before implementation, including open SGLang H3 work and drafts, vLLM-Omni H3 Ascend work and vllm-ascend. SGLang [#44738](https://github.com/sgl-project/sglang/pull/44738) overlaps R02's W8A8 implementation; this stage reuses the pinned R02 adaptation. No upstream merge/cherry-pick or optional model/attention port was performed. Historical device artifacts and installed provider ABI inventory remain unavailable here.
