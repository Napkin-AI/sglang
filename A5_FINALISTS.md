# MiniMax-H3 A5 finalists

Use the same eight Ascend 950-class devices, TP1/SP8/Ulysses8/Ring1, offline-merged FlashGen4 and LightVAE12 for all runs. E1 and E2 share the dense MXFP8 attention control because the historical sparse launch receipt is incomplete. E3 uses the same dense attention to isolate windowing. See [source manifest](A5_SOURCE_MANIFEST.md) and [host validation](A5_HOST_VALIDATION.md).

| Case | Sampling | Scheduler updates | DiT forwards | Final decode/mux |
|---|---|---:|---:|---:|
| E1 C3-A0 | RGB [0,141), [119,260), [238,362) with a committed local AV-tail guide | 12 | 12 | 1 |
| E2 C2-A0 | RGB [0,192), [170,362) with the same guide policy | 8 | 8 | 1 |
| E3 W3 | LLLL, shifted seams, overlap 0.08, one global AV trajectory | 4 | 12 | 1 |
| N0 | Monolithic T2VA with the same dense MXFP8 attention and weights | 4 | 4 | 1 |

## Serve

Start from the pinned checkout inside the existing A5 image. Use a fresh shell with the checkout's installed dependencies and the allocated devices visible. Set these inputs before copying the setup and one case command.

| Input | Value |
|---|---|
| `H3_SOURCE_SHA` | Full integration commit SHA from the branch handoff |
| `H3_CHECKPOINT_MANIFEST`, `H3_CHECKPOINT_RECEIPT` | Absolute paths to the FlashGen4 manifest and its existing verification receipt including LightVAE12 |
| `H3_CHECKPOINT_MANIFEST_SHA` | Canonical manifest SHA256 from that receipt |
| `H3_A5_SOFTWARE_RECEIPT` | Absolute path to a device-side record of image digest, SoC, driver, CANN, torch, torch_npu and MindIE-SD build/ABI |
| `H3_RESULTS` | Absolute writable path outside the source checkout |
| `H3_PROMPT` | Exact CTL-C3 ledger prompt, also used for E2/E3/N0 |
| `H3_SEED` | 1102 by default. Use 1101 only for a separately identified historical comparison |

Use the checkout's `checkpoint_contract.py verify MANIFEST RECEIPT` on the device filesystem if a verification receipt must be regenerated. Use the same verified files and ABI record throughout the matrix.

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_H3_A5_STACK=1 SGLANG_H3_LOG_DENOISE=1
export SGLANG_CACHE_DIT_ENABLED=false SGLANG_CACHE_DIT_TAYLORSEER=false
export SGLANG_H3_NPU_FRAME_TRANSFER=1 SGLANG_H3_NPU_FUSED_MODULATION=1
export SGLANG_H3_NPU_ADALN_MEMO=0 SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2
export SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK=1
export SGLANG_H3_DENOISE_RUNGS=1000,700,400,150
export SGLANG_H3_PREPOST_CASE=P1
unset SGLANG_H3_LATENT_CONTINUATION SGLANG_H3_WINDOW_MODE
unset SGLANG_H3_QUANT_CAPTURE SGLANG_H3_QUANT_REPLAY

serve_a5() (
    set -euo pipefail
    case_id=$1
    test "$(git rev-parse HEAD)" = "${H3_SOURCE_SHA:?}"
    test -z "$(git status --porcelain --untracked-files=no)"
    : "${H3_CHECKPOINT_MANIFEST:?}" "${H3_CHECKPOINT_RECEIPT:?}"
    : "${H3_CHECKPOINT_MANIFEST_SHA:?}" "${H3_A5_SOFTWARE_RECEIPT:?}"
    out="${H3_RESULTS:?}/$case_id"
    mkdir -p "$H3_RESULTS"
    mkdir "$out"
    python3 - "$out" "$H3_SOURCE_SHA" "$H3_CHECKPOINT_MANIFEST" \
      "$H3_CHECKPOINT_RECEIPT" "$H3_CHECKPOINT_MANIFEST_SHA" "$H3_A5_SOFTWARE_RECEIPT" <<'PY'
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, "test/manual/minimax_h3_realtime/research")
from checkpoint_contract import digest, load_verified, reject_runtime_lora

out, source, manifest_path, receipt, manifest_sha, software = sys.argv[1:]
out = Path(out)
reject_runtime_lora()
manifest = load_verified(manifest_path, receipt, expected_family="flashgen4")
if digest(manifest) != manifest_sha or manifest["decoder"]["kind"] != "lightvae":
    raise ValueError("Expected the pinned FlashGen4 manifest with LightVAE12")
(out / "deployment.json").write_text(json.dumps({
    "source_sha": source, "manifest_sha256": manifest_sha,
    "checkpoint_sha256": manifest["checkpoint_sha256"],
    "model": manifest["model"], "decoder": manifest["decoder"],
}, indent=2))
shutil.copyfile(manifest_path, out / "checkpoint-manifest.json")
shutil.copyfile(receipt, out / "checkpoint-receipt.json")
shutil.copyfile(software, out / "software-receipt.txt")
PY
    export SGLANG_H3_QUANT_AUDIT="$out" SGLANG_H3_QUANT_METHOD=mxfp8
    export SGLANG_H3_QUANT_CHECKPOINT="$H3_CHECKPOINT_MANIFEST_SHA"
    export SGLANG_H3_QUANT_SOURCE="$H3_SOURCE_SHA"
    export SGLANG_H3_QUANT_PLACEMENT=TP1:SP8:Ulysses8:Ring1:fa:mxfp8
    sglang serve --model-path "$(jq -er .model "$out/deployment.json")" \
      --served-model-name minimax-h3-a5 --model-type diffusion --model-variant fl2va \
      --host 127.0.0.1 --port 30088 --master-port 30090 \
      --num-gpus 8 --tp-size 1 --sp-degree 8 --ulysses-degree 8 --ring-degree 1 \
      --dit-cpu-offload false --component-residency text_encoder=layerwise-offload \
      --pin-cpu-memory true --minimax-h3-adaln-online true \
      --component-quantizations.transformer mxfp8 \
      --component-quantization-ignored-layers.transformer token_refiner final_layer condition_proj adaln_proj \
      --minimax-h3-lightvae-decoder-path "$(jq -er .decoder.path "$out/deployment.json")" \
      --vae-config.decoder-tile-batch 2 --component-attention-backends video-vae=fa \
      --warmup-steps 4 --warmup-mode server \
      --enable-breakable-cuda-graph false --enable-torch-compile false \
      --attention-backend fa --attention-backend-config '{"precision":"mxfp8"}' \
      --output-path "$out/server-media" 2>&1 | tee "$out/server.log"
)
```

**E1**

```bash
SGLANG_H3_LATENT_CONTINUATION=1 SGLANG_H3_CONTINUATION_WINDOW_FRAMES=141 \
SGLANG_H3_CONTINUATION_OVERLAP_FRAMES=22 serve_a5 E1
```

**E2**

```bash
SGLANG_H3_LATENT_CONTINUATION=1 SGLANG_H3_CONTINUATION_WINDOW_FRAMES=192 \
SGLANG_H3_CONTINUATION_OVERLAP_FRAMES=22 serve_a5 E2
```

**E3**

```bash
SGLANG_H3_WINDOW_MODE=global-local SGLANG_H3_WINDOW_COUNT=3 SGLANG_H3_WINDOW_POLICY=LLLL \
SGLANG_H3_SEAM_POLICY=shifted SGLANG_H3_WINDOW_OVERLAP=0.08 \
SGLANG_H3_WINDOW_WORKSPACE=1 serve_a5 E3
```

**N0**

```bash
serve_a5 N0
```

If E3 fragments scenes, rerun its command with `SGLANG_H3_WINDOW_POLICY=GLLL` and case ID `E3-GLLL`. Expect one full forward and nine local forwards with four updates. Treat it as the E3 replacement. Bring down the current server before starting another case.

## Request

From the same checkout in another terminal, wait for `curl -fsS http://127.0.0.1:30088/health`. Set `case_id` to the server's case. Use one full request as warmup and one unprofiled request for latency, in addition to the server's internal warmup. Afterward export `H3_DIAGNOSTIC=1` and run the same client block for one separate request with a server performance dump. Use native tracing on the diagnostic request. Keep diagnostic times out of the comparison.

```bash
case_id=E1
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python3 - "$case_id" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event
from time import perf_counter

sys.path.insert(0, "test/manual/minimax_h3_realtime/research")
from h3_chunks import Client
from runner import probe_media

out = Path(os.environ["H3_RESULTS"]) / sys.argv[1]
prompt = os.environ["H3_PROMPT"]
seed = int(os.getenv("H3_SEED", "1102"))
client = Client("http://127.0.0.1:30088", 1800)
payload = dict(
    model="minimax-h3-a5", prompt=prompt, task="t2va", conditions=[],
    target=dict(short_edge=768, aspect_ratio="16:9", duration_seconds=15),
    num_outputs_per_prompt=1, num_inference_steps=4, flow_shift=12,
    audio_flow_shift=3, seed=seed, quality="lossless",
)
diagnostic = os.getenv("H3_DIAGNOSTIC") == "1"
labels = ("diagnostic",) if diagnostic else ("warmup", "measured")
if diagnostic:
    payload.update(profile=True, profile_all_stages=True, num_profiled_timesteps=4,
                   perf_dump_path=str(out / "diagnostic.perf.json"))
request_file = "diagnostic-request.json" if diagnostic else "request.json"
(out / request_file).write_text(json.dumps(payload, indent=2))
for label in labels:
    path = out / f"{label}.mp4"
    start = perf_counter()
    response = client.generate(payload, path, Event())
    elapsed = perf_counter() - start
    media = probe_media(path, require_stream_durations=True)
    (out / f"{label}.json").write_text(json.dumps(dict(
        source=json.loads((out / "deployment.json").read_text()),
        client_e2e_s=elapsed, response=response, http=client.last_timing,
        media=media,
    ), indent=2))
    if (media["width"], media["height"], media["fps"], media["frames"]) != (1344, 768, 24, 362):
        raise ValueError(f"Incorrect output geometry: {media}")
    if abs(media["duration_s"] - 362 / 24) > 1 / 24 or abs(media["audio_duration_s"] - 362 / 24) > 0.1:
        raise ValueError(f"Incorrect AV duration: {media}")
if not diagnostic:
    subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(out / "measured.mp4"),
                    "-map", "0:a:0", "-c:a", "pcm_s16le", str(out / "measured.wav")], check=True)
PY
```

## Acceptance and artifacts

- Join `measured.json` to `server.log` by request ID and to `deployment.json` by source/checkpoint. Report client submit-to-download E2E, server latency, DiT, video VAE and audio decode latency. Use request-scoped stage metrics or a separate synchronized trace and identify the timing source. Save all eight ranks' peak HBM with the sampling method. A sampled high-water mark should carry its sampling interval.
- In `server.log`, check `H3 latent continuation ... receipt=` and `H3 denoise execution`. E1/E2 guide receipts identify their prior committed source chunk and its video/audio latent intervals. E3 logs `H3 window geometry` and step routing, including the shifted plans. Confirm original RoPE IDs for window rows, absolute timeline origins in continuation, complete 107/603 latent coverage, and a single AV decode/mux per request.
- Save weight audit files and a request-scoped native operator trace under the case directory. For the DiT, confirm quantized FP8 Q/K/V with MX scales reaching the native dense attention kernel for every measured step/forward. Check provider precision, kernel name, layout, operand and scale dtypes, and fallback counts. The FA backend name and SDK return alone cannot establish native MXFP8. Dense BF16 VAE/refiner or other protected paths should be attributed to their actual component.
- Keep the measured MP4, WAV and boundary frames under the same directory. Check both sides of RGB 119/141 and 238/260 for E1, and 170/192 for E2. For E3 use the logged seams of both shifted plans, mapped back to RGB. Watch and listen to the full output. Reject fragmentation, deformation, ghosting/blur, frame loss, narrative discontinuity, audio breaks, AV desync or hidden fallback. Seam PSNR is supporting evidence only.
- CTL-C3 at seed 1102 had the strongest prior visual assessment. BM-COS showed blur and object deformation. E2 tests the quality and overhead tradeoff of fewer, larger chunks. Its peak HBM and latency are open questions.
