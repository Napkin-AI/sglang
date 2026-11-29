# Phase 6 — frozen

CODE_COMPLETE / DEVICE_VALIDATION_PENDING for compatible Stage 1 combinations and Stage 2–4 patches. New tile geometry and fused residual/norm are quality-pending. Provider-specific ports remain blocked. The intermittent stall remains unexplained.
Branch: `feat/minimax-h3-final-integration`.
Base: `a1044672c6607ca80b6e270cc758aa7e8f9a56f9` (verified local P10).
Implemented scope: `01_INTEGRATION.md` through `04_ASCEND_PORTS.md`; the original Stage 5–6 handoffs are superseded by the reduced-scope freeze.

Final reduced-scope freeze supersedes the remaining Stage 5/6 instructions. Implementation is pinned at `5f484391f20cc47061f3a4766c847a8bda166691`; final handoff changes are documentation only. No additional implementation followed the user's explicit stop instruction. Keep this integration branch as the device-campaign source; do not merge into main, P10 or historical P/R branches. See [FINAL_DEVICE_HANDOFF.md](FINAL_DEVICE_HANDOFF.md) for the prioritized commands, retained Q2/FastH3 restrictions and required evidence. Final static checks passed across all 27 changed Python files and three launcher heredocs; no tests or workloads ran.

| Commit | Changes | Provenance |
|---|---|---|
| `a81ce2fb65635b8373352f0aecbdca1471351c97` | AdaLN loader/model/cache, request cleanup, opt-in Laser padding/pipeline in DiT and USP | P05 `7d5121505c177f3ea295a64326e348e26e7ec2f7`; necessary R05 attention dependency `3eb13eac909662f3ff9182e9340e5002c2b20b5b` |
| `e0456bbc5eeb0f6c0f4674998e8f28d3cb60dbd6` | R03 windowing and denoise integration; reject mismatched window/global AdaLN timestep bits before cache preparation | R03 `3608b0d3442787dfa19efb34295572e952d6a754` |
| `1ca3267ef36a19badc6f92fa3b8b54c144cbf203` | R02 selective W8A8 loader, formats, protected-layer selection and precision receipts | R02 `9f839de0da85dee87066a77e3b0b2c1a0d488869` |
| `c5593309c9a5e7bce71636253e0173cd147ec587` | Combine topology, online AdaLN, seam policy and Q2 controls; preserve P05 sidecar-builder identity metadata; recipes below | P05/R02 launcher deltas plus narrow integration wiring |
| `0ae1ae652d3c829e17ee5f56d837893fb2154f49` | Remove duplicate cold AdaLN timestep transfer; reuse opt-in request-owned window fusion buffers; emit per-rank NFE | Source review; workspace adapted from R04 `c2084b8a338e5e48cad08b75ee2b46e7187e2ab8` |
| `a80be4dfa2b37e57dae518f80eb4557c56e0256b` | Bind launcher/controller receipts to observed source, full device list and all-rank counters; exclude diagnostic timing before aggregation | Stage 2 source-proven receipt defects |
| `a662891f0d27d3878f5960b1fec1008963ba0ccb` | Stage 2 handoff and comparison gates | Static review only |
| `8cb102ccbcdb190ad23de671b32e5db60af0fe28` | Opt-in rectangular decoder tiles, group memory admission/fallback and actual tile receipts | Native partition/assembly; P03 receipt schema |
| `36dd5e7aedc070e6268c43b1d12c09c048b3e463` | Pinned NPU uint8 staging, temporal callback encoding, deferred shared errors, completed-file delivery and bounded worker-save fallback | P03 `b914a582c67f8261abca23ff875f59e746981e03` plus existing encoder/callback infrastructure |
| `934b1d45d27841958920a43ba5f7b9af2e1427c1` | Stage 3 handoff and acceptance gates | Static review only |
| `7a5afdb658e128cb6ad04214652dd69ece711b4d` | Opt-in direct Laser real-prefix output writes, preserving scaling and padding | Apache-2.0 R05 `3eb13eac909662f3ff9182e9340e5002c2b20b5b`, Laser backend |
| `9986dcd59906ad0e3444e86f329c9cdb3345c08b` | Opt-in numerical attention gated residual + norm2, through existing dense RMSNorm wrapper | Same R05 DiT source and current `RMSNorm.forward_npu`; Apache-2.0 |

The source branches share base `68e373c50c47492e5860e2d18a9599133ea9c754`.
Imports contain selected file deltas, not merged independent branch histories.
Graph replay and owner-only gather remain excluded. Replicated decode and eager VAE remain the reference. Stage 3 geometry/output and Stage 4 direct Laser/fused norm require explicit environment controls; broader R05 cross-block/RoPE/kernel fusions remain deferred.

Native+online, GLLL+online and LLLL+online are reachable. Standalone Q2 is reachable. Native+online+Q2 and windowed+online+Q2 are IMPLEMENTATION_BLOCKED: the existing DiT constructor only admits native online AdaLN together with unquantized or supported online FP8 weights; it rejects W8A8. The launcher rejects this combination before serving. No guard was bypassed.

No Phase 3/5/5.1 server source, `launch.txt` or `source.diff` was recovered: the cited `/home/aibot/h3-phase*` directories are absent locally. These local source pins do not establish equivalence to the historically measured revisions. Frozen P/R refs were preserved.

Validation: Python AST inspection, scoped Ruff lint/format checks, launcher `bash -n`, embedded Python AST inspection and Git whitespace review. No project code, tests, servers, downloads, benchmarks or profiling were run. No new correctness, media-quality or acceleration claim.

Authoritative final commands and restrictions: [FINAL_DEVICE_HANDOFF.md](FINAL_DEVICE_HANDOFF.md). Earlier stage reports preserve implementation provenance. Larger tiles require an admitted memory threshold; fused norm requires the explicit flag and numerical quality gate. Target provider/ABI inventory and Phase 5.1 probes remain unavailable. No stall root cause or latency gain is established. Stop here: no further coding stage or hardware campaign is authorized in this session.
