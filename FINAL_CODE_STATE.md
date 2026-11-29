# Phase 6 — Stages 1–2

CODE_COMPLETE / DEVICE_VALIDATION_PENDING for compatible Stage 1 combinations and Stage 2 patches. The intermittent stall remains unexplained.
Branch: `feat/minimax-h3-final-integration`.
Base: `a1044672c6607ca80b6e270cc758aa7e8f9a56f9` (verified local P10).
Scope: `01_INTEGRATION.md` and `02_RUNTIME_FIXES.md`; Stages 3–6 have not been implemented here.

| Commit | Changes | Provenance |
|---|---|---|
| `a81ce2fb65635b8373352f0aecbdca1471351c97` | AdaLN loader/model/cache, request cleanup, opt-in Laser padding/pipeline in DiT and USP | P05 `7d5121505c177f3ea295a64326e348e26e7ec2f7`; necessary R05 attention dependency `3eb13eac909662f3ff9182e9340e5002c2b20b5b` |
| `e0456bbc5eeb0f6c0f4674998e8f28d3cb60dbd6` | R03 windowing and denoise integration; reject mismatched window/global AdaLN timestep bits before cache preparation | R03 `3608b0d3442787dfa19efb34295572e952d6a754` |
| `1ca3267ef36a19badc6f92fa3b8b54c144cbf203` | R02 selective W8A8 loader, formats, protected-layer selection and precision receipts | R02 `9f839de0da85dee87066a77e3b0b2c1a0d488869` |
| `c5593309c9a5e7bce71636253e0173cd147ec587` | Combine topology, online AdaLN, seam policy and Q2 controls; preserve P05 sidecar-builder identity metadata; recipes below | P05/R02 launcher deltas plus narrow integration wiring |
| `0ae1ae652d3c829e17ee5f56d837893fb2154f49` | Remove duplicate cold AdaLN timestep transfer; reuse opt-in request-owned window fusion buffers; emit per-rank NFE | Source review; workspace adapted from R04 `c2084b8a338e5e48cad08b75ee2b46e7187e2ab8` |
| `a80be4dfa2b37e57dae518f80eb4557c56e0256b` | Bind launcher/controller receipts to observed source, full device list and all-rank counters; exclude diagnostic timing before aggregation | Stage 2 source-proven receipt defects |

The source branches share base `68e373c50c47492e5860e2d18a9599133ea9c754`.
Imports contain selected file deltas, not merged independent branch histories.
R05 modulation fusions, new VAE/output paths, graph replay and owner-only gather are excluded. Replicated decode and eager VAE remain the reference.

Native+online, GLLL+online and LLLL+online are reachable. Standalone Q2 is reachable. Native+online+Q2 and windowed+online+Q2 are IMPLEMENTATION_BLOCKED: the existing DiT constructor only admits native online AdaLN together with unquantized or supported online FP8 weights; it rejects W8A8. The launcher rejects this combination before serving. No guard was bypassed.

No Phase 3/5/5.1 server source, `launch.txt` or `source.diff` was recovered: the cited `/home/aibot/h3-phase*` directories are absent locally. These local source pins do not establish equivalence to the historically measured revisions. Frozen P/R refs were preserved.

Validation: Python AST inspection, scoped Ruff lint/format checks, launcher `bash -n`, embedded Python AST inspection and Git whitespace review. No project code, tests, servers, downloads, benchmarks or profiling were run. No new correctness, media-quality or acceleration claim.

Recipes and future acceptance: [Stage 1](test/manual/minimax_h3_realtime/research/PHASE6_INTEGRATION.md), [Stage 2 findings and comparisons](test/manual/minimax_h3_realtime/research/PHASE6_RUNTIME_FIXES.md). R04 D1 device traces are unavailable locally; no stall root cause or latency gain is established. Resolve the published tip with `git rev-parse HEAD`; the launcher records the source SHA and tracked diff. Next stage, when requested: `03_VAE_OUTPUT.md`.
