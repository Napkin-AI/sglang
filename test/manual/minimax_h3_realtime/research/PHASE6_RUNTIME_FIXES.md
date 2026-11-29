# Stage 2 — source-proven runtime and receipt fixes

CODE_COMPLETE / DEVICE_VALIDATION_PENDING for the patches below. The intermittent 38.46→48.47 s server stall remains unexplained. The referenced Phase 3/5 server directories and R04 D1 device traces are unavailable locally. No allocator or HCCL cause is inferred from the historical timings.

| Location | Defect and change | Safety boundary / future comparison |
|---|---|---|
| `minimax_h3_adaln_cache.py`, `build` | Each missing host timestep plan was copied to the device separately for embedding and slab metadata. Reuse the first device tensor for both consumers. | Same plan values, embedding shape, stream, slot publication and collectives. Compare cold online-rebuild raw output and preparation time against Stage 1; warm cache hits never enter this loop. |
| `windowing.py`, `WindowPredictions.predict` | Each local step allocated complete AV fusion outputs through `cat`; reuse two request-owned FP32 prediction buffers per window plan. Adapted from R04 `c2084b8a338e5e48cad08b75ee2b46e7187e2ab8`. | Opt-in `SGLANG_H3_WINDOW_WORKSPACE=1`; default unchanged. Preserve the same lerp inputs/weights and AV packing. A stream change raises before reuse. Buffers are owned by the request's plans and released on return/error; there is no global cache. Compare raw output, peak memory, allocation receipts and complete E2E, including shifted plans. |
| `denoising.py` and launcher | Rank-zero summary alone did not establish all-rank NFE. Log actual completed scheduler-update and DiT-forward counters on each rank; require a complete, duplicate-free request/rank set in `execution_counts.json`. | One host log per rank after the loop under existing execution logging. No new device synchronization, hooks or collectives. Counters measure logical model invocations; they do not certify executed block/kernel counts. |
| Launcher and `experiment_controller.py` | Case fingerprints used the campaign SHA despite case-specific source overrides; ledger events omitted observed source. Use effective case source/root/launcher for fingerprints and carry observed execution identity into events. | A supplied `H3_SOURCE_SHA` must match the execution checkout before serving. Record actual root, launcher, source SHA and tracked diff hash. Reject incomplete/duplicate device lists and validate new per-rank receipts. Physical card/die mapping remains a separate device check. Older frozen launchers retain their existing receipt handling. |
| Launcher and controller timing classification | Synchronized stage profiling and diagnostic logs were absent from timing classification. Fully diagnostic runs attempted an empty timing aggregate before exclusion. | Classify supported diagnostic flags explicitly; skip their timing aggregate, retain their raw samples and mark ledger events diagnostic. Profiled runs are excluded too. No sync diagnostics were enabled or introduced. |

R04's existing workspace and R05's existing packing/pipeline/fusion source were inspected first. R05 modulation fusions remain outside this stage. Conditioning already shares refined prompts, the denoise loop already prepares complete AdaLN schedules, VAE autocast weights already have a dtype guard, and output follows the existing encoder/transport path; no speculative reload, stream or communication rewrite was added.

## Future acceptance — not executed

Use [the Stage 1 recipes](PHASE6_INTEGRATION.md) with the same verified checkpoint, topology, prompts, seeds and quality. First establish Stage 1 versus Stage 2 native/online controls, with `SGLANG_H3_WINDOW_WORKSPACE=0`. Compare cold rebuild separately from warm reuse. Then screen the workspace within the same window lane:

```bash
# In the Stage 1 recipe environment; run only by the separate device agent.
H3_ADALN_ONLINE=true H3_WINDOW_POLICY=GLLL H3_SEAM_POLICY=shifted \
  SGLANG_H3_WINDOW_WORKSPACE=0 bash "$launcher" W2 "$out/glll-workspace-off"
H3_ADALN_ONLINE=true H3_WINDOW_POLICY=GLLL H3_SEAM_POLICY=shifted \
  SGLANG_H3_WINDOW_WORKSPACE=1 bash "$launcher" W2 "$out/glll-workspace-on"
```

The workspace is also reachable with W1 or LLLL/W2. It is rejected by the launcher for native/single-window cases. Check `H3 window workspace ... allocations=... logical_bytes=...`; shifted plans own separate buffers and allocate lazily on first use. This count is not peak HBM.

For every completed sample require `execution_counts.json` to contain all visible ranks: four updates/four DiT evaluations for native, four/seven for GLLL, four/eight for LLLL. Verify source/device identity in `comparison.json`, `samples.jsonl` and controller events. Inject cancellation/error in the future device campaign to check request cleanup and subsequent requests. Keep slow samples; do not interpret a faster sample as proof that the intermittent stall is repaired.

Validation performed here: Python AST inspection, scoped Ruff lint/format inspection, all embedded launcher Python AST blocks, `bash -n`, Git whitespace and call-chain review. No project imports, CPU/NPU tests, workloads, downloads, profiling or benchmarks were executed. New runtime behavior remains device-validation-pending.
