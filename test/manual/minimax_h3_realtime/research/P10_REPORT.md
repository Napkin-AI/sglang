# P10 controlled integration

Status: evidence-gate implementation ready for review; runtime integration and A3 exit BLOCKED. Clean integration base is R09 d2a56ae7456aea4f3e1410b0c3b3613ff70d070b, preserving per-case launcher source selection, R01 lineage, checkpoint verification and existing campaign supervision. No CPU tests, CI or hardware runs, per user instruction. No claimed validation from formatting.

All P03/P04/P05/P06/P07/P09 remote heads were refreshed against local inventory. P10_SOURCE_INVENTORY.json records exact commits, changed files and admission decisions. P03/P04/P05/P06 are prototypes; P09 is device-pending; P07 is blocked by native timebase compatibility. None has matched accepted A3 evidence, so no runtime candidate was merged and no unvalidated combined default was created. P08 remains excluded.

Implemented a read-only companion admission gate and complete-MP4 ledger, reusing the existing controller for actual campaign scheduling. There is no new scheduler. Gate requires clean exact candidate source, matched checkpoint/prompt/schedule/encoding/topology contract, separate physical-card/visible-die counts, at least three warmed unprofiled complete outputs, exact per-rank NFE and precision/kernel/peak-memory evidence, and hash-bound raw artifacts. Failed runs and diagnostic/warmup/profile samples remain explicit. Ledger reports raw samples, median/range, RTF, failure rate and per-rank high water. It never sums concurrent stages or individual speedups. Quality receipts bind both complete baseline and candidate bundles. Positive median difference only yields eligibility for review, never automatic merge; interaction validation remains mandatory. This is a screening gate, not a statistical performance proof.

Overlap/conflict audit: P03 edits entrypoint conversion, NPU VAE batch controls and launcher. P05 edits DiT AdaLN memo, including TP collectives and event lifetimes. P04 edits stage execution diagnostics and launcher residency/topology controls. P09 edits optional MindIE sparse provider/metadata. P06 edits denoise counters, potentially adjacent to P05's runtime; P07 has no runtime change. Launcher edits overlap and must be reconciled deliberately. P03 pinned staging and P05 memo consume additional memory; P04 residency can alter those lifetimes. P05 currently excludes offloaded/quantized AdaLN, so supported combinations must be demonstrated rather than bypassed. Optional MindIE import/API changes require independent native/MindIE lanes. No speculative conflict resolution is committed without eligible inputs.

Prepared workflow (commands not executed): launch frozen dense B0 through the existing verified launcher on 16 allocated A3 visible dies, with existing offline-merged manifest/receipt, same prompt/seed/geometry/encoding and no runtime LoRA. Keep one warmup separate, then >=3 unprofiled repeats, preferably five. Collect all-rank NFE, actual kernels/precision and raw AV receipts. Repeat FL2VA and Ref2VA where affected. Normalize those existing controller artifacts into the documented bundle fields consumed by p10_integration_gate.py; this code does not pretend existing logs already satisfy missing evidence.

```bash
H3_NUM_GPUS=16 H3_LASER16=1 H3_REPEATS=5 bash test/manual/minimax_h3_realtime/research/run_a3_windowing.sh --inside "$PWD" B0 /new/artifacts/P10-B0
python test/manual/minimax_h3_realtime/research/p10_integration_gate.py /operator/evidence/baseline-bundle.json
python test/manual/minimax_h3_realtime/research/p10_integration_gate.py /operator/evidence/candidate-bundle.json --package P03 --baseline /operator/evidence/baseline-bundle.json --quality /operator/evidence/quality-receipt.json
```

The separate baseline/candidate bundles must use the same evidence-root directory for their relative artifact paths. Contract hash uses SHA256 of sorted compact JSON; quality receipt hashes use the same serialization of the full respective bundle. Every run declares completed/failed status, warmup/diagnostic/profiled flags, source SHA/dirty state, exact client boundary, fallback state, actual media, rank records and artifact proofs. See the gate implementation for field-level schema; no fabricated sample performance file is supplied.

No measured latency ledger exists yet, so residual seconds to target, candidate ranking and best integrated configuration remain unavailable. P10 is not a completed A3 exit. A5 absence is not the current blocker: the blocked requirement is unexecuted A3 evidence under the user's no-tests/no-hardware instruction. Later eight-A5 target validation is independently pending. Public checkpoint IDs and hashes must come from the verified operator manifest, not guessed from historical branches.

## Corrective increment

Phase 5 matrix and candidate inventory refreshed; experimental optimizations remain independent. Static inspection only. No execution validation.

Latest corrective increments add request-prepared AdaLN tables and opt-in NPU owner-audio execution alongside distributed video tile owners. Phase 5 must check all-stream completion, AV receipts and cancellation. Current pins are recorded in P10_SOURCE_INVENTORY.json.

Latest inventory now records complete branch diffs from each independent implementation base, including P03 40aaa5bc6eb5905aeadc2fb86a3dd71356f7804a (owner-only tile gather behind SGLANG_H3_VAE_OWNER_GATHER; replicated decode stays default), P05 f0b7b9b62151 (generalized Laser head padding via SGLANG_H3_LASER_HEAD_ALIGN covering TP8/SP1 and TP1 56-to-64). Request-context AdaLN tables, warm-table agreement, bias/time-embedding invalidation and cleanup are in the acceptance matrix. Remaining interface work is recorded per package in P10_SOURCE_INVENTORY.json.
