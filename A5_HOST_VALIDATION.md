# A5 finalists host validation

Ran on CPU from the combined worktree using `/home/orangeredeng/code/sglang/.venv/bin/python`. The workspace parent interpreter lacked Triton. The tests below use the SGLang environment and mock the NPU/provider where applicable.

| Check | Result |
|---|---|
| Existing packed layout, windowing, denoise loop, Ascend FA and sparse metadata, VDN, admission, AV output/decode and RGB chunking suites | 237 passed, 43 skipped, 20 subtests passed, 10 failed |
| Same selection at the unmodified starting SHA | 231 passed, 43 skipped, 20 subtests passed, 16 failed |
| Six restored W3 workspace tests | The inherited tests called the removed `_fuse_three` name. Updated their calls to `_fuse_multiple`. Both output dtypes and all three tested offsets pass the existing nested-fusion parity and workspace reuse assertions |
| Adapted historical A0/P1 CPU checks | 10 passed, 2 P2 cases deselected. C3 and C2 with P0/P1 each exercised the continuation driver with a mocked DiT and scheduler. Verified frame ranges, completed 107/603 latent grid, guide ownership/ranges, absolute chunk origins, cancellation cleanup and 12/8 scheduler/forward counts. P1 cached/uncached packing preserves FP64 positions and tags |
| W3 and GLLL counters | Existing denoise-loop tests exercise one global trajectory, 4 updates, 12 forwards for all-local W3 and 10 forwards with the first step global. Workspace comparisons exercise normalized overlap fusion |
| AV final decode | Source trace from `MiniMaxH3Pipeline.create_pipeline_stages` has one decoder after denoising. The continuation driver publishes full video/audio latents and performs zero intermediate decodes. Native audio owner/share tests pass for the serial ordering used on the A5 path |
| Dense MXFP8 and RFv3 | Explicit FA metadata selects MindIE-SD MXFP8. Existing provider mocks cover packed segment/padding behavior, precision forwarding, missing provider and dispatch paths. RFv3 eligibility requires explicit MXFP4/Ring1/256-token blocks and at least one sparse step on the actual schedule. Native kernel and precision fallback counts remain device checks |
| VDN | Existing hybrid/VDN suites plus a direct admission probe with a non-hybrid architecture reject a checkpoint without the linear branch |
| Default path | P1 remains opt-in and its templates are request-owned. Continuation/windowing remain opt-in. Baseline test comparison showed the same ten unrelated failures below |
| Recipe smoke | Bash and embedded Python syntax passed. Used synthetic checkpoint files with the existing verifier, stubbed `sglang serve`, and parsed the four launch commands with the checkout CLI definitions. FA/MXFP8, TP1/SP8/Ulysses8/Ring1, online MXFP8 and protected projections matched the recipes |

The ten inherited failures were reproduced in a clean detached checkout at `fa09e152e63c37bdfd44593f4018a4149eacbf1b`.

| Tests | Failures |
|---|---|
| Hybrid override and dual-variant admission | 4 fixtures lack `lora_path` or `lora_weight_name` |
| CUDA side-stream audio overlap | 2 fixtures expect the mocked encoder finish hook. The overlap route is CUDA-only |
| Historical RGB chunking | 3 fixtures use the old `probe_media` signature and 1 expects timestamp trim instead of sample-index trim |

Reproduce the broad selection from the source checkout.

```bash
export PYTHONPATH="$PWD/python"
unit=python/sglang/multimodal_gen/test/unit
python -m pytest -q -p no:cacheprovider \
  "$unit"/test_{minimax_h3_packed_sequence,minimax_h3_denoise_loop,ascend_fa,minimax_h3_vdn,hybrid_window_h3_attention,minimax_h3_admission,minimax_h3_audio_decode_order,minimax_h3_output_validation,minimax_h3_ascend_sparse_metadata}.py \
  test/manual/minimax_h3_realtime/research/test_h3_chunks.py
```

No model was loaded or device job run. Actual eight-device HBM, collective behavior, attention dispatch, numerical parity, media quality and end-to-end measurements are pending the checkpoint and software receipts in [the source manifest](A5_SOURCE_MANIFEST.md).
