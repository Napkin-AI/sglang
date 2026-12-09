# A5 finalists source manifest

Fork branch [research/h3-a5-combined](https://github.com/OrangeRedeng/sglang/tree/research/h3-a5-combined). The verified starting head is `fa09e152e63c37bdfd44593f4018a4149eacbf1b`, five commits above `a74b82ca45cdea7bdc16053b4be0f45562436785` (Phase 8 A5). Deploy the full finalists SHA from the branch handoff and require the device launch receipt to record that SHA.

## Source lineage

| Source | Use |
|---|---|
| `a74b82ca45cdea7bdc16053b4be0f45562436785` | Inherited A5 admission, sparse call receipts, quantization and output stack |
| `cd554b25eb08d11671d11425fb2f82b179014ef8` | Inherited combined runtime and multi-window fusion |
| `46f213b04c4ccc0178b561df454a8d640f79aeb7` | Inherited A5 latent continuation and MXFP8 DiT admission |
| `f67ecf766b7a6daf79e5a88e9ad2fe67cd99bb1c`, `2a68547724` | Phase 7 runtime ancestry and the independent Ascend VDN port |
| `f60c9ed4397f3a86c25ac245a89c5b118c8e66ad` | R5 A3 foundation reviewed for provenance |
| `0adcdedf98009088ccc998f82f553dddba526e6f` | A0–A3 Phase 10 chunking source. Keep combined A0 behavior and record provenance of the committed AV tail |
| `e5fca52126a9fa0adaf8f4749d30134acd35bc6a` | Phase 10 windowing reference. Use the existing fixed/shifted planner and normalized overlap fusion |
| `21d8b83c776d3bb8e2028b69e2e32233f6be050b`, `3acf21582558841ade23a678f20d367af00cff55` | Phase 10 pre/post and delivery. Adapt P1 spatial templates to current continuation and windows. P2 was a separate window-only variant |
| `bfe49b0922a8ad7e40096a63fd1719e6d13705cf`, `a4bf2015ebd3515d7dbd52fd4a3f42f89105b591` | Later night interleave and linear AV overlap blend heads. Reviewed as independent experiments |

Recovered records include the A3 implementation package's `COMPLETE_STACK_AUDIT.md`, `SOURCE_AND_BENCHMARK_MATRIX.csv`, and `HOST_VALIDATION_REPORT.md`, the Phase 9 archive's `PHASE8_A3_REPORT.md` and `PHASE9_CODE_CHANGES.md`, and the Phase 10 delivery report. The later night heads were checked against the fork. The historical package reports 32.05 s for C3-A0 (one screen), 25.21 s for W4 confidence (first repeat 25.83 s), and byte-identical W3 media across the pre/post P-family. The A3 screens used 16 Ascend910_93, TP2/Ulysses8/Ring1 and manifest identity `14881f983aae500c03d3e9ad2ecbf4c3823ee2fbde616905b446f4b55e92be03`. Visual review of CTL-C3 and BM-COS comes from the handoff. Their original per-run receipts and media were unavailable locally.

The handoff's 28.34/17.91/15.84 s targets lack matched A5 source, policy, topology and timing receipts. The 2026-11-27 experiment report describes a 28.33 s sparse run using an initial dense MXFP4 step and three RainFusion mixed steps at 0.8 sparsity, with MXFP8 DiT and LightVAE. Its FP8/FP4 MIX description differs from other archives naming INT8 Q/K + FP8 V. The exact backend, precision routing, installed ABI and actual launches could not be tied to the timing. Phase 8's TP2/SP4 matrix and combined TP1/SP8 README are recipe evidence. The finalists use TP1/SP8 as the combined-branch placement and N0 as the matched control.

## Active stack

Status describes the finalist configuration and code paths. Source-confirmed activation still requires the target receipts in [the launch guide](A5_FINALISTS.md).

| Optimization | Status |
|---|---|
| Offline-merged FlashGen4 and LightVAE12 | Active by launch contract. Device-supplied manifest and verification receipt needed. LightVAE tile batch 2 and FA retained |
| MXFP8 DiT online weights and protected projections | Active. Exclude `token_refiner`, `final_layer`, `condition_proj` and `adaln_proj`. Check the per-rank loaded weights |
| Online AdaLN rebuild | Active. Sidecar and memo experiments inactive |
| NPU fused modulation | Active for the inherited lossless eager path when its runtime gates admit it. A5 numerical parity remains unverified |
| BF16 range protection | Inherited. The Phase 7 Laser FP16 boundary is inactive under FA. BF16 activations and protected projections retain their existing paths |
| Packed AV and absolute RoPE | Active. E3 gathers global IDs into its local layouts. E1/E2 keep existing continuation offsets and log committed AV provenance |
| Request-local pre/post reuse | P1 active for E1–E3. Reuses spatial templates only. P2 stays outside the finalist recipe |
| NPU QKV packing | Enabled through the inherited grouped Ulysses setting. Actual A5 dispatch remains unverified |
| Laser head pipelining and direct postprocessing | Incompatible with the selected FA route |
| Window workspace reuse and normalized overlaps | Active in E3, inactive in E1/E2/N0 |
| Native AV, NPU compact frame transfer and bounded host copy | Active by saved-file MP4 delivery contract. Confirm the selected output path and transfer trace |
| Single final AV decode and mux | Active. E1/E2 assemble the committed latent streams before decode |
| Boundary matching, shared-noise experiment, cosine crossfade, anchors, confidence/mask experiments | Inactive. E1/E2 use ordinary A0 and E3 uses LLLL shifted |
| Graph/compile, Cache-DiT, runtime LoRA, AdaLN memo, standalone SwiGLU quant fusion, rectangular decoder tiles | Inactive |

## Upstream review

| Source | Result |
|---|---|
| [#55809](https://github.com/sgl-project/sglang/issues/55809) | Roadmap separates warmup/CI, native acceleration and opt-in temporal modes |
| [#45181](https://github.com/sgl-project/sglang/pull/45181) at `3c158dc8703202ba46e756a917ae2ff50c350a8b` | Equivalent varlen NPU FA including the output copy, NPU dense fallback, current-stream softmax/linear branches with both return collectives, and platform registration in the combined branch. The fork additionally guards NPU Ulysses head divisibility and quantized VDN admission. A real hybrid checkpoint with linear-branch weights is required |
| [#55803](https://github.com/sgl-project/sglang/pull/55803) at `ac08973202ef3a93be53914674b0f255048158c1` | Online AdaLN overlaps the integrated online rebuild |
| [#55805](https://github.com/sgl-project/sglang/pull/55805) at `4ce684af12cfa2d99db222c67b9588f0f86ed180` | Near-main latent draft overlaps inherited continuation |
| [#55806](https://github.com/sgl-project/sglang/pull/55806) at `dbbb35fc895a1a3d93a0efd24f600e5a0c3d625a` | Near-main window draft overlaps inherited global scheduler, local predictions and absolute positions |
| [#55070](https://github.com/sgl-project/sglang/pull/55070) at `8d68e96c832e5cbf6621f15582b3900ba6c514a6` | Native VAE norm/RoPE and sync changes overlap inherited Ascend VAE work |
| [#55084](https://github.com/sgl-project/sglang/pull/55084) at `706f6442c1ee1ef8bc0e812f7f9d46914ee27bbd` | Shared light-decoder interface differs from the inherited explicit LightVAE12 path |

[#56699](https://github.com/sgl-project/sglang/pull/56699) was reviewed at `bbc393964a298dc0c0219b662df31738039b4220`.

- Packed trailing padding removal is compatible with the H3 packed contract. The explicit-precision MindIE-SD adapter already strips recognized trailing padding, splits genuine segments and zero-fills the output tail. The proposed native FIA TND alignment guard applies to the separate legacy `_quant_scheme` route. Its unaligned multi-segment branch falls through to unquantized FA in the proposed code, so it cannot establish a strict MXFP8 control. No native TND change is needed for the explicit provider lane.
- Prequantized MXFP8 tuples extend the offline ModelSlim scheme and assume its scale layout. The finalist optimizer uses online DiT weights and BF16 activations. The tuple path has no producer in this recipe. The full fused DiT suite rejects sequence parallelism, offline Q/K rotation and sparse-mask modes, among other conditions. SP8 alone disqualifies all three finalists. Guards are preserved.
- The VAE TileLang trial uses different decoder paths and a one-device validation setup. LightVAE12 plus the eight-device placement still needs its own parity and latency evidence.

## Device identity still required

Capture exact SoC, eight device IDs and rank mapping, container digest, driver, CANN build, torch, torch_npu and installed MindIE-SD wheel build and native ABI. Bind them to the source and checkpoint receipts. Phase 8 inspected provider source `7df9a9896e38f6d99141c4b65e7884bc18c60837`. The installed ABI remains unknown. The merged checkpoint inventory, exact LightVAE12 file and decoder checksum, and original ledger prompt must come from the device agent. HBM fit, native attention dtype/scale dispatch, AV continuity and wall-clock measurements remain open for all cases.
