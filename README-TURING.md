# TuringStrata

A sm_75 (Turing, RTX 20-series) specialization fork of upstream
[Niko1221/Strata](https://github.com/Niko1221/Strata) v0.2.34.

## Changes

Both changes are taken from upstream pull requests; this fork only merges them
and does not claim performance numbers the upstream PRs did not measure:

1. **PR #9937** (old-llm) - Turing kqd fused prefill: set up `d.kqd` /
   `occ_kqd5` / `occ_kqd6` for the UD-Q4_K_XL K-quant gate-up + Q5_K/Q6_K
   down pair on sm_75, accept the pair in `t75_pair_ok`, plus the GDN
   tensor-core path (`engine/src/prefill/`: moe_fused_iq.cu, gdn_tc.cuh,
   kernels.cu; gates `STRATA_PF_FUSED_KQD`, `STRATA_GDN_TC75`).
2. **PR #9152** (olayying) - raise the 2080 Ti VRAM upper bound in
   `engine/src/q4lite/q4_bw.hpp` from 13 GiB to 24 GiB so 22 GB modded cards
   match `BwSku::TuringRtx20Class` (Engine B / strata-q4-lite path only).

Applied as: #9937 via `git apply` (clean); #9152 as a single-line manual edit
(the upstream hunk context had drifted).

## Measured (informal: n=2, single machine, NOT a benchmark)

Rig: RTX 2080 Ti 22 GB (sm_75, PCIe 3.0). Model: Qwen4-35B-A3B abliterated
UD-Q4_K_XL (self-built pack), 512K context, spec 3, batch 1,
STRATA_BF16_TC=0. One ~91K-token real-task prompt per shot (cold send, fresh
nonce, reused=0; 2 shots per arm; server-side timings):

| arm | prefill tok/s | decode tok/s |
|-----|---------------|--------------|
| stock 0.1.83 | 1932 | 117.9 |
| this fork (#9937) | 2279 | 119.2 |
| this fork + KQD env set | 2277 | 128.1 |

The KQD fused path needs ALL FOUR env vars:
`STRATA_PF_FUSED=1 STRATA_PF_FUSED_SM75=1 STRATA_PF_FUSED_KQ=1 STRATA_PF_FUSED_KQD=1`.
Log acceptance: no `not covered` / `unsupported down type` lines in the engine
log. n=2, one machine, not a benchmark - treat the numbers as indicative.

## License

MIT, same as upstream - see [LICENSE](LICENSE).