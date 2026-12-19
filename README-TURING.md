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

## Recommended runtime env (RTX 2080 Ti 22 GB, measured 2027-01-03)

Measured on the rig above (cold-send A/B, paired nonces, 4 shots/arm, reused=0):
- STRATA_PF_FUSED=1 STRATA_PF_FUSED_SM75=1 STRATA_PF_FUSED_KQ=1 STRATA_PF_FUSED_KQD=1  (required for the #9937 fused path; +17.9% prefill, +8.6% decode vs stock)
- STRATA_DEQUANT_SIDE=1  (bitwise; +6.1% decode, 4-pair A/B)
- STRATA_BF16_TC=0  (BF16 tensor-core projections measured negative on decode)
- STRATA_SM75_PERF default-on (series kernels)
Rejected after measurement (don't bother): GR_UP75=2/GR_DOWN_TG=4 combo (-6.4% decode), SPEC 2 (-5.3%), SPEC_LONG_CTX=65536 (-10.6%), QSA_ROWS (-1.7%), SIDE_MIXER=2 (-2.9%), ATTN_DAILY (+2.0% within noise), PLE_COMPACT (already on), BATCH=2 multi-slot (~1.1-1.2x aggregate ceiling: window/draft budget, not KV).

## License

MIT, same as upstream - see [LICENSE](LICENSE).