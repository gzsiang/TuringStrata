# TuringStrata

A fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (upstream docs live there); this fork specializes it for **Turing (sm_75, RTX 20-series)** on the Qwen4-35B-A3B GGUF / `q4_lite` path.

## What this fork changes

1. **#9937 kqd fused prefill + GDN tensor-core path** (`engine/src/prefill/`: `moe_fused_iq.cu`, `gdn_tc.cuh`, `kernels.cu`). On sm_75 the fused expert path never set up `d.kqd` / `occ_kqd5` / `occ_kqd6`, so UD-Q4_K_XL's Q4_K/Q5_K gate-up with a Q5_K/Q6_K down fell back to the int8 dp4a kernels; this sets up the two 128-row down instances, lets `kKqDownGeo` take the pair on Turing, and extends `t75_pair_ok` / `native_supported`. Needs all four env vars:
   `STRATA_PF_FUSED=1 STRATA_PF_FUSED_SM75=1 STRATA_PF_FUSED_KQ=1 STRATA_PF_FUSED_KQD=1`.
2. **#9152 q4-lite 22 GB card bound** (`engine/src/q4lite/q4_bw.hpp`): raise the 2080 Ti VRAM upper bound from 13 GiB to 24 GiB so 22 GB modded cards match `BwSku::TuringRtx20Class` (Engine B / strata-q4-lite path only).

## Measured (informal: n=2, single machine, NOT a benchmark)

Rig: RTX 2080 Ti 22 GB (sm_75, PCIe 3.0). Model: Qwen4-35B-A3B abliterated UD-Q4_K_XL (self-built pack), 512K context, spec 3, batch 1, STRATA_BF16_TC=0. One ~91K-token real-task prompt per shot (cold send, fresh nonce, reused=0; 2 shots per arm; server-side timings):

| arm | prefill tok/s | decode tok/s |
|-----|---------------|--------------|
| stock 0.1.83 | 1932 | 117.9 |
| this fork (#9937) | 2279 | 119.2 |
| this fork + KQD env set | 2277 | 128.1 |

Cumulative over stock: **prefill 1932 → 2277 (+17.9 %), decode 117.9 → 128.1 (+8.6 %)** — n=2, one machine, indicative only. Log acceptance: no `not covered` / `unsupported down type` lines in the engine log.

## Updates

本表随每次新提交更新（新条目置顶；实测列在 stage 结果出来前填 `pending`）。

| 日期 | 提交/PR | 改动 | 实测效果 |
|------|---------|------|----------|
| 2027-01-03 | 配置实测轮（无代码变更） | 20 键 A/B 精筛 | 胜出 1 项 STRATA_DEQUANT_SIDE=1（bitwise，decode +6.1%），其余平手/负归档，多槽聚合到顶 ~1.2×。 |
| 2026-12-18 | `08a7ec07a`（fork 主干，含上游 PR #9937 / #9152） | kqd fused prefill + GDN TC 路径（env 四键 `STRATA_PF_FUSED/_SM75/_KQ/_KQD=1`）；q4-lite 22 GB 卡型上限 | prefill 1932→2277 (+17.9 %)，decode 117.9→128.1 (+8.6 %)（n=2 指示性，见表上） |
| 2027-01-03 | `audit-turing-20270103`（#8965 / #5137 / #7991） | GR up75/down 分组 LR==256 分支；sm_75 5-8 列 interleaved 表；SELECT_LONG 编译门 | **均未采纳并入 main**：A 2281.7/122.2、B 2284.6/124.0、C 2288.6/123.1、D 2291.0/119.9、F 2247.9/116.1（#8965 双键 decode −6.4 %）；E 初测 2282.0/131.2(79 %) 但固定题面复核 130.8 vs B 138.4 未复现；#5137 窗口不触发 |

教训：冷发 nonce 每发不同 → 接受率随内容波动，A/B 须固定题面 + 多轮均值；temp=0 思考模型仍非确定。

## More

- Patch-level detail and build notes: [README-TURING.md](README-TURING.md).
- License: MIT, same as upstream — see [LICENSE](LICENSE).