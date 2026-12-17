# Qwen4-35B-A3B MTP 投机解码可行性分析（2026-12-16）

> 结论先行：**技术可行，经济账成立但门槛陡**。checkpoint 与 llama.cpp 库层的全部要件都在，缺的是驱动循环和三个 FlagMega 侧新件。通往 15 tok/s 的门槛是一个数：**MTP 草稿的 top-1 接受率 p**（分离循环需 p≥0.875，融合循环需 p≥0.725）。Stage 0 用 1–2 天零风险测出 p，再决定投入。

## 1. 资产盘点（全部确认过，非推断）

| 层面 | 现状 | 证据 |
|---|---|---|
| GGUF checkpoint | **完整 MTP 层**：blk.40.* 30 个张量——整套 transformer 块（attn_q/k/v/output+norms、MoE experts+router+shexp、hc_attn/hc_ffn）+ nextn 头（eh_proj[4096,2048]、enorm、hnorm、hc_head_down/up/norm）+ indexer；`qwen4exp.nextn_predict_layers` 已声明；输出头与主干共享 `output.weight` | GGUFReader 实查（912 张量，层 0..40） |
| llama.cpp 库层 | `LLAMA_CONTEXT_TYPE_MTP` 草稿上下文（graph type DECODER_MTP：**仅第 40 层的 attention+idx cache，无 recurrent**）；主干图输出 `t_h_nextn`→`build_h_nextn_dev` 写共享缓冲，MTP 图 `get_rows` 读回（llama-graph.cpp:2950/4679）；`llama_batch_ext` 为 MTP 增设 n_embd_state=8192 的 state 输入通道；回滚原语 `llama_memory_hybrid_idx::seq_rm` + recurrent rs_replay 模式 | 源码实查 |
| llama.cpp 工具层 | **无任何投机驱动**：无 llama-speculative*，main/llama-bench 无 draft/MTP 开关——驱动循环必须自建（工具二进制，库不改动，同 fm-prefill-dump 先例） | grep 实查 |
| FlagMega 现状 | decode m=1 程序 + prefill 多行程序（i8mm 多行核，m≥8 形态）；provider 识别"token embedding + PLE rows"开头的主干图；MTP 图形状与 decode-m=2 图形状均未支持 | 本仓库 |

MTP 数学（SPEC §7）：`hn = RMS8192(h)⊙hnorm`，`en = RMS(e)⊙enorm` 复制 4 流，`X_s = eh_proj·[en; hn_s]`，一层 HC+QSA attention、一层 HC+MoE，hc_head mixer 后乘**共享 output.weight**；MTP 残差 [8192] 链式供下一步草稿用。MTP 层无 PLE、无 GDN recurrent（草稿上下文只有 attention/idx cache）。

## 2. 经济模型（基于 T12 的 72.6ms 实测分解）

> **更新（2026-12-16，k15 后）**：本节数字基于融合前的 72.6ms 分解。T13 融合（k15）后单 token 基线已升至 **14.28–14.31**（launch median 69ms），省掉的 ~3ms 全部来自"逐 token 集"的胶水项（~5 → ~2）。影响方向：① 对照更强基线，**盈亏点 p 比表中（按 13.73 算的 0.72/0.63）更高**；② 15 tok/s 门槛的周期耗时（125/~115ms）会小幅下降（逐 token 集变便宜），**p 门槛略有放宽但需按 k15 态重新归因后重算**；③ Stage 0 的 go/no-go 逻辑与 p≥0.75 初筛门不变。

每步成本分类（ms/步）：
- **稠密摊薄集**（权重读与 m 无关，m=2 只加算不计带宽）：logits 9.8 + qkv 6.6 + out_proj 5.1 + z 3.8 + hc 6.5 ≈ **31.8**
- **逐 token 集**（随 m 线性）：MoE 20.2 + recurrent 5.0 + attention 机制 ~5.5 + 胶水 ~5 + 杂 ~2.5 ≈ **40.8**

循环形态与门槛（greedy，标准投机循环：每周期 verify m=2 [u_{k+1}, G]，G 命中则双 token 落袋，未命中回滚 1 个位置、无 m=1 重跑——u_{k+2}=argmax(logits[0]) 免费已知，下周期作 row 0）：

| 形态 | 周期耗时 | 吞吐公式 | 13.73 盈亏点 | 15 tok/s 门槛 |
|---|---|---|---|---|
| A：分离循环（draft 12ms + verify 113ms 两个 launch） | 125ms | (1+p)/0.125 | p ≥ 0.72 | **p ≥ 0.875** |
| B：融合循环（draft 并入 verify 单 launch，logits 3 行共享 417MB 读） | ~115ms | (1+p)/0.115 | p ≥ 0.63 | **p ≥ 0.725** |

draft 成本 = MTP 层 ~2ms + **共享头 logits 9.8ms**（词表 argmax 必须全量读）——这是形态 A 的主要税，也是形态 B 存在的理由（417MB 读一次服务 3 行）。DeepSeek-V3 级 MTP 的 greedy top-1 接受率经验值 0.8–0.9，但**本口径的 bench（tg128，随机 token 种子 7）是 OOD 输入**，p 可能显著低于自然文本——必须实测。参考：n-gram 草稿（host PLE 哈希现成，0ms）在随机 token 上 p≈0，在自然文本上可能 0.5–0.7（若目标口径换成真实文本服务吞吐，这是一条便宜得多的路线）。

## 3. 工程分解（四件，按依赖序）

1. **p 测量工具（Stage 0，1–2 天，零 FlagMega 改动）**：纯 llama.cpp 小工具（库不改）：主 ctx greedy 生成 N token（两种 regime：bench 随机 token / 自然文本），逐步喂 MTP ctx（token+h_nextn），数 P(MTP top-1 == trunk top-1)。**附带验证项：GDN recurrent 回滚可用性**（`seq_rm` 对 recurrent cache "can refuse"→rs_replay 模式是否覆盖 qwen4exp 的 hybrid_idx 记忆；miss 路径的回滚质量决定形态 A/B 的真实成本）。**Gate：p(bench) ≥ 0.75 继续，否则止损**（p≥0.75 时形态 A 已 14.0，形态 B 15.2）。
2. **decode-m=2 verify 程序（Stage 1，~1 周）**：importer 放开 decode num_tokens=2；**关键模板工作：稠密站点的行组主序 token 内循环**（每 4 权重行组流式读一次、dot 两个 token 行——现有 decode 站点是 token 外循环，直接复用会 2× 稠密带宽）；MoE 16 slot（每 worker 2 专家，slot 语义天然成立）。数值门：row0 logits 与 m=1 逐位一致（P3）。**Gate：m=2 launch ≤ ~115ms（稠密真摊薄；若 ≥ 130ms 整个经济模型崩塌）**。
3. **mtp 草稿程序 + provider 桥接（Stage 2，1–2 周）**：importer 建 mtp 程序（输入 token+h_nextn，状态 = MTP ctx 的 attention/idx cell，输出 logits+残差）；provider 学习 MTP 图形状（新 pattern：eh_proj 开头，无 PLE）+ 其状态放置。数值 oracle：llama.cpp CPU 原生 MTP ctx（现成，可作逐位参照）。驱动工具（新 tools/ 二进制）实现投机循环 + 回滚。
4. **融合形态 B（Stage 3，可选 +1 周）**：provider 端"代理"行为——收到主干 m=2 调用时主动跑融合程序（trunk+MTP+3 行 logits），紧随的 MTP ctx 调用从缓存应答。侵入性最高的 provider 改动，只在 p ∈ [0.73, 0.875] 且形态 A 不达标时才必要。

## 4. 风险表（按杀伤力排序）

| 风险 | 杀伤力 | 对策/检查点 |
|---|---|---|
| p 在随机 token bench 上 < 0.72 | 全线无收益 | Stage 0 先测，1–2 天止损 |
| m=2 稠密不摊薄（模板改造成本超预期或 perf 不达） | 形态 A/B 全灭 | Stage 1 单独门（launch ≤115ms），在投入 provider 工作前验证 |
| GDN recurrent 回滚不可用/代价大 | miss 路径变贵 | Stage 0 附带验证 rs_replay；最坏情形 driver 快照 2.5MB/步（30 层 recurrent 状态）也够用 |
| MTP 图识别 + 状态桥接工作量超预期 | 进度 | 有主干图桥接的完整先例（P1 协议照搬）；oracle 是 llama.cpp 原生 MTP |
| 口径变化 | 结论争议 | 15 tok/s 将出自自建驱动工具而非 llama-bench（库未改，但测量边界不同）；文章口径 13.91 是单 token——需在报告里明示 |

## 5. 备选路线（若 Stage 0 失败）

- **自然文本口径 + n-gram 草稿**：host 侧 PLE 哈希现成、零新图；p(自然文本) 若 ≥ 0.7，(1+p)/0.113 ≈ 15+（真实服务吞吐口径）。Stage 0 工具顺路就能测出 p_ngram。
- **胶水微优化收官**：compute-bound 桶上限 1–3ms，13.8→14.0 收官，MTP 立项下期。

## 6. 建议

启动 Stage 0（p 测量 + 回滚验证）：成本 1–2 天，不动 FlagMega，产出直接决定是否投入后续 ~3 周工程。p 的三个读数（bench 随机 token / 自然文本 MTP / 自然文本 n-gram）分别对应三条路线的 go/no-go。
