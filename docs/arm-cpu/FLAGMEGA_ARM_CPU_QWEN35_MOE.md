# FlagMega ARM CPU 推理：Qwen3.5-35B-A3B（MoE）方案

日期：2026-11-30（所有数据均为本日在 O6N 板上实测）
硬件：Radxa Orion O6N（IP 172.16.15.27，12 逻辑 CPU），与 1.7B 线相同（`taskset -c 0,1,6-11` 8 个 A720 大核，governor ondemand）
模型：Qwen3.5-35B-A3B Q4_0 GGUF（20,836,243,264 字节 ≈ 19.4 GiB）
执行策略：`cpu-worker/v1`，worker=8，int8 激活

本文是 35B MoE 线的权威记录。基线方法学（1.7B dense Qwen3-1.7B，34 tok/s，反超 llama.cpp 8%）见 `FLAGMEGA_ARM_CPU_IMPLEMENTATION.md`（下称"基线文档"）：其执行链路（§4.1）、组件清单（§4.2）、算子融合框架（§4.3）、性能证据标准（§3.3）对本线全部适用，不重复。本线在其上叠加：MoE 导入、GDN 线性注意力上板、新融合算子 `nn.quantized_moe_decode` 与站点画像基础设施。

## 1. 当前结论

**FlagMega 全链路已扩展到 MoE + GDN 混合架构并闭环：GGUF → IR（新融合算子）→ C++ codegen → 单 DSO Artifact（rdata 19 GiB）→ runtime，生成质量门禁通过。两大内核专项落地：多行交错内核（§5.5.1，routed_experts 41.1 → 27.75 ms/token，-32%）+ GDN recurrent NEON 全量重写（§5.6，16.01 → 5.26 ms/token，3.0×，token 流与旧 artifact 完全一致），整链当前最优 **13.98 ± 0.13 tok/s**（对 static 基线 10.49–10.87 提速 ~+29%）。带宽诊断显示 routed C/D 与 lm_head 已贴 DRAM 墙（§5.5.1），dense 逐行内核的 dot_rows 推广实测无收益已回退（§5.5.2）；对 llama.cpp 14.36 差距收窄到 ~2.9%（追赶历程 31–37% → 10.7% → 2.9%），剩余主攻 lm_head 与 GDN in_proj。**

- 正确性口径（计划批准的决策）：35B 无 BF16 参照（板 30 GiB / Mac 16 GB 均放不下 ~70 GB BF16），以量化 checkpoint 为唯一 ground truth，生成质量 + 参照链路逐 token 对拍为门禁。
- llama.cpp 基线已建立（§5.4）：板上最新版（aa631e0，含 `qwen35moe.cpp`）tg20 **14.36 ± 0.02 t/s**（8 线程同核同 GGUF）——我们当前 13.98 t/s **落后 ~2.9%**（追赶历程：~31–37% → 多行内核后 ~10.7% → GDN 重写后 ~2.9%），该数字是实际追赶目标；预装 cix 版（bld 5929）不支持 `qwen3_5_moe` 不可用。
- 环境退化已定论（§5.3）：多个 19 GiB artifact 的 rdata 超出内存，切换 artifact 触发页缓存互逐，冷 artifact 的 decode 直接从盘补页（major fault ~19 万次/轮，吞吐 3.8–3.9 tok/s）；退出互踩（预热后）仍受 kswapd 持续回收压制。所有 A/B 必须同窗口交替且逐轮采集 `pgmajfault`，冷轮数据一律作废（§5.5.2 的对照轮亦受此干扰，已用 fault 分层过滤）。

## 2. 模型与检查点事实

### 2.1 架构（GGUF 元数据逐项核实）

| 项 | 值 | 来源 |
|---|---|---|
| model_type | `qwen3_5_moe` | GGUF arch |
| 块数 | 41（40 主干 + 1 MTP/nextn，`nextn_predict_layers=1`），全部并入 decode 调用图 | GGUF KV |
| 层构成 | 30 GDN 线性注意力层 + 10 全注意力层，`full_attention_interval=4` | GGUF KV |
| GDN 几何 | key 16 heads × 128，value 32 heads × 128（V 为 K 的 2 倍，tiled 布局），由 `blk.0.attn_qkv` 8192 行推导核实 | 形状推导 |
| 全注意力 | head_dim 256，rope.dimension_count 64 | GGUF KV |
| MoE | expert_count 256，top-8（`expert_used_count=8`），moe_inter 512，shared expert 512（sigmoid 门控），norm-top-k 路由 | GGUF KV |
| hidden_size | 2048；norm 为 Gemma 式 (1+w)，GGUF load 时 -1 | GGUF KV + 契约 |

量化分布（`w35b-a3b-prof/import.json` 的 encodings 计数，按去重函数统计）：**Q4_0 ×24（dense matmul 主体）、Q8_0 ×27（GDN 门控/小投影类）、Q5_0 ×8、Q6_K ×7（lm_head 等）、MoE 混合 `moe:Q4_0` ×8 与 `moe:Q4_0/Q4_1` ×3（部分层 down 投影为 Q4_1）**。GGUF 原始量化字节直读进 rdata（19 GiB），运行时按算子权重编码选内核——与基线文档 §2.2 同一哲学。

### 2.2 GGUF 数值契约（MoE/GDN 特有部分）

| 契约 | 内容 | 位置 |
|---|---|---|
| A_log 反变换 | GGUF 存 `-exp(HF_A_log)`（转换脚本约定），loader 反变换 `log(-x)` 后 evaluator 再 `-exp()`；runtime 侧直接乘 | `checkpoint.py:715-721`（1.7B 线已有） |
| norm -1 | Gemma (1+w) → loader 减 1（`linear_attn.norm` 除外） | `checkpoint.py:723-726` |
| **V-head tiling** | GGUF 的 qkv-v/z/b/a/A_log/dt/conv1d/out_proj 权重按 value-head tiling 重排存储；运行时 V head t 映射 K head `t%16`；IR 元数据 `value_head_order="tiled"`，两个消费端（evaluator `repeat()`、cpp 模板 `% key_heads`）一致 | `checkpoint.py:943`；`gdn_recurrent_core.py:200-266` |
| 其余 | dt_bias 直传；beta=sigmoid；q/k L2 clamp（`build_gdn_l2_norm`）；`ssm_norm` 形状 `{head_v_dim}`=128 跨 head 广播 | importer |
| `gdn_convolution` | 无 head-order 敏感逻辑 | 核实记录 |

V-head tiling 是本线唯一的生成质量 bug 来源：缺省 `grouped` 时 16 个 K head 与 32 个 V head 错位重复（每 K head 重复而非 tiled 展开），修复后 20 步生成与参照逐 token 一致。其余环节（norm/A_log/dt/qk-norm/ssm_norm/MoE 路由/全注意力）逐项核实自洽，未发现第二个 bug。

## 3. 实现变更清单（相对 1.7B 基线）

### 3.1 导入层 `importer/`

| 变更 | 位置 |
|---|---|
| `_build_config`：expert_count / experts_used / moe_intermediate_size / shared_expert_intermediate_size，model_type → `qwen3_5_moe`；GDN 几何从 `attn_qkv` 行数推导；`layers -= nextn_predict_layers` | `importer/checkpoint.py` |
| `_build_aliases`：MoE tail 映射（`ffn_gate_inp` router、`ffn_{gate,up,down}_exps` 3D 专家张量、`ffn_*_shexp` shared） | `importer/checkpoint.py` |
| `value_head_order: "tiled"` 写入 GGUF 元数据（§2.2 修复点） | `importer/checkpoint.py:943` |
| MoE/GDN dataflow 构建、量化分流（GGUF 放行，`weight_at` 按 quant_type 走 storage_type，expert 线性带 weight_encoding） | `importer/qwen3_5_moe/{config,gguf,importer,decoder}.py` |

专家权重以 **3D 单节点 + rdata_group** 进入 IR（沿用 qwen3.py 机制），模板内按 expert stride 索引——避免 41 层 × 256 专家拆成上万 weight 节点撑爆编译。

### 3.2 新融合算子 `nn.quantized_moe_decode`（`ir/ops/nn/quantized_moe_decode.py`）

单算子完成 decode-1 MoE FFN 全部计算：

```text
router logits → softmax → top-8 → norm-top-k 重归一
→ 8 个选中专家的 fused gate/up GEMV（Q4 激活量化一次，两行各一次点积）
→ SiLU(gate)·up → down GEMV → 加权求和（norm-top-k 权重）
→ shared expert（sigmoid 门控 dense GLU，复用量化 gemv 路径）
```

选择理由：绕开 `SparseExpertsGateUp` schema 的 BF16/FP8 强制（Q4 packed uint8 不适配）与 SBP 候选枚举；decode-1 语义单一，符合 CPU 线"融合内核"哲学（对标 `gather_reduce_qkv_rope_with_cache`）。evaluate/numerics 路由按现有 `ir/ops/nn/` 注册模式接入。

### 3.3 C++ 模板 `codegen/cpp/templates/kernels/quantized_moe_decode/`

- `gemv.cpp.jinja`（generic 平台）：strided_loop + `cta_sync` 四阶段。
- `platforms/cpu_worker/gemv.cpp.jinja`（实际渲染的版本，2026-11-30 静态化重构后）：
  - Phase A：router logits，每专家一行，NEON `vfmaq_f32` 向量化（`FTT_QUANTIZED_NEON`），`static_loop`（`schedule(static)` 均分——原 dynamic chunk=8 已废弃）；
  - Phase B：thread-0 串行 softmax + top-8 + norm-top-k（256 项单线程，O(E·k) 插入排序，等概率保最小下标）；
  - Phase C：`prepare<q4_0>` 激活量化一次 + `static_loop` 每 worker 恰好一个选中专家的 512 行 gate/up 双 dot（连续 589 KB×2 流，原 dynamic 已废弃）；
  - Phase D：slot 并行——`strided_loop` 每 worker 认领一个 slot（选中专家），整条 590 KB down 权重连续流 + 2 KB 激活行驻 L1，写 `static float ftt_moe_partial[top_k][hidden]`（64 KB），`team_barrier` 后归并 8 行 partial 到结果（原 hidden 行并行形式已废弃）。
- 分相计时：`FTT_MOE_PHASE_MARK(i)` 宏（thread-0，`std::chrono::steady_clock`），5 相 = A_router / B_topk / C_gate_up / D_down / D_merge，每相 span 含其尾部 `team_barrier` 等待。
- 跨 worker 交接面：函数级 `static` 数组（logits/scores/slots/activated/partial）——decode 流被 launch mutex 串行化，函数级 static 是安全的交接面（模板内注释注明依据）。
- GDN 模板首次上板：`gdn_recurrent/persistent.cpp.jinja` 增加 Q4_0 分支（pitch=(dim//32)×18，`dot<q4_0>`，原先掉进 BF16 dense 分支）；`gdn_convolution` 模板同批验证。

### 3.4 站点画像基础设施（`templates/entrypoints/cpu_worker_call_graph.cpp.jinja` + `ftt/include/ftt/phase_profile.h`）

- `FTT_CPU_SITE_PROFILE=1` 环境变量门控；thread-0 对每个 kernel_call/function_call 事件计时（span 含 join barrier，即事件墙钟），按符号分桶累加 `static double ftt_site_seconds[]`。
- 分相注册表（`phase_profile.h`，新建）：`Series{symbol, phase_names, seconds[], phase_count}` 无锁 CAS 前插注册；`enabled()` 复用 `FTT_CPU_SITE_PROFILE`；MoE 内核经 static initializer 注册。
- `extern "C" flagmega_cpu_site_profile_dump()` 输出每站点 ms/占比/total，随后遍历注册表输出 `[ftt-phase]` 行（每相累计 ms）；Python 侧经 `runtime._cpp_library()._library`（ctypes CDLL）调用。
- 校准事实：函数级/kernel 级站点总量 ≈ 全部 launch（含 5 个 prompt token）墙钟（如 static 暖跑 4412 ms ≈ 24 launch 墙钟），对比吞吐时注意 `tokens_per_second` 只统计 19 个 decode token 而站点累计含 24 launch；kernel 级跨轮波动 ±17%（barrier 等待归因抖动），跨轮对比只用函数级 + 墙钟 + 分相。画像计时本身在事件外，关闭时零开销。

## 4. 数值正确性（2026-11-30）

- 链路对拍：TorchEvaluator（PackedResolver 直读量化字节）作参照探针，5 步全对（step4 top1 " Paris"，logit 18.14）。
- runtime 20 步生成与参照逐 token 一致，文本连贯；反序核绑两轮逐位相同（确定性检查）。
- runtime MoE 驱动（`q4real.py run_moe_generation`）：走裸 call-graph ABI（该入口无便捷 adapter），state 张量按 entry 签名物化；paged-attention 控制张量遵循 per-step 契约（seq_lens 含当前 token、slot_mapping 指名槽位）；GDN 卷积/递推状态在内核内原地更新。
- 唯一修复点即 §2.2 V-head tiling；无其他改动影响数值。
- MoE 内核 team 单测（2026-11-30 晚，随静态化重构新增）：`test_cpu_worker_moe_gemv_team_matches_scalar_reference`（Q4_0/Q4_1 参数化）——渲染 cpu_worker 模板，4 线程 OpenMP team 执行（`FTT_ARCH_CPU` + `-std=c++20`，`team_barrier`/`std::atomic_ref` 需要），numpy 标量 oracle 逐专家对拍（softmax→稳定 top-k 保最小下标→silu→加权 down）；rtol=3e-4 容差依据：kernel 与 numpy 的 fp32 乘积均精确、仅求和顺序不同，对照 fp64 双方各差 ~1e-3（silu + 加权折叠放大消去误差）。板上 Q4_0/Q4_1 双通过。

## 5. 实测数据（2026-11-30，安静板，governor=ondemand，`taskset 0,1,6-11`）

### 5.1 吞吐

历史构建（供参照；其绝对值受 §5.3 页缓存状态影响）：

| Artifact | 变更 | decode |
|---|---|---|
| `w35b-a3b-prof`（chunk=1 + 画像模板） | 旧基线 | 9.37–9.42 tok/s（3 轮独立进程，~106 ms/token；当时页缓存无竞争） |
| `w35b-a3b-moe2`（chunk=64/32/8 + 画像模板） | Phase A/C/D dynamic_loop chunk 加大 | 单窗口最高 11.24；站点级确认缺失，**未定论**（已被 static 取代） |
| `w35b-a3b-cw`（chunk=1，无画像模板） | 重建基线 | 9.3–9.4 |

**static 交替 A/B（2026-11-30 晚，正式同窗口，prof → static → static → prof，每轮 `pgmajfault` 前后差值同步采集）**：

| 轮次 | Artifact | decode | pgmajfault 增量 | 状态 |
|---|---|---:|---:|---|
| A1 | prof | 3.90 | +189,731 | 冷（被 static 挤出页缓存，从盘补页） |
| B1 | **static** | **10.71** | +2,652 | 暖 |
| B2 | **static** | **10.49** | +6,179 | 暖 |
| A2 | prof | 3.81 | +105,425 | 冷 |
| P1 | prof（背靠背预热第 1 轮） | 6.76 | +1,250 | 转暖（kswapd 扫描 +3.1M） |
| P2 | prof（背靠背预热第 2 轮） | **8.18** | +3,514 | 暖（kswapd 仍扫描 +2.2M） |

- **同 session 暖跑对照**：static 10.49–10.71 vs prof 8.18 → **+28–31%**；对照 prof 历史最佳 9.42 → +13.7%。
- static 独立进程重复性：10.49 / 10.71 / 10.87（三轮）±2%，生成文本与 prof 逐 token 一致（` Paris.
The capital of France is …`）。
- 跨轮结论：调度静态化（Phase A/C）+ Phase D slot 并行的收益为正且稳定；prof 的冷轮 3.8–3.9 tok/s 全部由页缓存缺失解释（§5.3），不构成反证。

**costream 交替 A/B（2026-11-30 晚更深窗口，costream 预热 → static → costream → costream → static）**：

| 轮次 | Artifact | decode | pgmajfault 增量 | 状态 |
|---|---|---:|---:|---|
| W | costream（背靠背预热） | 7.71 | — | 未达暖 |
| S1 | static | 5.57 | +6,770 | 被 costream 挤出后未回暖 |
| C1 | costream | 7.56 | +3,249 | 未达暖 |
| C2 | **costream** | **10.27** | +103,041 | 转暖（运行中仍在补页） |
| S2 | static | 8.12 | +123,815 | 未回暖 |

该窗口整体比 20:15–20:20 窗口显著更差（整晚 pgmajfault 1.93M → 2.52M，90 分钟 +59 万 ≈ 2.3 GB 换页；多轮运行中 fault 达 10 万级，此前暖轮 <7K），吞吐绝对值不可用于形态间对照。可信信号只有 C2 的分相数据（D/C 比逐层一致，未受随机盘扰污染，见 §5.2b）。

Artifact 加载 20.9 s（19 GiB rdata，只读 mmap + 分块 SHA-256）；构建端到端分钟量级（compile ~22 s + artifact ~140 s）。内存：rdata 19 GiB 常驻 mmap，板 30 GiB 贴边运行（swap 占用 646 MB）。

### 5.2 每 token 成本分解（`w35b-a3b-prof`，24 launch 函数级站点，总 2583 ms = 107.6 ms/token，与墙钟一致）

| 站点类 | ms/token | 占比 | 备注 |
|---|---:|---:|---|
| routed_experts（41 层 MoE FFN） | **53.8** | 50% | ~570 MB 专家权重流 → **10.8 GB/s**；同板 dense matmul 35–40 GB/s |
| GDN 投影（in_proj_qkv / in_proj_z / out_proj） | 17.6 | 16% | 满带宽 |
| gdn_recurrent | 14.7 | 14% | 30 层，~0.5 ms/层·次 |
| lm_head + greedy_sample | 11.3 | 10% | Q6_K |
| shared expert | 9.2 | 9% | sigmoid 门控 GLU |
| 全注意力（10 层） | 3.3 | 3% | |
| norm | 2.8 | 3% | |
| gdn_convolution | 1.9 | 2% | |
| 其他（embedding/残差/组合） | 4.0 | 4% | |

理论锚：每 token 权重流量约 1.3–1.7 GB（站点反推 + GGUF 元数据估算）÷ 40 GB/s ≈ **33–42 ms/token（24–30 tok/s）**；计划阶段的粗估锚 24–26 tok/s 同口径。当前 93–95 ms/token 距锚 2.3–3.0 倍，缺口集中在 routed_experts 的带宽利用率（3.8 GB/s vs dense 35–40 GB/s）。

### 5.2b static 暖跑分相分解（`w35b-a3b-static` B2 轮，24 launch，[ftt-phase] 求和）

routed_experts 11 处调用合计 986 ms（41.1 ms/token，旧基线 53.8 → **-24%**；同窗口 prof P2 为 58.2）：

| 相 | ms/token | 有效带宽 | 备注 |
|---|---:|---|---|
| A_router | 2.2 | — | router GEMV（256×2048 Q4_0，每层 295 KB），含 barrier |
| B_topk | 0.4 | — | thread-0 softmax+top-8，其余线程 barrier 等待 |
| C_gate_up | 16.8 | 6.2 GB/s | 8 worker × 1.18 MB（选中专家 gate+up 各 589 KB 连续流） |
| D_down | 21.8 | **2.4 GB/s** | slot 并行：8 worker × 590 KB down 流 + 2 KB 激活行驻 L1 |
| D_merge | 0.3 | — | 8×2048 partial 归并 |

要点：

1. **Phase D 每字节带宽只有 Phase C 的 40%**（2.4 vs 6.2 GB/s）。slot 并行把每线程的流从"隐维碎片"换成"整专家连续流"，但 8 条流散布在该层 440 MB 专家空间的不同 590 KB 区域且逐 token 换址。
2. C/D 每线程 0.3–0.8 GB/s，远低于单核流式微基准，同层方差 7 倍（linear_3 3.6 ms/launch vs attention_1 0.5）——与每 token 选中专家集合的分散度一致，指向散射流的 DRAM/预取行为而非调度（dynamic 锁争用嫌疑经本轮 A/B 排除：静态化收益 +28% 但远未触及带宽模型）。
3. 逐层 phase 数据完整落盘于 `/tmp/ab-B1.log`、`/tmp/ab-B2.log`（板上）。

**costream（全队按专家轮转协同流）分相（`w35b-a3b-costream` C2 轮，24 launch 求和，§5.1 深退化窗口）**：

| 相 | costream ms/token | static 同口径 | costream 带宽 |
|---|---:|---:|---|
| A_router | 2.24 | 2.2 | — |
| B_topk | 0.53 | 0.4 | —（linear_0 含 8.3 ms 首层离群） |
| C_gate_up | 13.30 | 16.8 | 7.8 GB/s |
| D_down | **21.49** | 21.8 | **2.4 GB/s（不变）** |
| D_merge | 0.22 | 0.3 | — |
| 合计 | 37.78 | 41.5 | — |

结论：

1. **协同流对 D_down 无效**：21.8 → 21.5 ms/token，聚合带宽 2.4 GB/s 完全不变。"散射流破坏预取/DRAM 行局部性"假设被证伪——全队同流一个专家的相邻分片（每 worker 每 slot 74 KB 连续、整队拼成 590 KB 单流）没有改变任何东西。逐层 D_down/C_gate_up 比值 1.52–1.79 高度一致（除首层 linear_0 2.0），说明是结构性行为而非随机磁盘扰动。
2. C 带宽 6.2 → 7.8 GB/s（C 代码未变）→ 窗口间方差 ±25%；相对比值 D 带宽 = 0.31×C（static 为 0.385×C）——协同流相对还略差（噪声内），两形态等同。
3. **真瓶颈是每行 dot 的路径开销，不是流形状**：D 的 dot 传入 raw float 激活，走 `quantized_ops.h:335` 的 fp32 NEON 拆包路径（每 worker 每 token 每层 2048 行 × 512 元素）；C 是 prepare 一次走 `:855` 的 int8 SDOT 路径（512 行 × 2048 元素）。每元素成本 C 1.15 ns vs D 1.86 ns——若 D 达到 C 的效率，D 21.5 → ~7 ms/token，routed_experts 41.1 → ~27，整链 ~12 tok/s。
4. 下轮候选更新：**(a) Phase D 每 slot 对激活 `prepare` 一次 + prepared dot（镜像 C，模板两行改动）**；(b) GDN recurrent / lm_head；(c) rdata 专家交错布局（后备）。costream 形态保留在模板中（两形态实测等同，代码更简单，且 (a) 与形态无关）。

### 5.3 环境退化（**已定论**，2026-11-30 晚）

机制：**多 artifact rdata 的页缓存互逐**。板 30 GiB 内存上同时存在 5 个 artifact × 19 GiB rdata + 19.4 GiB GGUF（≈114 GiB 远超内存），任何一次构建/运行都会把其他 artifact 的文件页挤出 page cache；之后切换回某 artifact 时，decode 触到的页从盘上重新读入（major fault），吞吐塌陷。

证据（同窗口交替 A/B，§5.1 表）：

- prof 冷轮（A1/A2）：3.90/3.81 tok/s，单轮 pgmajfault +189,731/+105,425（≈766/430 MB 从盘读入）。
- static 暖轮（B1/B2）：10.71/10.49，major fault 仅 +2.6K/+6.2K。
- prof 背靠背预热（P1/P2）：6.76 → 8.18，major fault 归零量级（+1.2K/+3.5K）但 kswapd 每轮仍扫描 2.2–3.1M 页——常驻回收压力使同 session 基线只能到 8.18（历史 9.42 是页缓存无竞争时期的值）。
- 早前"9.4 → 3.19–6.14 连跑退化"现象同一机制：当时多个 artifact 已存在，连续跑批触发回收；"休息后恢复"即回收完成后页面重新补齐。PSI 在该内核不可用（/proc/pressure/memory 不存在），vmstat 计数为准。
- 1.7B 不受影响的原因：其 rdata 仅 ~1 GiB，任何回收窗口都能保住常驻。

纪律更新：性能对比仍须同窗口交替 A/B，且**每轮必须同步采集 `pgmajfault` 增量**（`grep '^pgmajfault' /proc/vmstat`）；冷轮数据可用于解释退化机制，但不得进入吞吐对比；严格对照须背靠背预热后各测两轮。

### 5.4 llama.cpp 基线（2026-11-30 晚，同板同核同 GGUF，首个外部基线）

板上最新版 llama.cpp（源码 `~/llama.cpp-src`，commit aa631e0 2026-11-30，`cmake -DCMAKE_BUILD_TYPE=Release` 默认配置；预装 cix 版 bld 5929 不支持 `qwen3_5_moe`，该源码版含 `src/models/qwen35moe.cpp` 可直接加载本 GGUF）：

| 测试 | 结果 | 口径 |
|---|---|---|
| **tg20（token 生成）** | **14.36 ± 0.02 t/s**（69.6 ms/token） | 8 线程，`taskset 0,1,6-11`，2 遍 |
| pp128（批量 prefill） | 30.67 ± 0.90 t/s | 同上；我们无批量 prefill 对应物，口径不可直接比 |

- **对照 FlagMega static 暖跑 10.49–10.87 t/s（92–95 ms/token）：llama.cpp 快 ~31–37%。** 该基线同时证明这块板 Q4_0 MoE decode 的可达水平至少 14.4 t/s，取代"理论锚 24–30 tok/s"成为实际追赶目标；差距方向与 §5.2b 定位一致（routed_experts 每行 dot 路径 + GDN/lm_head 未达其效率）。
- llama-bench 数字可信的机制：tg20 之前先跑 pp128（128 token 的单次 forward 触达全部专家页，等于把 19.4 GiB 全量拉进页缓存），随后两遍 tg 同进程紧接完成——躲开了 §5.3 的互逐窗口；±0.02 的方差佐证两遍都是暖跑。
- llama-cli 单进程跑在当前互逐窗口不可用：每轮启动即 +70–78 万 major fault（~3 GB 从盘补页），实测 Generation 3.3 t/s（T2 轮）——llama.cpp 单跑速率一律以 llama-bench 为准。
- 口径差备注：llama-cli 默认套 chat template（输出带 `[Start thinking]` 思考链），我们走 raw completion，生成文本不可逐 token 对拍；速率对照不受影响。
- 复现：`taskset -c 0,1,6-11 ~/llama.cpp-src/build/bin/llama-bench -m $GGUF -p 0,128 -n 20 -t 8 -r 2`

### 5.5 多行交错内核（dot_rows）落地：routed -32%、整链 +20%；dense 推广（S2a）证伪（2026-12-01）

#### 5.5.1 Stage 1：quantized_moe_decode 三相多行化（`w35b-a3b-rows`，已采纳）

改动（`quantized_ops.h` + `quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja` + renderer 校验）：

- `dot_rows<Format, R=4>`：同一 prepared 激活对 4 行权重交错点积；每行块序与双 fp32 向量累加器形态与逐行 `dot()` 完全一致 → **每行位级一致**。SDOT/widen 运行时分派，q4_0/q4_1 走 NEON 多行（每步 2 块 × 4 行 = 8 条独立链），其余编码内部自动逐行回退。
- `dot_rows_f32<R=4>`：router fp32 权重 × 4 行，激活 16 元素一次加载复用。
- A 相：router（fp32）→ `dot_rows_f32`；C 相：gate/up 各一次 `dot_rows`（4 行共享一次激活加载）；D 相：每 slot 先对激活 `prepare` 一次（每 worker 冗余，µs 级），再 `dot_rows`——即 §6 旧候选 (a) 的实现。B 相与 barrier/merge 结构不变。
- renderer 对 experts/hidden/intermediate 加 %4 校验（不满足则 codegen 报错）。

实测（§5.3 fault 纪律，同窗口暖跑）：

| 指标 | static（前） | rows（后） |
|---|---|---|
| 整链吞吐 | 10.49–10.87 t/s | **12.83 t/s（+20%）** |
| routed_experts | 41.1 ms/token | **27.75（-32%）** |
| 其中 D_down | 21.5 | 8.6（**-60%**） |
| 其中 C_gate_up | ~15.9 | 15.9（带宽受限持平，见下） |
| 生成质量 | 连贯 | 连贯（20 步重复模式同旧形态） |

带宽诊断（本轮关键转折）：对 C/D 相、router、lm_head 做流量核算，aggregate 带宽 **C 24.3 / D 22.6 / router 31 / lm_head 31 GB/s**——全部贴上这块板的 DRAM 墙（实测 ~21–31 GB/s）；单线程微基准 dot 与 dot_rows 在 cache 驻留下均 ~8.5 GB/s → **内核微架构已不是瓶颈，C/D 相是带宽墙**。每 token MoE 权重流 582 MB（41 层 × (C 9.44 + D 4.72 MB)）、lm_head Q6_K 417 MB、整链 ~1.3 GB/token。routed 41.1 → 27.75 中可再回收空间极小，原 Stage 2（packed 布局重排）预期收益作废。

35B 站点分桶（rows，ms/token）：routed 27.75（A 2.73 / B 0.24 / C 15.9 / D 8.6 / merge 0.29）、GDN recurrent 16.01、lm_head 13.28、GDN in_proj 13.20、attention 其它 8.28、GDN out_proj 6.52。对照 llama.cpp 14.36 → 我们 12.83，差距从 ~31–37% 收窄到 **~10.7%**。

#### 5.5.2 S2a：dot_rows 推广到 dense 逐行内核（`w35b-a3b-rows2`，已回退）

思路：把同一机制推广到 `block_fp8`（in_proj_qkv/in_proj_z/attention o 投影等逐行 GEMV）与 `matmul_glu`（shared_gate_up）的 cpu_worker 模板——4 行组 + 组掩码收集 + 组基行偏移（`local_n_offsets` shadow 组基行号代入行偏移表达式）+ 按掩码位写回；renderer 仅对 Q4_0/Q4_1 且 N%4==0 启用 `row_groups`。本地 22 用例（含 N=4 掩码组形态）+ 板端 22 用例全过，生成形态验证无误。

**实测零收益/净负面，已全部回退。** 同窗口 profile 对照（rows 12.74 / rows2 12.39 t/s，fault +879/+1536）：

| 站点（编码） | rows | rows2 | 备注 |
|---|---|---|---|
| in_proj_qkv（Q4_0，组形态生效） | 8.62 | 9.25（+7%） | 净负面 |
| in_proj_z（Q4_0，生效） | 4.63 | 4.80（+4%） | 净负面 |
| attention_output（Q4_0，生效） | 1.43 | 1.60（+12%） | 净负面 |
| out_proj（Q4_0+**Q8_0** 混合，仅 Q4_0 部分生效） | 6.54 | 6.60（+1%） | ≈对照组 |
| out_proj 之外的 Q8_0/Q5_0/Q6_K（k/v/shared/down/logits） | — | — | 组形态未启用，纯对照组 +1–3% |

两条结论：

1. **多行交错对 dense GEMV 站点无收益**——MoE C/D 相 -32%/-60% 的收益机制（每行 2 块 in flight → 8 条链）在 dense 站点不成立，说明这些站点的瓶颈不是每行 dot 依赖链（可能是 OMP 任务粒度、DRAM row-buffer 行为或算术吞吐，未继续深挖）。in_proj_qkv 组形态零收益本身就是反证。
2. **编码分布比预设不同**：out_proj 主投影 / k / v / shared_gate_up / shared_down / logits 是 **Q8_0/Q5_0/Q6_K**，Q4_0 只占 in_proj_qkv/z、attention o 投影等。若未来重试 dense 多行，方向应是 Q8_0 多行内核（无 nibble 拆包、更简单），但预期收益需先单独微基准验证。

回退范围：两个模板（block_fp8 / matmul_glu）、renderer `row_groups` 字段、测试字段全部恢复 HEAD；`quantized_ops.h` 的 `dot_rows` 保留（MoE 在用）。板端已同步回退；`w35b-a3b-rows2` artifact 保留在板上但作废。

### 5.6 GDN recurrent 全量重写（NEON 内核）：16.01 → 5.3 ms/token（3.0×），整链 13.98 t/s（2026-12-01）

改动（`ftt/include/ftt/gdn_ops.h` 新建 + `gdn_recurrent/platforms/cpu_worker/persistent.cpp.jinja` 全量重写 + 测试）：

- **瓶颈诊断**（重写前板上微基准 + 代码走读，三重证据）：(a) core 相三段循环在 `-ffp-contract=off` + `NO_UNROLL` 下是标量延迟链（load→依赖→FMA 串行），微基准实测标量 8.68 vs NEON 原语 2.11 ms/token（全家桶：widen/RNE 窄化/sum_squares/dot/update）；(b) q/k RMSNorm 每个 value 元素重算全头平方和（32 value_heads × 128 = 4096 元素 × 256× 冗余）；(c) norm 相每个输出元素再读全头 128 求 square_sum（128× 冗余）。
- **`gdn_ops.h`**：`ftt::gdn` 命名空间，NEON 原语 `widen4`（bf16 `vshll` widen / float 直载）、`store4`（bf16 RNE：`bits + 0x7fff + (bits>>16 & 1)` 的 `vaddq_u32+vshrn` 整数加精确复刻 host `to_bfloat16`）、`bf16_roundtrip`、`sum_squares`（4 链 + 标量尾）、`recalled_dot`/`update_core`（模板参数 `RoundKey`/`RoundQuery`）、`dot`（8 lane 双链 + pairwise fold `(l0+l1)+(l2+l3)` 匹配 `vaddvq`）。乘加全部 `vmulq+vaddq` 分开舍入（**不用 vfma**，匹配 `-ffp-contract=off`）；`#else` 标量回退逐元素模拟同序 4 链 → `FTT_GDN_SCALAR_ONLY` 构建可位级对拍。q/k 归一化的除法→倒数预乘（`1.0f/norm`）与求和序变化是声明的数值预算，由 bf16 state store 吸收。
- **persistent.cpp.jinja 重写**：core 相三段循环全部 NEON 化 + q/k 范数移入 per-head gate 块预计算（每 head 一次，256× 消重）+ b/a 投影改 `gdn::dot`；norm 相 square_sum 改 cached per-head（`head != cached_norm_head` 才重算）+ inverse_rms 一次 rsqrt。新增 phase 标记 `gdn_core`（barrier 后）/`gdn_norm`（函数尾），`FTT_GDN_PHASE_MARK` 移植 gemv 模式。
- **测试**（`test_native_quantized_kernels.py` 新增 6 用例）：kd=11/vd=10/pdim=18 小几何覆盖 NEON 尾；标量 oracle 参照对拍（rtol 1e-2，scratch dtype × 2）；NEON vs `FTT_GDN_SCALAR_ONLY` 构建 3 token state 演化 `array_equal` 位一致（scratch × round_qk 4 参数化，板端真 NEON 硬件 6 用例全过）。

实测（§5.3 fault 纪律，同窗口；干扰轮以 fault/wall/cores_active 剔除）：

| 指标 | rows（前） | gdn（后） |
|---|---|---|
| 整链吞吐 | 12.41 t/s（本轮对照；历史 12.83） | **13.98 ± 0.13（4 干净轮 14.16/13.78/13.96/14.01；同窗口 +12.7%，对历史基线 +8.9%）** |
| GDN recurrent（6 层 site 求和/24 launch） | 16.01 ms/token | **5.26（3.0×）** |
| 分相（worker-0 wall） | — | gdn_core 4.63 / gdn_norm 0.18 ms/token（norm 相仅 3.6%） |
| 生成质量 | 连贯 | 连贯，**token 流与 rows 完全一致**（NEON 数值预算未引发分歧） |

微基准预测 NEON 8.68 ms/token，实测 5.26 优于预测——微基准未含范数预计算与 cached norm 的完整收益。整链 78 ms/token 中 GDN 贡献 -10.7 ms，与吞吐增幅吻合。距 llama.cpp 14.36 还差 ~0.4 t/s（+2.9%）；下一目标站点为 lm_head（13.28，Q6_K 已贴墙）与 GDN in_proj（13.20，瓶颈未诊断）。

## 6. 已知问题与剩余工作

1. ~~routed_experts~~：**已完成**（§5.5.1：多行交错内核 + D 相 prepare-once，41.1 → 27.75 ms/token，C/D 相已贴 DRAM 墙，无廉价剩余空间）。
2. ~~GDN recurrent~~：**已完成**（§5.6：NEON 全量重写，16.01 → 5.26 ms/token 3.0×，整链 13.98 ± 0.13 t/s）。剩余主攻：**lm_head（13.28 ms/token，Q6_K 31 GB/s 已贴 DRAM 墙——只能降流量或换形态）**、GDN in_proj（13.20，Q4_0 组形态已试无收益 §5.5.2——需先诊断真实瓶颈再动手）、attention 其它（8.28）。距 llama.cpp 14.36 差 ~0.4 t/s。
3. **dense 逐行内核教训**（§5.5.2）：dot_rows 推广实测净负面已回退；重试前必须先单独微基准定位这些站点的真实瓶颈（OMP 粒度 / row-buffer / 算术吞吐候选），方向若成立应做 Q8_0 多行（out_proj/k/v/shared 系列均为 Q8_0/Q5_0）。
4. **prefill 口径**：同基线文档 §6.1（逐 token 重读权重，无批量行向融合）。llama.cpp pp128 30.67 t/s，我们无对应物。
5. **本地 Mac 测试环境**：`PYTHONPATH=fmstub` + `FLAGMEGA_TRITON_DIR` 可跑 `test_native_quantized_kernels.py` 子集（`-k` 选择），但该文件全量跑在 `test_native_decoders_match_gguf_reference_layout` 处 abort（HEAD 既有，跨用例交互）；板上同文件 43 通过 + 3 个 int8 用例编译失败（测试 harness 编译 flag 缺 dotprod `-march`，既有问题）。
6. **git**：35B 线全部改动（`checkpoint.py`、`importer/qwen3_5_moe/gguf.py`、`ir/ops/nn/quantized_moe_decode.py`、quantized_moe_decode/GDN 等模板、站点画像/分相基础设施、`q4real.py`、本文档）+ 1.7B 配套改动 + 本轮多行内核（§5.5.1）已随本次提交入库（`scratch_qtest/` 除外）。

## 7. 复现命令（本日全部实际执行过）

```bash
ssh radxa@172.16.15.27   # 登录后：

cd /home/radxa/flagmega-arm-q4_0
export PYTHONPATH=$HOME/flagmega-arm-q4_0/fmstub:$HOME/flagmega-arm-q4_0/pydeps
export FLAGMEGA_TRITON_DIR=$HOME/flagmega-arm-q4_0/python/triton
PY=$HOME/venv-fm/bin/python
GGUF=$HOME/models/qwen35-35b-a3b-gguf/Qwen3.5-35B-A3B-Q4_0.gguf
HF=$HOME/models/qwen35-35b-a3b

# 构建（输出路径必须是新目录；默认 policy 是 emulated-grid，必须显式覆盖）
FLAGMEGA_GGUF=$GGUF FLAGMEGA_HF=$HF \
FLAGMEGA_POLICY=cpu-worker/v1 FLAGMEGA_WORKERS=8 FLAGMEGA_CPU_INT8_ACTIVATIONS=1 \
  $PY q4real.py build ~/q4_0-real/<新名称>

# 跑（生成质量 + 吞吐；20 步，prompt 默认 "The capital of France is"）
FLAGMEGA_GGUF=$GGUF FLAGMEGA_HF=$HF \
  taskset -c 0,1,6-11 $PY q4real.py run ~/q4_0-real/w35b-a3b-prof 20

# 跑 + 站点画像（画像 dump 走 stderr，落文件必须 stdout 在前）
FLAGMEGA_GGUF=$GGUF FLAGMEGA_HF=$HF FTT_CPU_SITE_PROFILE=1 \
  taskset -c 0,1,6-11 $PY q4real.py run ~/q4_0-real/w35b-a3b-prof 20 > run.log 2>&1
# 稳态吞吐与逐 token 明细看 run.log；画像 dump 也可进程内调
# runtime._cpp_library()._library.flagmega_cpu_site_profile_dump()

# 同窗口交替 A/B（static vs prof；每轮前后采集 major fault，§5.3 纪律）
for round in a3b-prof:A1 a3b-static:B1 a3b-static:B2 a3b-prof:A2; do
  art=${round%%:*}; tag=${round##*:}
  echo "=== $tag ($art)"; grep -E '^pgmajfault|^pgscan_kswapd' /proc/vmstat
  FLAGMEGA_GGUF=$GGUF FLAGMEGA_HF=$HF FTT_CPU_SITE_PROFILE=1 \
    taskset -c 0,1,6-11 $PY q4real.py run ~/q4_0-real/w35b-$art 20 > /tmp/ab-$tag.log 2>&1
  grep -E '^pgmajfault|^pgscan_kswapd' /proc/vmstat
  grep tokens/second /tmp/ab-$tag.log
done
# 提取分相汇总（各 [ftt-phase] 行为 24 launch 累计，逐相求和 / 24 = ms/token）
grep '\[ftt-phase\]' /tmp/ab-B2.log | grep routed_experts

# llama.cpp 基线（§5.4；单跑 llama-cli 在互逐窗口下不可用，速率一律以 llama-bench 为准）
taskset -c 0,1,6-11 ~/llama.cpp-src/build/bin/llama-bench -m $GGUF -p 0,128 -n 20 -t 8 -r 2

# 本地单测（Mac；fmstub 是仓库根的纯 Python triton 桩，见其 __init__.py 文档字符串）
# FLAGMEGA_TRITON_DIR=$PWD/python/triton PYTHONPATH=$PWD/fmstub \
#   python3 -m pytest python/test/flagmega/codegen/cpp/test_native_quantized_kernels.py -k moe_gemv
```

测量纪律（继承基线文档 §3.3/§7）：跑前 `ps aux --sort=-%cpu` 确认无污染；`2>&1 > file` 会把 stderr（画像 dump）留在终端、stdout 落文件——两者都要留时必须 `> file 2>&1`；35B 出现退化（§5.3）该窗口数据一律作废。

## 8. 版本状态与指纹

- **板端代码**：`/home/radxa/flagmega-arm-q4_0/`（含本线全部改动，与本地工作副本一致）。
- **本地工作副本**：`~/baai/work/flagmega-arm/`（git 仓库，1.7B 线基线提交 `5a95dab` + 两个文档提交；本线改动在工作树待提交）。
- **板上 Artifact**（均在 `~/q4_0-real/`，rdata ~19 GiB；共存超过内存，注意 §5.3 页缓存互逐）：
  - `w35b-a3b`：首次构建，V-head tiling bug 版，已淘汰；
  - `w35b-a3b-cw`：修复后重建基线（chunk=1，无画像模板）；
  - `w35b-a3b-prof`：chunk=1 + 站点画像模板（§5.1 历史基线数据来源；同 session 暖跑 8.18）；
  - `w35b-a3b-moe2`：chunk=64/32/8 + 画像模板（未定论，已被 static 取代）；
  - `w35b-a3b-static`：Phase A/C `static_loop` + Phase D slot 并行 + `ftt_moe_partial` 归并 + `FTT_MOE_PHASE_MARK` 分相计时；同窗口暖跑 **10.49–10.87 tok/s（当前最优实测）**（§5.1/§5.2b 数据来源）；
  - `w35b-a3b-costream`：Phase D 改全队按专家轮转协同流（§5.2b）——实测对 D_down 无改善（21.8 → 21.5 ms/token），与 static 等同；该形态已保留为模板当前形态（代码更简单，且下轮 prepare-once 优化与形态无关）。
  - `w35b-a3b-rows`：多行交错内核（§5.5.1），GDN 重写前的对照基线 12.83 tok/s（本轮同窗口干净轮 12.41）；模板/内核/renderer 状态与仓库工作树一致。
  - `w35b-a3b-rows2`：dense 逐行内核 dot_rows 推广（§5.5.2）——实测零收益/净负面，**代码已回退，artifact 作废**（保留在板上供复查）。
  - `w35b-a3b-gdn`：**GDN recurrent NEON 全量重写（§5.6）**，当前最优实测 **13.98 ± 0.13 tok/s**（4 干净轮 14.16/13.78/13.96/14.01，峰 14.16）；含 `gdn_core`/`gdn_norm` phase 标记；token 流与 rows 完全一致。构建实测 import 0.1s + compile 22.3s + artifact 写盘 144.9s（冷写 19.4 GiB）。
- **模板形态备注**：仓库/板端 `quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja` 当前为多行交错形态（§5.5.1，`w35b-a3b-rows`）；`w35b-a3b-static`/`costream` artifact 由旧形态构建，可复现 §5.2b 对照。dense 模板（block_fp8 / matmul_glu）保持逐行形态（§5.5.2 证伪后回退）。GDN 模板 `gdn_recurrent/platforms/cpu_worker/persistent.cpp.jinja` 当前为 NEON 重写形态（§5.6，`w35b-a3b-gdn`），NEON 原语在 `ftt/include/ftt/gdn_ops.h`（`FTT_GDN_SCALAR_ONLY` 可强制标量回退，用于位一致对拍）。
- **检查点**：GGUF `/home/radxa/models/qwen35-35b-a3b-gguf/Qwen3.5-35B-A3B-Q4_0.gguf`（20,836,243,264 字节）；tokenizer `/home/radxa/models/qwen35-35b-a3b`。
- **llama.cpp 基线构建**：源码 `/home/radxa/llama.cpp-src`（commit aa631e0，2026-11-30），`build/`（Release，gcc 12.2，默认配置含 dotprod 探测）；二进制 `build/bin/{llama-cli,llama-bench}`；预装 `/usr/share/cix/bin/llama-cli`（bld 5929）不支持 `qwen3_5_moe`。
- **执行策略**：`cpu-worker/v1`，worker=8；编译 flags 同基线文档 §4.1（`-march=armv8-a -fopenmp -ffp-contract=off -DFTT_CPU_NO_SVE_DOT -DFTT_CPU_INT8_ACTIVATIONS`）。
