# FlagMega ARM CPU 推理：Qwen3.5-35B-A3B（MoE）方案

日期：2026-11-30 起，2026-12-01 更新（shared expert 融合、rdata 大页、llama.cpp 同窗口复测、MoE per-worker 诊断、C→D 去 barrier + per-expert 打包、原子计数器动态分发，见 §5.7–§5.13；所有数据均为 O6N 板上实测）

## 0. 2026-12-01 优化总览

| 步骤 | 内容 | decode（大页） | 每 token | 对 llama.cpp 14.36 |
|---|---|---:|---:|---:|
| 起点 | GDN 重写后（`w35b-a3b-gdn`，mmap） | 13.98 | 71.5 ms | −2.9% |
| §5.7 | shared expert 并入 MoE 融合算子（`shared`，mmap） | 14.36–14.85 | 67–70 ms | 持平 – +3.4% |
| §5.8 | rdata 匿名大页（实验开关） | 15.40 | 65 ms | +7.2% |
| §5.12 | C→D 去 barrier + per-expert 连续打包（`packed`） | 15.57 | 64 ms | +8.4% |
| §5.13 | 原子计数器按块动态分发（`dyn`） | **15.86** | **63 ms** | **+10.4%** |

每步都在同窗口交替 A/B 中确认（逐轮采集 fault/kswapd、24 步逐 token 对拍），每步 token 流与上一步完全相同。同期诊断与环境：§5.9 llama.cpp 同窗口复测与 repack 发现；§5.10 每 token 2.0 GB 流量与逐站点带宽；§5.11 MoE per-worker 诊断；§5.3 删除 5 个作废 artifact。
硬件：Radxa Orion O6N（IP 172.16.15.27，12 逻辑 CPU），与 1.7B 线相同（`taskset -c 0,1,6-11` 8 个 A720 大核，governor ondemand）
模型：Qwen3.5-35B-A3B Q4_0 GGUF（20,836,243,264 字节 ≈ 19.4 GiB）
执行策略：`cpu-worker/v1`，worker=8，int8 激活

本文是 35B MoE 线的权威记录。基线方法学（1.7B dense Qwen3-1.7B，34 tok/s，反超 llama.cpp 8%）见 `FLAGMEGA_ARM_CPU_IMPLEMENTATION.md`（下称"基线文档"）：其执行链路（§4.1）、组件清单（§4.2）、算子融合框架（§4.3）、性能证据标准（§3.3）对本线全部适用，不重复。本线在其上叠加：MoE 导入、GDN 线性注意力上板、新融合算子 `nn.quantized_moe_decode` 与站点画像基础设施。

## 1. 当前结论

**FlagMega 全链路已扩展到 MoE + GDN 混合架构并闭环：GGUF → IR（融合算子）→ C++ codegen → 单 DSO Artifact（rdata 19 GiB）→ runtime，生成质量门禁通过。2026-12-01 起 decode 已超过 llama.cpp。当前最优 `w35b-a3b-dyn`（默认 `FTT_MOE_SCHEDULE=dynamic`）：rdata 匿名大页（§5.8，实验开关）下 **15.86 tok/s**（6 轮 15.81–15.90，63 ms/token），每步 token 与参照一致。mmap 加载最近一次实测为 `w35b-a3b-packed` 的 15.00 tok/s（§5.12，dynamic 下未测）。同窗口 llama.cpp tg20 为 12.06–13.92（§5.9）；对其历史最好 14.36 ± 0.02，大页 **+10.4%**。追赶历程：落后 31–37% → 10.7%（多行内核 §5.5.1）→ 2.9%（GDN 重写 §5.6）→ 持平（shared 融合 §5.7）→ 领先 7.2%（大页 §5.8）→ 领先 8.4%（C→D 去 barrier + 打包 §5.12）→ 领先 10.4%（动态分发 §5.13）。**

- 正确性口径（计划批准的决策）：35B 无 BF16 参照（板 30 GiB / Mac 16 GB 均放不下 ~70 GB BF16），以量化 checkpoint 为唯一 ground truth，生成质量 + 参照链路逐 token 对拍为门禁。
- llama.cpp 基线（§5.4、§5.9）：板上最新版（aa631e0，含 `qwen35moe.cpp`）11-30 tg20 **14.36 ± 0.02 t/s**；12-01 同窗口复测 6 轮 12.06–13.92，且波动大（±0.2–1.1）。llama.cpp 加载时把 Q4_0 权重 repack 进约 16 GiB 匿名内存（THP=always 下即大页），它本来就享有大页 + 交错布局，这是此前差距的一部分来源。预装 cix 版（bld 5929）不支持 `qwen3_5_moe`。
- 带宽现状（§5.10–§5.13）：每 token 权重流量实为 **2.0 GB**（GGUF 头逐张量核算，旧估 1.3–1.7 GB 偏低）。大页下 dense GEMV（GDN in/out_proj、attention 投影、lm_head）全部 38–39 GB/s 贴 DRAM 墙，**MoE（routed+shared+router）是唯一未贴墙的大站点**：29 GB/s → 去 barrier + 打包后 30.5 GB/s → 动态分发后 31.5 GB/s（24.2 ms/token），仍差约 4.6 ms/token。per-worker 诊断（§5.11、§5.13）显示 barrier 同步本身可忽略，负载不均约 2.8 ms（结构性，慢核 + 专家随机性），动态分发回收其中 0.7 ms，块大小尚未调优。贴墙理论下限 2.0 GB ÷ 39 GB/s ≈ 51.5 ms（19.4 tok/s）。
- 环境退化（§5.3）：多个 19 GiB artifact 的 rdata 超出内存时页缓存互逐，冷轮从盘补页。12-01 删除 5 个作废 artifact 后窗口明显变干净（暖轮 fault <300、kswapd 0）。A/B 仍须同窗口交替并逐轮采集 `pgmajfault`，冷轮数据作废。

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

**更正（2026-12-01）**：上面代码块最后一行（shared expert）此前并不在该算子内。`nn.quantized_moe_decode` 只算 routed experts，shared expert 由 importer 拆成 matmul_glu、N=1 的 gate 点积、sigmoid、broadcast、mul、shared_down、`add(routed, shared)` 共 7 个独立节点（§5.2 中 shared expert 单列 9.2 ms/token 即此）。12-01 新增 `nn.quantized_moe_shared_decode` 把 shared expert 真正并入，见 §5.7；`nn.quantized_moe_decode` 保留不变（无 shared expert 的模型或回退路径使用）。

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

**12-01 清理**：删除 `w35b-a3b`、`-cw`、`-prof`、`-moe2`、`-rows2` 五个作废 artifact 的 `artifact/` 目录（释放 ~93 GB 磁盘，仅保留各自 `import.json`/`run.json`），35B artifact 由 11 个降到 6 个。此后暖轮 major fault 降到 <300、kswapd 扫描为 0（§5.8），mmap 吞吐从 14.36 升到 14.8（同一 `shared` artifact），说明此前的暖轮仍受回收压力拖累。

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

### 5.7 shared expert 并入 MoE 融合算子：+4%，追平 llama.cpp（2026-12-01，`w35b-a3b-shared`）

**问题**：§3.2 原设计宣称融合了 shared expert，实际没有（见 §3.2 更正）。importer 的 shared 分支每层 7 个独立节点，其中 N=1 的 `shared_gate_signal`（2048 元素 bf16 点积）单占一个 kernel 事件，8 个 worker 里 7 个空等。同时三个融合 pass 在 35B 图上都匹配不上（`projection_residual_norm` 要求 projection→add→norm 直连，35B 中间多一层 add；`norm_consumer` 只认 `dense_matmul_glu` 单用户；`projection_logits_argmax` 只认 bf16 `math.matmul`）。

**改动**：

| 层 | 内容 | 位置 |
|---|---|---|
| IR | 新算子 `nn.quantized_moe_shared_decode`：routed 输入 + shared gate/up/down（2D packed uint8）+ shared gate 行（bf16 [1,h]），属性含 shared 三个编码（gate/up 须一致）。evaluate 逐节点复刻原未融合链（matmul_glu 的 fp32 投影→bf16、`matmul_value` 的 bf16 门控、sigmoid→bf16、bf16 乘、`native_linear` 的 bf16 down、bf16 加） | `ir/ops/nn/quantized_moe_decode.py`、`ir/functional.py`、`ir/ops/nn/__init__.py` |
| 注册 | 候选 provider 与 distribution policy 加入新 op 名，复用 `quantized_moe_decode/gemv` 实现族 | `codegen/triton/candidates/simple.py`、`passes/auto_distributed/policy.py` |
| renderer | 按 `shared_gate_weight` formal 是否存在切换；校验 shared 行字节、连续步长、shared_intermediate %4 | `codegen/triton/kernel_call_renderers.py` `_moe_shared_expert_context` |
| cpu_worker 模板 | shared 作为额外 slot 跑在既有各相：A 相末 worker 算门控标量 `bf16(sigmoid(bf16(x·s)))`；C 相第二个 static 分区算 shared gate/up，存 `bf16(bf16(silu(g)·u)·scale)`；D 相 shared down 作最后一个 slot（bf16 舍入）；merge 相 `bf16(routed) + shared`。**不新增 barrier** | `quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja` |
| generic 模板 | 用到 shared 时 `#error`，防止静默算错 | `quantized_moe_decode/gemv.cpp.jinja` |
| importer | shared 三权重均量化且 gate/up 编码一致时走融合路径，否则原路径；`fused_shared_expert=False` 可关 | `importer/qwen3_5_moe/gguf.py` |
| 驱动 | `FLAGMEGA_MOE_FUSED_SHARED=0` 构建未融合对照；encoding 汇总计入新 op | `q4real.py` `import_graph` |

**数值**：除 shared 门控点积外与原链逐边界一致。门控点积原走 bf16 round-to-odd dense 内核，现为 fp32 四链累加后舍入 bf16，声明为数值预算（最多门控标量偶发 1 bf16 ulp）。实测未引发任何分歧：24 步 token、逐步 argmax、逐步 top-5 与 `w35b-a3b-pf` 完全相同。

**测试**：`test_cpu_worker_moe_gemv_team_fuses_shared_expert`（(Q4_0, Q6_K, Q6_K) 与 (Q4_1, Q4_0, Q4_1) 两组，4 线程 team 对 numpy oracle，bf16 量级容差）；`ir/ops/nn/test_quantized_moe_shared_decode.py`（融合 vs 未融合图 TorchEvaluator `torch.equal`、gate/up 编码不一致报错）。本地与板端均通过。

**构建事实**：11 个 MoE 层变体全部走融合路径（shared 编码 Q8_0/Q8_0 ×7、Q5_0/Q5_0 ×4）；生成源码 kernel 函数 270 → 193，`team_barrier` 站点 345 → 279。compile 17.4 s、artifact 写盘 126.4 s。

**实测**（同窗口 pf → shared → pf → shared，每块 3 轮，fault 纪律）：

| | 暖轮 tok/s | 每块第 3 轮 | token/s 中位 |
|---|---|---:|---:|
| `w35b-a3b-pf`（对照） | 13.57 / 12.92 / 14.02 | 13.80 | 71–72 ms |
| `w35b-a3b-shared` | 12.97 / 14.39 / 14.33 / 14.33 | **14.36** | 69–70 ms |

站点（同窗口暖轮）：站点数 281 → 204；MoE+shared 站点合计 -6%；norm/add/元素级小 kernel -39%（2.83 → 1.73，画像单位）；总量 -4.5%，与吞吐增幅一致。对照组选 `pf` 而非 `gdn`，因为工作树里的 prefetch 改动（§5.8）也带进了 shared artifact，两者只差 shared 融合一项。

### 5.8 rdata 匿名大页：+4%（2026-12-01，实验开关 `FLAGMEGA_RDATA_ANON_THP=1`）

**背景（12-01 上午，此前未入文档）**：板上微基准测得同一 MoE 访问模式从匿名 THP 内存读 ~41 GB/s、从文件 mmap 读 ~25 GB/s（4 KiB 页逐页 TLB walk）。当时的应对是软件预取：`quantized_ops.h` 的 `prefetch_bytes`（提前 ~4–8 KiB），挂在 MoE A/C/D 相与 block_fp8 逐行循环里，构建 `w35b-a3b-pf`。微基准里预取能恢复 41 GB/s，但**端到端无收益**（`pf` run.json 14.02 vs `gdn` 14.01）。该改动截至本文仍未提交。

**板子条件**：内核 6.6.89；匿名 THP `always`、defrag `madvise`；`CONFIG_READ_ONLY_THP_FOR_FS` 未开，所以对文件 mmap 加 `MADV_HUGEPAGE` 不生效；`hugetlbfs` 可用。

**改动**：`runtime/module.py` `_map_readonly_rdata` 在开关打开时调用 `_copy_rdata_to_anonymous_huge_pages`：匿名 `mmap` + `MADV_HUGEPAGE`，64 MiB 分块 `readinto`，每块读完立即 `posix_fadvise(DONTNEED)` 丢页缓存（避免驻留两份），stderr 输出拷贝耗时与进程 `AnonHugePages`。默认路径不变。

**实测**（同一 `w35b-a3b-shared` artifact，thp → mmap → thp → mmap，每块 3 轮；窗口干净：fault 0–173、kswapd 0）：

| 加载方式 | tok/s（6 轮） | token/s 中位 |
|---|---|---:|
| 文件 mmap | 14.75 / 14.85 / 12.74* / 14.84 / 14.79 / 14.82 | 67 ms |
| 匿名大页 | 15.32 / 15.30 / 15.37 / 15.49 / 15.46 / 15.45 | 65 ms |

\* 个别慢 token，中位数仍 67 ms，按抖动处理。之后 §5.9 两窗口又各测 4 轮，大页 15.36–15.47、mmap 14.64–14.85，结论不变。

- 大页确实生效：`AnonHugePages` 首轮 11.0 GiB（碎片），之后 18.4–18.6 GiB，覆盖整个 18.56 GiB rdata。24 步对拍全部通过。
- **收益只有 4%（远低于预估 10–20%）**：TLB 不是 MoE 未贴墙的主因（站点拆分见 §5.10），与预取端到端无收益一致。
- **代价**：runtime 就绪 19–21 s → 45–57 s（校验阶段先把文件读进页缓存，拷贝再读一遍并丢缓存，下次启动校验又得从盘读）；每进程私有 ~19 GiB，板上不能并行两个 35B 进程。

### 5.9 llama.cpp 同窗口复测（2026-12-01）

同 build（aa631e0）、同命令（`-p 0,128 -n 20 -t 8 -r 2`）、同核、同 GGUF，与 FlagMega 交替 + 连续三遍两种排布：

| 轮次 | tg20 | pp128 | major fault |
|---|---|---|---:|
| 交替 L1/L2/L3 | 13.90 ± 0.21 / 13.23 ± 1.12 / 12.06 ± 0.45 | 29.57 / 29.12 / 27.94 | +30 万–124 万 |
| 连续 W1/W2/W3 | 12.10 ± 0.53 / **13.92 ± 0.18** / 12.83 ± 1.01 | 27.88 / 28.70 / 27.65 | +110 万–127 万 |

同窗口 FlagMega：大页 15.36–15.47、mmap 14.64–14.85（各 10 轮，全部对拍通过）。

**llama.cpp 的内存形态**（运行中采样 `/proc/<pid>/status`）：加载时 RssFile 先涨到 ~7 GiB，随后 RssAnon 涨到 ~16 GiB、RssFile 落到 ~1 GiB，MemAvailable 降到 ~6 GiB。即 **llama.cpp 默认 `--repack 1` 把 Q4_0 权重重排进匿名内存（THP=always 下即大页）**，每轮 ~110 万 major fault 主要是加载读 GGUF，不是 tg 冷跑。

- 结论：同窗口 FlagMega 两种模式均高于 llama.cpp 全部 6 轮；对 llama.cpp 历史最好 14.36 ± 0.02，大页 **+7.2%**、mmap **+3.2%**。
- llama.cpp 本窗口比 11-30 低且波动大，可能原因（**未验证**）：repack 后余量仅 ~6 GiB，未 repack 的文件页张量（Q8_0/Q6_K 等）在 tg 中被回收后重新补页。
- 方法学：llama-bench 结果须同时看其 ± 值；fault 计数含加载，不能直接按"冷轮"判废。

### 5.10 大页下的每 token 成本与带宽（2026-12-01，`w35b-a3b-shared` 大页暖轮）

kernel 级站点合计 64.6 ms/launch（墙钟 65 ms/token）；每 token 权重流量按 GGUF 头逐张量核算（routed 按 top-8/256 计，不含 MTP 块）：

| 站点 | ms/token | 每 token 流量 | 有效带宽 | 编码 |
|---|---:|---:|---:|---|
| MoE（routed + shared + router） | **26.23** | 763 MB（569 + 110 + 84） | **29.1 GB/s** | Q4_0/Q4_1、Q8_0/Q5_0、F32 |
| lm_head | 10.96 | 417 MB | 38.1 GB/s | Q6_K |
| GDN in_proj（qkv + z） | 10.90 | 425 MB | 39.0 GB/s | Q4_0 |
| GDN out_proj | 5.27 | 200 MB | 38.0 GB/s | Q4_0/Q8_0 |
| attention 投影（q/k/v/gate/o） | 4.63 | 181 MB | 39.1 GB/s | Q4_0/Q8_0/Q6_K |
| GDN recurrent | 4.10 | — | 计算 | |
| norm/add/元素级 | 1.23 | — | | |
| GDN conv | 1.07 | — | | |
| 合计 | 64.6 | **2.0 GB** | | |

MoE 分相（ms/token）：A_router 2.27（84 MB，~37 GB/s）/ B_topk 0.19 / C_gate_up 15.94（~450 MB，~28 GB/s）/ D_down 7.50（~226 MB，~30 GB/s）/ merge 0.21。

要点：

1. **§5.5.1 的"routed 已贴墙"判断作废**：当时 22–24 GB/s 是 mmap + 4 KiB 页下的墙；大页下 dense 站点普遍 38–39 GB/s，MoE C/D 相只有 28–30 GB/s，**是唯一未贴墙的大站点**，差约 6.6 ms/token（若到 39 GB/s：26.2 → 19.6 ms，整链 ~17 tok/s）。
2. 贴墙理论下限：2.0 GB ÷ 39 GB/s ≈ **51.5 ms/token（19.4 tok/s）**。剩余非带宽时间 ~6.4 ms（recurrent 4.1 + conv 1.1 + 小 kernel 1.2），这段时间 DRAM 空闲。
3. lm_head 占流量 21%，已贴墙；不改精度的前提下只能靠多 token 摊薄（MTP 投机/批量）。
4. 旧"每 token 1.3–1.7 GB"估计（§5.2）偏低，以本表 2.0 GB 为准。

### 5.11 MoE per-worker 诊断：负载不均 ~2.8 ms，barrier 本身可忽略（2026-12-01，`w35b-a3b-trace`，已删）

**工具修正**：原 `FTT_MOE_WORKER_TRACE` 的打点都在 barrier 释放之后，每个 worker 记到的都是"barrier 到 barrier"的墙钟，8 个 worker 数值几乎相同，量不出不均。新增 `FTT_MOE_WORK_DONE(i)`：在每个相的 barrier **之前**记录本 worker 从相起点到到达 barrier 的 busy 时间（不含等待）；trace 行同时输出 `cpu=`（`sched_getcpu()`，非 Linux 为 -1）。仅在 `FTT_CPU_SITE_PROFILE=1` 时执行。开 trace 后吞吐降到 13.9（多出的开销在相外的 fprintf），各相时间与不开 trace 时一致（C 15.92 vs 15.94 ms）。

**结果**（`w35b-a3b-shared` 同代码 + trace，大页暖轮，978 次 MoE 调用，ms/token）：

| 相 | 墙钟 | 最慢 worker | 平均 worker | 负载不均（最慢 − 平均） | 同步开销（墙钟 − 最慢） |
|---|---:|---:|---:|---:|---:|
| A 路由 | 2.33 | 2.30 | 2.12 | 0.18 | 0.03 |
| B top-k | 0.20 | 0.17 | 0.02 | 0.15 | 0.02 |
| C gate/up | 15.92 | 15.86 | 14.13 | **1.73** | 0.06 |
| D down | 7.77 | 7.70 | 7.02 | **0.68** | 0.07 |
| merge | 0.26 | 0.29 | 0.25 | 0.04 | — |

1. **barrier 同步开销合计 ~0.2 ms，可忽略**；"去掉 barrier 本身"无收益。
2. **负载不均合计 ~2.8 ms/token**，C 相最大。慢 worker 与所在核相关：C 相平均 busy CPU 0/1/10 为 328–334 µs/次，CPU 6/7/8/9/11 为 350–360 µs/次（慢 ~8%），最慢者基本落在后者。单次调用内的偏差（~12%）大于核间差，还有一部分来自每 token 选中专家不同。
3. **即使完全均衡，MoE 也只有 ~32 GB/s**（按平均 busy：C ~450 MB / 14.1 ms，D ~226 MB / 7.0 ms），仍低于 dense 的 39 GB/s；剩余 ~3.7 ms 归因于流形态（每 worker 每层只流 ~1.2 MB、持续 ~150 µs、每层 4 次相切换）。

### 5.12 C→D 去 barrier（slot-local D）+ per-expert 连续打包：+1.2%（2026-12-01，`w35b-a3b-packed`）

依据 §5.11 两个结论同时做：去 barrier 针对负载不均，打包针对流形态。

**改动**：

| 层 | 内容 | 位置 |
|---|---|---|
| 模板：slot-local D | `top_k % 工作线程数 == 0` 时（板上 8 线程 × top-8，或 4/2/1 线程），每个 worker 拥有整 slot：算完该 slot 的 gate/up 后**不等 barrier**直接流同一专家的 down，写 slot-major partial。只剩 shared expert 的 down 需要全队 barrier。线程数可在运行时改（`flagmega_set_worker_count`），所以是运行时分支，全队取值一致；不整除时回退原 co-stream 路径。每行算术与 merge 顺序不变 | `quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja` |
| 模板：行寻址 | 三个 lambda `ftt_moe_gate_row / up_row / down_row`，同一份代码服务分离三 bank 与打包 bank | 同上 |
| IR | 新算子 `nn.quantized_moe_packed_shared_decode`：输入 UINT8 `[E, expert_bytes]` 单 bank + 属性 `intermediate_size`（gate/up 编码须一致）。每个专家按 `[I 行 (gate_i ‖ up_i)][H 行 down]` 原生 GGUF 块字节存放，Q4_0 每专家 1.77 MB（down 为 Q4_1 的层自动成独立变体）。`packed_expert_layout()` / `unpack_expert_bank()` 给出字节几何与逆变换，evaluate 解包后复用 `quantized_moe_shared_decode` | `ir/ops/nn/quantized_moe_decode.py`、`ir/functional.py`、`ir/ops/nn/__init__.py` |
| 注册 | 候选 provider、distribution policy 加新 op 名 | `candidates/simple.py`、`auto_distributed/policy.py` |
| renderer | 有 `expert_bank` formal 时走 `_quantized_moe_packed_decode_call`，按 `packed_expert_layout` 校验 bank 形状与连续步长，输出 `packed/expert_bank/expert_bytes/down_offset` | `kernel_call_renderers.py` |
| importer | `_packed_expert_infos` 把三个 expert bank 换成一个打包 info（quant_type 记 `packed:<gate>/<down>`，保证 decoder 签名区分 down 编码）；`forward()` 在常量岛里构造：gate/up 各 reshape 成 `[E,I,1,row]` → 沿轴 2 concat → reshape `[E, I·2·row]` → 与 reshape 后的 down 沿轴 1 concat。纯字节重排，构建期由 numpy 常量物化完成；`packed_experts=False` 可关 | `importer/qwen3_5_moe/gguf.py` |
| 驱动 | `FLAGMEGA_MOE_PACKED=0` 构建不打包对照（run 时须同值）；汇总里打包层标 `packed-moe:` | `q4real.py` |

**测试**：`run_moe_shared_kernel` 抽成公共函数；`test_cpu_worker_moe_gemv_team_fuses_shared_expert` 参数化到 2 组编码 × top_k 3/4/8 × 打包与否（4 线程下 top_k 3 走 co-stream、4/8 走 slot-local）；新增 `test_cpu_worker_moe_slot_local_and_packed_forms_are_bitwise_identical`（3 线程 co-stream、8 线程 slot-local、打包/不打包四种组合 `array_equal`）；`test_packed_bank_evaluates_like_separate_banks`（importer 常量岛打包 bank 与 numpy 预打包 bank 均与三 bank 版 `torch.equal`）。`worker_library` 增加 `threads` 参数。本地与板端全部通过（kernel 16 项、evaluator 5 项）。

**构建事实**：11 个 MoE 层变体全部走打包算子；compile 18.1 s、artifact 写盘 154.2 s（比不打包多 ~20 s，为常量岛重排）；构建进程峰值 RSS ~17 GB，板上 MemAvailable 最低 21 GiB。24 步 token 与逐步 top-5 与 `w35b-a3b-shared` 完全相同。

**实测**（同窗口 packed ×3 → shared ×3 交替两块，再 packed mmap ×3；全部 fault ≤243、kswapd 0、对拍通过）：

| 配置 | 各轮 tok/s | 均值 |
|---|---|---:|
| `packed` + 大页 | 15.60 / 15.63 / 15.57 / 15.34 / 15.62 / 15.67 | **15.57** |
| `shared` + 大页 | 15.40 / 15.38 / 15.41 / 15.42 / 15.36（14.66\*） | 15.39 |
| `packed` + mmap | 15.07 / 15.16 / 14.77 | 15.00 |

\* fault +23，明显低于同组其余 5 轮，按噪声处理；计入时 `shared` 均值 15.27。

MoE 分解（大页暖轮，ms/token；`packed` 的 C 相含 routed down，D 相只剩 shared down）：

| | `shared` | `packed` | 变化 |
|---|---:|---:|---:|
| MoE 合计 | 26.32 | **24.98** | −1.34（−5%） |
| C + D | 15.95 + 7.55 = 23.50 | 19.84 + 2.34 = 22.18 | −1.32 |
| A / B / merge | 2.31 / 0.18 / 0.26 | 2.27 / 0.18 / 0.22 | 不变 |
| MoE 带宽 | 29.0 GB/s | **30.5 GB/s** | +1.5 |

结论：

1. 两项合计 −1.3 ms，在单独去 barrier 预期（1–1.5 ms）的下沿；MoE 离 dense 的 39 GB/s 仍差约 5 ms/token。两项各自贡献未拆分（需 `FLAGMEGA_MOE_PACKED=0` 再建一次，因合计收益小，暂不做）。
2. 调度与流形态都改了只换回 1.3 ms。§5.13 的 trace 复测给出拆分：收益全部来自打包让流变快，C→D 合并没有降低负载不均。

### 5.13 MoE 原子计数器按块动态分发：+1.0%（2026-12-01，`w35b-a3b-dyn`）

**诊断（`w35b-a3b-packed` 重跑 per-worker trace，与 §5.11 同口径）**：

| 各相合计（ms/token） | `shared` | `packed` | 变化 |
|---|---:|---:|---:|
| 墙钟 | 26.48 | 25.08 | −1.40 |
| 平均 worker busy | 23.55 | 22.20 | **−1.35**（流变快） |
| 负载不均（最慢 − 平均） | 2.78 | 2.80 | **不变** |
| barrier 同步开销 | 0.14 | 0.08 | 可忽略 |
| 单次调用 C 相 (max−min)/mean 中位 | 22.9% | 23.3% | 不变 |

1. 不均是结构性的：慢 worker 基本落在 CPU 6/7/8/9/11（比 0/1/10 慢约 7%），叠加每 token 选中专家不同带来的随机性。每个 worker 固定拿一个专家时，C→D 合并无法让快核替慢核分担，所以消不掉不均。
2. 按平均 busy 算，`packed` 的 C 相约 36 GB/s、router 40 GB/s，流速已经不差；剩余可回收的是 2.8 ms 的不均。

**改动**（`quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja`，仅模板）：

- 运行时调度开关 `FTT_MOE_SCHEDULE`（进程内读一次）：`dynamic`（默认，新增）/ `slot`（§5.12 的 slot-local C→D，`top_k % 线程数 != 0` 时退回 costream）/ `costream`（原 static 分区）。三者编在同一 artifact 里，A/B 不需重建。
- C 相：top_k × (I / chunk_c) 个 routed 单元 + Is / chunk_c 个 shared 单元，按 slot-major 顺序由 worker 用 relaxed `fetch_add` 认领。每个单元是同一专家连续 chunk_c 对 gate/up 行，在打包 bank 里是一段连续流。
- D 相：top_k × (H / chunk_d) 个 routed down 单元 + H / chunk_d 个 shared down 单元，同样动态认领；worker 只在认领的单元换了 slot 时才重新 `prepare` 激活行。
- C、D 之间恢复一个 barrier（D 需要该专家全部 C 行完成）；§5.11 实测单次 barrier ~0.03 ms。
- 两个计数器各占一条 cache line，由 thread 0 在 B 相重置，B 相后的 `team_barrier`（acquire/release）保证可见。不用 omp dynamic（其锁会串行化每个 worker 的首次认领）。
- 块大小 `FTT_MOE_CHUNK_C`（默认 32 行）/ `FTT_MOE_CHUNK_D`（默认 128 行）可用环境变量调；须为 4 的倍数且整除对应行数，否则退回 4。
- 每行算术与 slot-major merge 顺序不变，各调度结果逐位相同。

**测试**：`run_moe_shared_kernel` 增加 `env` 参数（首调前设置、调后恢复环境变量）；精度用例扩到 `dynamic`/`slot` × 2 组编码 × top_k 3/4/8 × 打包与否（24 组合）；逐位一致用例扩到 9 个变体（costream、slot-local、dynamic 3/4/5/8 线程、最小块 4、大块 128/256、非法块值回退、打包/不打包）全部 `array_equal`。本地与板端 MoE 用例 28 项全部通过。

**构建事实**：compile 17.9 s、artifact 写盘 171.5 s；24 步 token 与逐步 top-5 与 `w35b-a3b-packed` 完全相同。

**实测**（同一 `w35b-a3b-dyn` artifact，大页，dynamic ×3 → slot ×3 交替两块；全部 fault ≤551、kswapd 0、对拍通过）：

| 调度 | 各轮 tok/s | 均值 | token/s 中位 |
|---|---|---:|---:|
| **dynamic** | 15.82 / 15.81 / 15.85 / 15.90 / 15.87 / 15.90 | **15.86** | 63 ms |
| slot | 15.70 / 15.71 / 15.70 / 15.74 / 15.64 / 15.69 | 15.70 | 64 ms |

（本窗口 slot 15.70 高于 §5.12 窗口 `packed` 的 15.57，两者代码路径相同，差异来自窗口。）

MoE 分解（ms/token）：dynamic **24.21**（A 2.30 / B 0.20 / C 14.25 / D 7.11 / merge 0.26）vs slot 24.90（A 2.29 / B 0.21 / C 19.75 / D 2.32 / merge 0.24），−0.7 ms。

结论：

1. 不均 2.8 ms 只回收了 0.7 ms。dynamic 下 C、D 两相实际带宽都只有约 32 GB/s，与之前差不多：相尾等待变短了，但块变短（C 块 32 行 ≈ 74 KB，D 块 128 行 ≈ 37 KB），流效率下降，抵消了一部分收益。
2. 块大小是下一步的调节旋钮：块大流更长但相尾更长。未做的扫描方案：C ∈ {32, 64, 128} × D ∈ {128, 256, 512}，各 2 轮，再对最优 2–3 组做交替 A/B 确认，无需重建（环境变量即可）。

## 6. 已知问题与剩余工作

1. ~~routed_experts~~：§5.5.1 已完成多行交错内核 + D 相 prepare-once（41.1 → 27.75 ms/token）。**但"C/D 已贴墙"的结论已被 §5.10 推翻**：大页下 MoE 只有 29 GB/s，dense 站点 38–39 GB/s，MoE 重新成为第一主攻站点（见下方第 7 项）。
2. ~~GDN recurrent~~：**已完成**（§5.6：NEON 全量重写，16.01 → 5.26 ms/token 3.0×）。
2a. ~~shared expert 融合~~：**已完成**（§5.7，+4%）。
2d. ~~MoE C→D 去 barrier + per-expert 打包~~：**已完成**（§5.12，+1.2%，MoE 26.3 → 25.0 ms/token）。
2e. ~~MoE 原子计数器按块动态分发~~：**已完成**（§5.13，+1.0%，MoE 24.9 → 24.2 ms/token），块大小未调优。
2b. ~~rdata 大页~~：**实验已完成**（§5.8，+4%），尚未产品化（见第 8 项）。
2c. **GDN in_proj / lm_head / out_proj / attention 投影**：大页下均 38–39 GB/s 贴墙（§5.10），原"in_proj 瓶颈未诊断"已有答案，不再作为内核优化目标。
3. **dense 逐行内核教训**（§5.5.2）：dot_rows 推广实测净负面已回退；重试前必须先单独微基准定位这些站点的真实瓶颈（OMP 粒度 / row-buffer / 算术吞吐候选），方向若成立应做 Q8_0 多行（out_proj/k/v/shared 系列均为 Q8_0/Q5_0）。
4. **prefill 口径**：同基线文档 §6.1（逐 token 重读权重，无批量行向融合）。llama.cpp pp128 30.67 t/s，我们无对应物。
5. **本地 Mac 测试环境**：`PYTHONPATH=fmstub` + `FLAGMEGA_TRITON_DIR` 可跑 `test_native_quantized_kernels.py` 子集（`-k` 选择），但该文件全量跑在 `test_native_decoders_match_gguf_reference_layout` 处 abort（HEAD 既有，跨用例交互）；板上同文件 43 通过 + 3 个 int8 用例编译失败（测试 harness 编译 flag 缺 dotprod `-march`，既有问题）。
6. **git**：截至 GDN 重写（`e019b1e`）已入库。**12-01 下午的改动全部未提交**：§5.8 的 prefetch 实验（`quantized_ops.h`、block_fp8 与 MoE 模板的 `prefetch_bytes`/per-worker 计时）、§5.7 的 shared 融合（12 个文件 + 2 个测试）、§5.8 的大页开关（`runtime/module.py`）、§5.11 的 busy 打点、§5.12 的 slot-local D 与打包算子（模板、IR、renderer、importer、`q4real.py`、两个测试文件）、§5.13 的动态分发（模板、测试）、本文档。
7. **下一步优化方向**（按预期收益排序，以 §5.10 为依据）：
   1. **MoE 带宽 31.5 → ~39 GB/s**（剩余上限约 −4.6 ms/token，整链 ~17 tok/s）。已完成：per-worker 诊断（§5.11、§5.13）、C→D 去 barrier + per-expert 连续打包（§5.12，−1.3 ms）、原子计数器按块动态分发（§5.13，−0.7 ms）。待做：(a) 块大小扫描（C ∈ {32, 64, 128} × D ∈ {128, 256, 512}，环境变量即可，无需重建）；(b) 对 dynamic 重跑 per-worker trace，确认剩余不均与每 worker 流速；(c) 若不均已低而带宽仍约 32 GB/s，试更远的软件预取（当前 4 KiB 提前量）。
   2. **计算段与权重流重叠**（上限约 5 ms）：GDN recurrent/conv/小 kernel 共 ~6.4 ms 期间 DRAM 空闲，可让空闲 worker 预取下一个站点（如 out_proj、下一层 in_proj）的权重进 L3。受 L3 容量限制，需先微基准确认可预取量。
   3. **第二步融合**（约 1 ms）：残差加 + 下一层 norm 统计并进 MoE merge 相（`projection_residual_norm` 需认 `quantized_moe_shared_decode` 并放宽 loop-carried 到多函数变体）；in_proj_qkv + in_proj_z 离线拼成一个投影，input_norm apply 与激活量化各做一次；lm_head + argmax 融合；Phase B 冗余计算去 barrier。
   4. **超越带宽下限**（51.5 ms/token = 19.4 tok/s）：只有多 token 摊薄权重流量。GGUF 自带 1 层 MTP（`nextn_predict_layers=1`），可做投机解码一次验证 2 token；依赖批量行复用内核（基线文档 §6.1），工作量最大。
8. **大页产品化**：拷贝时同步做 SHA-256 校验（文件只读一遍），解决就绪时间 19 s → 45–57 s；决定默认开启还是保留开关；内存独占（~19 GiB/进程）需在 runtime 文档注明。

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

# 12-01：shared 融合构建（默认开启；FLAGMEGA_MOE_FUSED_SHARED=0 构建未融合对照，run 时须同值）
FLAGMEGA_GGUF=$GGUF FLAGMEGA_HF=$HF \
FLAGMEGA_POLICY=cpu-worker/v1 FLAGMEGA_WORKERS=8 FLAGMEGA_CPU_INT8_ACTIVATIONS=1 \
  $PY q4real.py build ~/q4_0-real/w35b-a3b-shared

# 12-01：rdata 匿名大页（实验开关；stderr 打印 [flagmega-rdata] 拷贝耗时与 AnonHugePages）
FLAGMEGA_GGUF=$GGUF FLAGMEGA_HF=$HF FLAGMEGA_RDATA_ANON_THP=1 \
  taskset -c 0,1,6-11 $PY q4real.py run ~/q4_0-real/w35b-a3b-shared 20 > run.log 2>&1

# 12-01：slot-local D + per-expert 打包构建（默认开启；FLAGMEGA_MOE_PACKED=0 构建不打包对照，run 时须同值）
FLAGMEGA_GGUF=$GGUF FLAGMEGA_HF=$HF \
FLAGMEGA_POLICY=cpu-worker/v1 FLAGMEGA_WORKERS=8 FLAGMEGA_CPU_INT8_ACTIVATIONS=1 \
  $PY q4real.py build ~/q4_0-real/w35b-a3b-packed

# 12-01：MoE 调度切换与块大小（§5.13；同一 artifact 内运行时选择，进程内读一次）
#   FTT_MOE_SCHEDULE=dynamic（默认）| slot | costream
#   FTT_MOE_CHUNK_C=32（gate/up 行/块）FTT_MOE_CHUNK_D=128（down 行/块），须为 4 的倍数且整除行数，否则退回 4
FLAGMEGA_GGUF=$GGUF FLAGMEGA_HF=$HF FLAGMEGA_RDATA_ANON_THP=1 FTT_MOE_SCHEDULE=slot \
  taskset -c 0,1,6-11 $PY q4real.py run ~/q4_0-real/w35b-a3b-dyn 20
#   A/B 脚本：/tmp/ab-dyn.sh（dynamic vs slot，大页）

# 12-01：MoE per-worker busy/不均诊断（§5.11；每次 MoE 调用每 worker 一行 [ftt-moe-w]，含 cpu= 与 busyA..busyM）
FLAGMEGA_GGUF=$GGUF FLAGMEGA_HF=$HF FLAGMEGA_RDATA_ANON_THP=1 FTT_CPU_SITE_PROFILE=1 FTT_MOE_WORKER_TRACE=1 \
  taskset -c 0,1,6-11 $PY q4real.py run ~/q4_0-real/w35b-a3b-packed 20 > trace.log 2>&1

# 12-01 交替 A/B 脚本（板上，逐轮 fault/kswapd/对拍/吞吐一行汇总）
#   /tmp/ab-shared.sh（pf vs shared）、/tmp/ab-thp.sh（mmap vs 大页）、/tmp/ab-llama.sh（llama-bench vs FlagMega）、
#   /tmp/ab-packed.sh（packed vs shared，大页 + packed mmap）

# 本地 shared 融合测试
# FLAGMEGA_TRITON_DIR=$PWD/python/triton PYTHONPATH=$PWD/fmstub \
#   python3 -m pytest python/test/flagmega/ir/ops/nn/test_quantized_moe_shared_decode.py \
#     python/test/flagmega/codegen/cpp/test_native_quantized_kernels.py -k "moe or shared"

# 本地单测（Mac；fmstub 是仓库根的纯 Python triton 桩，见其 __init__.py 文档字符串）
# FLAGMEGA_TRITON_DIR=$PWD/python/triton PYTHONPATH=$PWD/fmstub \
#   python3 -m pytest python/test/flagmega/codegen/cpp/test_native_quantized_kernels.py -k moe_gemv
```

测量纪律（继承基线文档 §3.3/§7）：跑前 `ps aux --sort=-%cpu` 确认无污染；`2>&1 > file` 会把 stderr（画像 dump）留在终端、stdout 落文件——两者都要留时必须 `> file 2>&1`；35B 出现退化（§5.3）该窗口数据一律作废。

## 8. 版本状态与指纹

- **板端代码**：`/home/radxa/flagmega-arm-q4_0/`（含本线全部改动，与本地工作副本一致；12-01 依次同步 shared 融合 12 个文件、`runtime/module.py`、busy 打点模板、slot-local D + 打包 11 个文件，覆盖前备份分别为 `~/backup-pre-shared-moe-20261201.tgz`、`~/backup-runtime-module-pre-thp-20261201.py`、`~/backup-pre-slotlocal-packed-20261201.tgz`、`~/backup-pre-dynamic-moe-20261201.tgz`）。
- **本地工作副本**：`~/baai/work/flagmega-arm/`（git 仓库，最新提交 `e019b1e` GDN 重写；12-01 下午改动在工作树待提交，见 §6 第 6 项）。
- **板上 Artifact**（均在 `~/q4_0-real/`，rdata ~19 GiB；共存超过内存，注意 §5.3 页缓存互逐）：
  - `w35b-a3b-dyn`：**动态分发（§5.13）+ slot-local/costream 可切换 + per-expert 打包 + shared 融合 + prefetch，当前最优**：大页 dynamic 15.81–15.90（均值 15.86）、同 artifact `FTT_MOE_SCHEDULE=slot` 15.64–15.74；
  - `w35b-a3b-packed`：C→D 去 barrier + per-expert 打包（§5.12）+ shared 融合 + prefetch，§5.13 之前的最优：大页 15.34–15.67（均值 15.57）、mmap 14.77–15.16 tok/s；
  - `w35b-a3b-shared`：shared expert 融合（§5.7）+ prefetch 实验代码，§5.12 的对照组：mmap 14.64–14.85、大页 15.36–15.49 tok/s；
  - `w35b-a3b-trace`：§5.11 诊断用（shared 代码 + busy 打点），**12-01 已整个删除**；
  - `w35b-a3b-pf`：GDN 重写 + prefetch 实验（§5.8 背景），§5.7 的对照组，同窗口 13.80；
  - `w35b-a3b`、`-cw`、`-prof`、`-moe2`、`-rows2`：**12-01 已删除 `artifact/`**，仅剩 `import.json`/`run.json` 作历史证据（原：首次构建 V-head bug 版 / chunk=1 重建基线 / 站点画像模板 / chunk 加大 / dense dot_rows 推广作废）；
  - `w35b-a3b-static`：Phase A/C `static_loop` + Phase D slot 并行 + `ftt_moe_partial` 归并 + `FTT_MOE_PHASE_MARK` 分相计时；同窗口暖跑 **10.49–10.87 tok/s**（11-30 当时最优，§5.1/§5.2b 数据来源）；
  - `w35b-a3b-costream`：Phase D 改全队按专家轮转协同流（§5.2b）——实测对 D_down 无改善（21.8 → 21.5 ms/token），与 static 等同；该形态已保留为模板当前形态（代码更简单，且下轮 prepare-once 优化与形态无关）。
  - `w35b-a3b-rows`：多行交错内核（§5.5.1），GDN 重写前的对照基线 12.83 tok/s（本轮同窗口干净轮 12.41）；模板/内核/renderer 状态与仓库工作树一致。
  - `w35b-a3b-gdn`：**GDN recurrent NEON 全量重写（§5.6）**，12-01 上午最优实测 **13.98 ± 0.13 tok/s**（4 干净轮 14.16/13.78/13.96/14.01，峰 14.16）；含 `gdn_core`/`gdn_norm` phase 标记；token 流与 rows 完全一致。构建实测 import 0.1s + compile 22.3s + artifact 写盘 144.9s（冷写 19.4 GiB）。
- **模板形态备注**：仓库/板端 `quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja` 当前为多行交错形态（§5.5.1，`w35b-a3b-rows`）+ prefetch（§5.8 背景）+ `call.shared` 分支（§5.7，`w35b-a3b-shared`）+ busy 打点（§5.11）+ slot-local D 运行时分支与 `call.packed` 行寻址（§5.12，`w35b-a3b-packed`）；`w35b-a3b-static`/`costream` artifact 由旧形态构建，可复现 §5.2b 对照。dense 模板（block_fp8 / matmul_glu）保持逐行形态（§5.5.2 证伪后回退）。GDN 模板 `gdn_recurrent/platforms/cpu_worker/persistent.cpp.jinja` 当前为 NEON 重写形态（§5.6，`w35b-a3b-gdn`），NEON 原语在 `ftt/include/ftt/gdn_ops.h`（`FTT_GDN_SCALAR_ONLY` 可强制标量回退，用于位一致对拍）。
- **检查点**：GGUF `/home/radxa/models/qwen35-35b-a3b-gguf/Qwen3.5-35B-A3B-Q4_0.gguf`（20,836,243,264 字节）；tokenizer `/home/radxa/models/qwen35-35b-a3b`。
- **llama.cpp 基线构建**：源码 `/home/radxa/llama.cpp-src`（commit aa631e0，2026-11-30），`build/`（Release，gcc 12.2，默认配置含 dotprod 探测）；二进制 `build/bin/{llama-cli,llama-bench}`；预装 `/usr/share/cix/bin/llama-cli`（bld 5929）不支持 `qwen3_5_moe`。
- **执行策略**：`cpu-worker/v1`，worker=8；编译 flags 同基线文档 §4.1（`-march=armv8-a -fopenmp -ffp-contract=off -DFTT_CPU_NO_SVE_DOT -DFTT_CPU_INT8_ACTIVATIONS`）。
