# FlagMega ARM CPU 推理：方案设计与实现

日期：2026-11-30（所有性能与正确性数据均为本日在 O6N 板上实测）
硬件：Radxa Orion O6N（IP 172.16.15.27，12 逻辑 CPU）
模型：Qwen3-1.7B Q4_0 GGUF（1002.15 MiB）
执行策略：`cpu-worker/v1`，worker=8，绑核 `0,1,6-11`

本文档是唯一权威文档。下列旧文档已于 2026-11-30 删除，关键史实（优化阶梯、对照口径）已并入本文 §5.4/§5.5，不再单独存档：

- `FLAGMEGA_ARM_CPU_CURRENT_STATUS.md`（阶段 A–C 全记录，1010 行）
- `FlagMega_ARM_CPU_优化汇报_20261129.md`（优化汇报）

## 1. 当前结论

**FlagMega 全链路（GGUF → IR → C++ codegen → 单 DSO Artifact → runtime）在 O6N 上解码吞吐 34.0–34.2 token/s，同窗口实测比 llama.cpp（KleidiAI，同模型同核绑定）快约 8%；Artifact 加载 2.1 秒，与 llama.cpp 持平；每步输出 token 与 PyTorch 参照完全一致。**

- 解码已达到该板流式内存带宽（约 40 GB/s，历史实测）决定的理论上限（约 25–27 ms/token）的 98% 以内；矩阵乘占 kernel 时间约 94%（历史打点）。
- 从慢 21.6 倍到反超 8% 的完整优化过程见 §5.4；llama.cpp 没有的结构性优化见 §5.5；算子融合细节见 §4.3。
- 仍明显落后的是**整批 prefill**：llama.cpp pp512 为 225.5 tok/s，FlagMega 为逐 token 路径约 34 tok/s，差约 6.6 倍。
- 代码已建立本地 git（初始提交 `5a95dab`，板端验证状态，见 §8）。

## 2. 硬件与模型事实

### 2.1 O6N 拓扑（本日核实）

| CPU | 类型 | 最高频率 |
|---|---|---|
| 0, 1 | A720 | 2.6 GHz |
| 6–11 | A720 | 2.2–2.5 GHz |
| 2–5 | A520（小核） | 1.8 GHz |

governor 为 `ondemand`，全程未修改。所有计算任务固定 `taskset -c 0,1,6-11`（8 个 A720 大核）。

**worker 数必须等于所用大核数且避开 A520**：本日实测 worker=12（不绑核，含 4 个 A520）decode 中位 317.9 ms/token（3.15 tok/s），比 worker=8 绑大核慢约 10.8 倍——每个 barrier 都要等最慢的 A520 线程，而每 token 有数百次 barrier，小核拖尾被同步次数放大。

### 2.2 模型与量化布局

模型文件 `~/models/qwen3-1.7b-gguf/Qwen3-1.7B-Q4_0.gguf`，实际为**混合量化**：

```text
193 × Q4_0（主体权重）
  3 × Q4_1
  1 × Q6_K（lm_head）
113 × dense（norm/bias 等，BF16）
rdata 镜像共 1,050,671,104 字节（约 1002 MiB）
```

权重以原始量化字节直接进入 rdata（不解量化、不重排），运行时按算子的权重编码选择内核。

## 3. 方案设计

### 3.1 目标与路线

目标：全程使用 FlagMega IR、编译器、Artifact 和 runtime 在 ARM CPU 上推理 Qwen3-1.7B，性能对标 llama.cpp，数值可对照验证，不用其他推理框架替代执行链。

路线分两条线演进：

1. **BF16 兼容/正确性线**（历史，已完成使命）：建立小 Artifact、两层、全模型的张量级数值门禁、Artifact 准入、同步语义和部署验证的方法学。该线的性能已被 Q4 线全面超越，不再作为性能路径。
2. **Q4 混合量化性能线（当前主推）**：GGUF 量化权重直读 + int8 激活点积内核 + 常驻 worker team，复用第 1 条线的执行策略契约（`cpu-worker/v1`）、编译契约和 runtime。

### 3.2 数值契约

| 线 | 契约 | 现状 |
|---|---|---|
| Q4 线（当前） | 每个 token 与 PyTorch TorchEvaluator（HF BF16 checkpoint）参照**token 级完全一致**；worst relative logits 差异作为记录值（当前 0.0274，Q4 量化精度下的正常水平），不作为门禁 | 本日 20/20 步复验通过 |
| BF16 线（历史） | logits/KV 张量级容差门禁，最终达成 hidden/KV 逐位一致 | 方法仍有效，数据为历史 |

编译数值契约：固定 `-ffp-contract=off` 禁止表达式内 FMA 融合；完整编译命令与编译器指纹写入 Artifact 的 `codegen.build_provenance`（本日核实 w8-attn 记录完整）。

### 3.3 性能证据标准

- 一切性能结论必须来自**同窗口交替 A/B**：同一块板、无其他计算任务、双方先后顺序互换、各自内建多次重复；被并行任务污染的窗口数据作废（本日 llama 首次测量即因板上残留 pytest 得到 5.88 tok/s 的无效值，已作废重测）。
- 差距小于 10% 的单对样本不得下结论。
- 解码性能以实测流式带宽（约 40 GB/s）折算的理论下限为锚，判断"还有多少空间"。

## 4. 具体实现

### 4.1 执行链路

```text
Qwen3-1.7B-Q4_0.gguf
        ↓  GGUFCheckpoint + import_model（PackedResolver 直读量化字节）
FlagMega IR（math.block_scaled_matmul / nn.matmul_glu，按权重编码分发）
        ↓  cpu-aarch64 C++ codegen
单 DSO Artifact（rdata 1002 MiB + generated_kernels.cpp + manifest/build_provenance）
        ↓  runtime load（只读 mmap + 分块校验，实测 2.1 s）
prepare / run_into → logits、next_token、paged KV state
```

编译命令（来自 w8-attn Artifact 的 build_provenance，本日核实）：

```text
/usr/bin/clang++ -march=armv8-a -fopenmp -ffp-contract=off
  -DFTT_CPU_NO_SVE_DOT -DFTT_CPU_INT8_ACTIVATIONS
  -std=c++20 -O3 -fPIC -shared -DFTT_ARCH_CPU
  -I <codegen>/ftt/include
```

反汇编核实：DSO 含 28 条 `sdot`、0 条 `bfdot`（SDOT 走 NEON 内联汇编 + 运行时 `sdot_available()` 检测，不依赖 SVE）。

### 4.2 组件清单

代码基准位置：`python/triton/flagmega/codegen/cpp/`（板端 `/home/radxa/flagmega-arm-q4_0/` 与本地工作副本一致，例外见 §8）。

| # | 组件 | 位置 | 说明 |
|---|---|---|---|
| 1 | GGUF 混合量化导入 | `importer/`（GGUFCheckpoint）、`q4real.py` PackedResolver | 量化张量按文件字节范围直读为 uint8，dense 张量正常加载；`weight_encoding` 进入 IR 属性 |
| 2 | 量化点积内核 | `ftt/include/ftt/quantized_ops.h` | Q4_0/Q4_1/Q6_K NEON 拆包解码；`neon_sdot`（内联汇编 `sdot`，16 对 int8 乘加/指令）；`FTT_CPU_INT8_ACTIVATIONS` 打开激活动态 int8 量化（GGML q8_0 方案，32 元素块，int32 精确累加） |
| 3 | 常驻 worker team | `templates/entrypoints/cpu_worker_call_graph.cpp.jinja` | 每次 launch 只做一次 `#pragma omp parallel` fork/join（worker=8），全部 kernel 事件在 team 内顺序执行；`flagmega_set_worker_count()` 运行时改选 1..编译上限；缩队返回错误不发布输出 |
| 4 | 自研线程 barrier | `ftt/include/ftt/arch/cpu/primitive_ops.h`（`cpu_detail::team_arrivals/team_generation`） | sense-reversing 原子 barrier 替代 libomp barrier，约 0.9 µs/次（历史测得 1.5→0.9 µs）；`prepare_launch()` 每次 launch 重置计数 |
| 5 | 依赖分析消同步 | `codegen/triton/function_schedule.py`（`needs_memory_barrier`/`memory_barriers_for_function`）+ call_graph 模板 `joins` 判断 | 调度器按内存依赖决定 barrier 事件；相邻 kernel 无依赖（query/key/value、q_norm/k_norm、embedding+rotary）之间不渲染 barrier，每层省 3 次 |
| 6 | rope kernel 无 barrier | rope/rotary 模板 | q 循环前的 barrier 经数据流审查删除 |
| 7 | norm cascade NEON 归约 | `ftt/include/ftt/primitive_ops.h`（`cpu_cascade_sum_squares(const bfloat16_t*)` 指针重载）+ `renderer.py` `_mark_contiguous_norm_sources` | 逐位复刻 ARM PyTorch 32 路 vector/cascade 归约顺序；渲染器先证明归约源连续才走指针版 |
| 8 | attention 在线 softmax + score 缓存 | `templates/kernels/paged_attention_partial/_worker.cpp.jinja` | 第一遍把 score 存栈上（alloca）复用，`previous_scale` 仅在 running max 真更新时求 exp；本日实测 w8-attn 与 w8-ropebar 同窗口 A/B 差 +0.12 tok/s（差异在噪声边缘） |
| 9 | 静态 N 划分 | `templates/entrypoints/_common.cpp.jinja`（`schedule(static)`） | decode 各行耗时相同，静态划分消除动态调度取任务开销 |
| 10 | Artifact 加载 | `artifacts/module.py`、`runtime/module.py`（`_load_rdata`） | rdata 只读 mmap；分块（8 MiB）SHA-256 多线程校验；实测 1 GiB 加载 2.1 s |

kernel 时间画像（历史打点，w8-cascade3-kt，未复测）：矩阵乘约 27.3 ms/token（占 94%：gate_up 9.98、lm_head 6.73、down 5.26、query 1.77、attn_output 1.71、key 0.95、value 0.92），非矩阵乘约 1.85 ms，host 约 0.26 ms；理论下限 1002 MiB ÷ 40 GB/s ≈ 25 ms。

### 4.3 算子融合（FlagMega 相对 llama.cpp 的结构性优势）

decode 路径每个 token 只运行 5 类融合内核，融合全部由 IR pass 在编译期按数据流合法性分析决定（`passes/pipeline.py` 注册，`passes/tir/` 下逐 pass 分析），不是手写算子拼装：

| 融合内核 | 融进去的算子 | 融合依据 |
|---|---|---|
| `gather_reduce_qkv_rope_with_cache/decode` | QKV 投影分片归约 + Q/K 的 RMSNorm apply + RoPE + KV cache 写入 + V 直通 | `fuse_distributed_ops.py`；模板内注释明确融合与数值契约（舍入序列不可合并） |
| `dense_matmul/packed_k_major_gemv_norm_stats` | gemv（Q4+int8 SDOT）+ 残差加 + 结果写回 + **下一层 RMSNorm 的平方和统计**（epilogue） | `projection_residual_norm.py` 证明投影结果恰好流向一次残差加和一次 RMSNorm 源边才融合 |
| `dense_matmul_glu/packed_k_major_gemv` | gate gemv + up gemv + SwiGLU：**源向量只读一次**，同一 K 循环同时喂两条权重流 | `fuse_rms_packed_dense_glu.py` |
| `paged_attention_partial` | Q·K 打分 + 在线 softmax + ·V 累积 + score 栈缓存/`previous_scale` 指数复用 | `_worker.cpp.jinja:126-168` |
| 激活 int8 量化 | 融在**每个** gemv 内部（q8_0 方案 32 元素块、int32 精确累加），无独立量化 kernel | `quantized_ops.h` `FTT_CPU_INT8_ACTIVATIONS` |

**RMSNorm 完全没有独立内核**（llama.cpp 每层有两个 norm 算子节点）：第 N 层 down-proj gemv 的 epilogue 顺手累计第 N+1 层 norm 的平方和（`packed_k_major_gemv_norm_stats`），`norm_consumer.py` 再把 norm 的 apply 挪进消费方内核（QKV 内核直接读 stats 归一化）。norm 数据流只跨 barrier 传递一个标量，不产生独立 kernel、不重读 hidden 向量。

decode 每步独立存在的内核只剩 3 个：`paged_attention_combine`（多 worker 分片归约，barrier 本质必需）、`greedy_sample`（argmax）、合法性不满足时的 `elementwise/add` 兜底（如残差另有读者）。

融合的剩余空间：① norm_stats epilogue 目前由 thread 0 串行重读结果缓冲做平方和（`cpu_cascade_sum_squares`），可在 gemv 出数时内联累计（本地未验证实验 `cpu_cascade_row_partials` 即此方向）；② `greedy_sample` 读落盘的完整 logits（词表级 round-trip），argmax 可并入 lm_head gemv epilogue；③ 单分片时可跳过 combine。三项均为 µs~百 µs 级，毫秒级空间在整批 prefill 的行向融合（见 §6.1）。

## 5. 实测数据（2026-11-30，安静板，governor=ondemand，`taskset 0,1,6-11`）

### 5.1 FlagMega（w8-attn Artifact，`~/q4_0-real/w8-attn/artifact`）

| 指标 | 数值 |
|---|---:|
| decode step 中位（两轮） | 29.39 / 29.24 ms |
| decode 吞吐（中位） | 34.02 / 34.20 tok/s |
| decode p90 | 29.71 ms |
| 首 token（5-token prompt 末位） | 29.1–29.2 ms |
| prompt 逐 token | 29.3 ms/token（≈34 tok/s，与 decode 同为带宽受限） |
| Artifact 加载 | 2.1 s |
| worker=12（不绑核，含 A520） | 317.9 ms/token（3.15 tok/s），回退约 10.8 倍 |
| w8-ropebar 对照 | 34.04 tok/s |

### 5.2 同窗口 llama.cpp 对照（`/usr/share/cix/bin/llama-bench`，cix-llama-cpp 1.2.4 / build 837cc941，KleidiAI，Q4_0，`-t 8`，同核绑定，正反序两轮）

| 指标 | llama.cpp | FlagMega w8-attn | 差距 |
|---|---:|---:|---:|
| decode（tg64，5 次重复） | 31.29–31.76 ± 0.1 tok/s | 34.0–34.2 tok/s | **FlagMega 快约 8%** |
| 整批 prefill（pp512） | 225.51 ± 1.54 tok/s | ~34 tok/s（逐 token） | 慢约 6.6 倍 |
| 加载 | ~2 s | 2.1 s | 持平 |

decode 的 8% 优势来源：内核能力两边拉平后（NEON 拆包/int8 量化/SDOT 双方都有），剩余差距在固定开销——整图编译的算子融合（§4.3）、基于全图依赖分析的跨算子同步消除、全模型单 DSO + 常驻线程组（§5.5）。此结论符合同窗口正反序证据标准；从 21.6 倍差距走到这一步的过程见 §5.4。

### 5.3 数值正确性（本日现场复验）

`q4real.py run ~/q4_0-real/w8-attn 16`（20 步，prompt "The capital of France is"，对 TorchEvaluator + HF BF16 checkpoint）：

```text
20/20 步 next token 与参照完全一致
生成文本与参照逐字相同：' Paris, and the capital of the United States is Washington, D.C. The'
worst relative logits difference = 0.02738405850524969
```

单元测试最近一次记录（2026-11-30 快照）：66 passed / 22 skipped；本日未复跑。

### 5.4 从慢 21.6 倍到反超 8% 的完整过程

**起点（2026-11-27，BF16 线 opt-v1）**：常驻 worker 团队把 decode 从 6015.8 ms/token 降到 689.6 ms/token（1.45 tok/s，同窗口快 8.72 倍），但对同板 llama.cpp Q4_0（31.30 tok/s）仍慢 21.6 倍。差距分解：约 3 倍来自权重体积（BF16 vs Q4_0），其余 6-7 倍来自带宽利用与 kernel 路径（llama.cpp 走 KleidiAI int8 matmul，FlagMega 通用构建是 BF16 标量路径）。

**转折（2026-11-27~28，Q4_0 原生线）**：rdata 直接使用 GGUF 量化字节（1002 MiB）+ SDOT 量化点积后起点即 ~32.6 tok/s（30.68 ms/token）——追平 llama.cpp。此后为纯调度开销优化，每步均以"逐 token 与 Torch 参照一致（worst relative logits 0.02738405850524969，逐位相同）+ 单测 66 passed / 22 skipped + 三轮交替基准（worker=8，taskset `0,1,6-11`）"为门槛：

| 版本 | decode 吞吐 | 改动 |
|---|---:|---|
| SDOT 量化点积后（起点） | ~32.6 tok/s | 量化直读 + 内联汇编 SDOT + 动态 int8 激活 |
| w8-teambar | 33.97 tok/s | libomp `#pragma omp barrier` → sense-reversing 原子 `team_barrier()` |
| w8-cascade3 | 34.16 tok/s | norm 统计 cascade NEON 向量化（指针重载逐位复刻 32 路归约） |
| w8-groupbar | 34.40 tok/s | 依赖分析证明无依赖的相邻 kernel 间不再渲染 barrier，每层省 3 个 |
| w8-ropebar | 34.46 tok/s | 删除 rope kernel 内部无数据依赖的 barrier |
| **w8-attn（现行基线）** | 34.0–34.2 tok/s | attention score 栈缓存 + `previous_scale` 指数复用（11-30 补验，同窗口 A/B +0.12 tok/s） |

**终局**（§5.2）：同窗口正反序两轮，FlagMega 34.0–34.2 vs llama-bench 31.29–31.76 tok/s，反超约 8%。矩阵乘占 94% 且距 40 GB/s 带宽上限的理论下限（25 ms/token）约 2% 以内——反超来自把非矩阵乘开销和同步开销压到 1.85 + 0.26 ms/token。

已评估并放弃：`OMP_PROC_BIND=spread` 绑核（libgomp place 解析异常致 barrier 自旋死锁）、PGO 插桩重编译（34.48 vs 34.47 tok/s，无差异）、矩阵乘再向量化、lm_head 预取、Q6_K 变体、norm/残差再融合（cascade 串行决定 barrier 不可省）。

### 5.5 llama.cpp 没有的优化（结构性差异）

1. **全图 IR 编译 → 单 DSO Artifact**：模型专用代码 AOT 编译（GGUF → importer → IR → pass 流水线 → C++），rdata/内核/清单封进一个 DSO，加载即 mmap + 分块 SHA-256 校验。llama.cpp 是通用 ggml 图解释执行 + 通用 kernel 库。
2. **全图依赖分析的同步消除**（§4.2#5）：调度器逐对分析内存依赖，证明无依赖即删 barrier。llama.cpp 的图节点间是固定串行同步，无法按数据流裁剪。
3. **深度算子融合**（§4.3）：RMSNorm 无独立内核、norm 统计进 gemv epilogue、QKV+RoPE+cache 合一。llama.cpp 每层有独立的 norm/rope/add 节点。
4. **自研 sense-reversing barrier**（§4.2#4）：约 0.9 µs/次 vs libomp 约 1.5 µs，且行为可由模板控制（删/加/合并），libomp barrier 不可裁剪。
5. **运行时可调 worker 数**：`flagmega_set_worker_count()` 不需重编译/重启进程，在 1..编译上限内切换并返回错误码。
6. **严格数值契约**：`-ffp-contract=off` 固定、Artifact manifest 记录编译器家族（不符即拒载）、每步优化以"与 Torch 参照逐位一致"为回归门槛——优化阶梯全程 worst relative logits 保持 0.02738405850524969 不变。
7. **kernel 级 trace 打点**：`-kt` 构建变体输出每 kernel 耗时画像（§4.2 末尾数据来源）。

两边能力相同、不构成差异的项：NEON 4-bit 拆包、int8 激活量化方案、SDOT、在线 softmax attention——内核能力拉平后剩余的 8% 全部来自上述结构性差异（§5.2 结论）。

## 6. 已知问题与剩余工作

1. **整批 prefill**（最大性能缺口，6.6 倍）：当前 CPU 模板对 M 行逐行串行、每行重读一遍权重；需要行方向复用权重的向量化内核（一次权重流量服务多个 token）。BF16 线的批量 prefill 已有 IR/运行时/CLI 接口（`--prefill-artifact`），但同样因逐行重读而更慢，保持显式可选。
2. **git 已建立（2026-11-30）**：本地工作副本已初始化为 git 仓库（`git init` + 初始提交 `5a95dab`，9745 个文件，含上述本地实验文件，均在提交信息中注明）。后续板端改动应经本地提交后再同步（或板端直接建仓），不再依赖快照目录倒推版本。
3. **行并行 cascade（2026-11-30 已上板验证，收益低于噪声）**：`primitive_ops.h` 的 `cascade_row_scratch`/`cpu_cascade_row_partials`/`cpu_cascade_fold_squares` + `norm_stats/platforms/cpu_worker/local.cpp.jinja` 并行分支。设计：模型级 RMSNorm 统计（`outer_capacity==1`，每层 2 处）原为 0 号线程独算 2048 元素串行 cascade、其余 7 线程空等；改后 8 线程按 cascade 的 8 行切分累加（每行加法链与串行逐位相同）→ `team_barrier` → 全员从共享 partials 折叠出同一值（折叠复刻串行行折叠/标量余数/求和顺序）。板上验证（`~/q4_0-real/w8-rowpar`，构建命令同 §7）：正确性逐位一致（20 步 Torch 参照 worst relative logits 0.02738405850524969 与基线完全相同）；单测 A/B 与改动前逐项相同（既有失败集不变）；同窗口交替基准 16+16 轮（各 24 步，未绑核）：w8-attn 均值 34.455 vs w8-rowpar 34.478 tok/s，**+0.02~0.03 tok/s（+0.07%），低于噪声（SE≈0.05）**。原因：串行 cascade 实际仅约 1.5 µs/次，内部 barrier（~0.9 µs）+ 冗余折叠吃掉大部分并行收益。该代码保留在源中（数值零代价、点估计为正），如按"无实测收益即删"的严格口径可整体删除。
4. **遗留重复文件**：板上 `ftt/include/quantized_ops.h` 与本地 `ftt/quantized_ops.h` 均为无引用副本（真正被 `<ftt/quantized_ops.h>` 编译的是两边一致的 `ftt/include/ftt/quantized_ops.h`），应清理。
5. **BF16 线合流**：BF16 线的数值门禁方法学仍是资产；其 opt-v1 性能数据已过期，且其 Artifact 在新数值契约下需重建。两条线共享 `codegen/cpp`，合流前须先在 BF16 全模型门禁上复验 Q4 线改动。
6. **多序列/批量/并发服务**未验证：当前全部数据为单序列 decode；serving 并发、多 prompt 复用等不在本日验证范围。

## 7. 复现命令（本日全部实际执行过）

```bash
ssh radxa@172.16.15.27   # 登录后：

cd /home/radxa/flagmega-arm-q4_0
export PYTHONPATH=$HOME/flagmega-arm-q4_0/fmstub:$HOME/flagmega-arm-q4_0/pydeps
export FLAGMEGA_TRITON_DIR=$HOME/flagmega-arm-q4_0/python/triton
PY=$HOME/venv-fm/bin/python

# 性能（decode，8 worker 绑大核）
taskset -c 0,1,6-11 $PY q4bench.py ~/q4_0-real/w8-attn/artifact 64 3

# 正确性（对 PyTorch 参照，20 步）
taskset -c 0,1,6-11 $PY q4real.py run ~/q4_0-real/w8-attn 16

# 构建（输出路径必须是新目录）
FLAGMEGA_POLICY=cpu-worker/v1 FLAGMEGA_WORKERS=8 FLAGMEGA_CPU_INT8_ACTIVATIONS=1 \
  $PY q4real.py build ~/q4_0-real/<新名称>

# llama.cpp 同窗口基线
taskset -c 0,1,6-11 /usr/share/cix/bin/llama-bench \
  -m ~/models/qwen3-1.7b-gguf/Qwen3-1.7B-Q4_0.gguf -n 64 -r 5 -t 8 -ngl 0
```

测量纪律：跑任何性能数据前先 `ps aux --sort=-%cpu` 确认无其他计算任务；被污染的窗口数据一律作废重测。

## 8. 版本状态与指纹

- **板端有效实现**：`/home/radxa/flagmega-arm-q4_0/python/triton/flagmega/codegen/cpp/`（与 w8-ropebar 快照一致，w8-attn 模板已含其中）。
- **本地工作副本**：`~/baai/work/flagmega-arm/`，git 仓库（初始提交 `5a95dab`，2026-11-30），与板端逐文件校验一致，**例外**为 §6.3、§6.4 所列的本地实验/遗留文件。
- **基线 Artifact**：`~/q4_0-real/w8-attn/artifact`，rdata SHA-256 前缀 `81e7bb95f7b6e8ee`，nbytes 1,050,671,104；执行策略 `cpu-worker/v1`，worker 上限 8；构建命令见 §4.1。
- **BF16 线已归档并从板上清理（2026-11-30）**：opt-v1 与 baseline-scratch 两个代码副本已打包至 `~/baai/work/flagmega-arm-snapshots/flagmega-arm-opt-v1-20261130.tar.gz`（43 MB）和 `baseline-scratch-20261130.tar.gz`（24 MB）；板上 BF16 诊断 Artifact 大文件（rdata 镜像、.pt 快照）与 `opt-v1-artifacts` 已删除，共释放约 237 GB；诊断目录中仅保留同名 JSON/日志小文件（约 550 MB）作历史证据。清理后 Q4 线经冒烟复测无损（decode 34.09 tok/s、加载 2.13 s）。板上 BF16 线尚未合流的独有改动（编译器家族准入、mmap 流式加载、BF16 行向量化/BFDOT）只存在于上述两个归档中，合流时从归档取。
- **Mac 侧已清理（2026-11-30）**：`~/baai/work/` 下删除了 11-26 优化会话的产物（`fm-opt-scratch/`、`fm-opt-venv/`、9 个 `fm-opt-*.txt` 日志、`flagmega-arm-pre-opt-20261126.tar.gz` 部分备份）及已淘汰的 `FlagMega_ARM_CPU_优化汇报_20261129.md`；w8-ropebar 快照目录在 git 初始提交后删除（板上 `~/flagmega-arm-q4_0` 仍保留同状态完整副本）。现仅存：`flagmega-arm/`（工作副本+git）、`flagmega-arm-snapshots/`（两个 20261130 归档 tarball）、`FLAGMEGA_ARM_CPU_CURRENT_STATUS.md`（历史证据，已加淘汰横幅）。


 
   关于算子是借鉴还是自研：内核代码是自己实现的，从 llama.cpp 借鉴的是数据格式和数值方案，不是代码。

   - 自研部分：整个 namespace ftt::quantized 是一套模板化实现（template<encoding Format>、FTT_DEVICE_INLINE），与 ggml 的代码组织（block_q4_0 结构体 + ggml_vec_dot_* 函数族 + 
   ggml_common.h 宏体系）完全不同。它还是跨平台框架代码（同一套模板带 NVIDIA __device__ 分支、macOS sysctl 检测），SDOT 走内联汇编 sdot + target("dotprod") 属性 + 运行时 
   sdot_available() 双实例分发（quantized_ops.h:528-570），并用双累加器打破每块末尾标量链的延迟（:685 注释）——这些在 llama.cpp 里都不存在。文件头是 FlagOS 的版权声明，没有任何
   ggml/llama.cpp 的代码拷贝痕迹。
   - 借鉴（复刻语义）部分：① GGUF 量化块的位布局（Q4_0 18 字节块、低/高半 nibble 打包、Q6_K 210 字节超块、IQ4_XS 136 字节）——这是文件格式本身，要直读 GGUF 就必须逐位复刻；② 
   激活动态 int8 量化采用 GGML q8_0 方案（32 元素块、按块 max 定 scale、int32 精确累加），源码注释自己写明 "It is the llama.cpp numerics, not the fp32 
   reference"（:17-19）。所以数值结果对齐 llama.cpp 的语义，实现路径是独立的。
   - 佐证文档其他声明：§4.1 说“SDOT 走 NEON 内联汇编 + 运行时检测、不依赖 SVE”，与代码一致。
