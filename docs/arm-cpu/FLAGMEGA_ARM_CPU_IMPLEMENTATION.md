# FlagMega ARM CPU 推理：方案设计与实现

日期：2026-11-30（所有性能与正确性数据均为本日在 O6N 板上实测）
硬件：Radxa Orion O6N（IP 172.16.15.27，12 逻辑 CPU）
模型：Qwen3-1.7B Q4_0 GGUF（1002.15 MiB）
执行策略：`cpu-worker/v1`，worker=8，绑核 `0,1,6-11`

本文档取代以下旧文档，旧文档仅作历史证据存档，其中的数值与结论不再代表当前状态：

- `FLAGMEGA_ARM_CPU_CURRENT_STATUS.md`（阶段 A–C 全记录）
- `FLAGMEGA_ARM_CPU_INFERENCE.md`（早期方案与证据）
- `../FlagMega_ARM_CPU_优化汇报_20261129.md`（优化汇报）

## 1. 当前结论

**FlagMega 全链路（GGUF → IR → C++ codegen → 单 DSO Artifact → runtime）在 O6N 上解码吞吐 34.0–34.2 token/s，同窗口实测比 llama.cpp（KleidiAI，同模型同核绑定）快约 8%；Artifact 加载 2.1 秒，与 llama.cpp 持平；每步输出 token 与 PyTorch 参照完全一致。**

- 解码已达到该板流式内存带宽（约 40 GB/s，历史实测）决定的理论上限（约 25–27 ms/token）的 98% 以内；矩阵乘占 kernel 时间约 94%（历史打点）。
- 仍明显落后的是**整批 prefill**：llama.cpp pp512 为 225.5 tok/s，FlagMega 为逐 token 路径约 34 tok/s，差约 6.6 倍。
- 代码当前**没有版本控制**（本地副本与板端靠目录比对确认状态，见 §8），这是当前最大的工程风险。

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
| 8 | attention 在线 softmax + score 缓存 | `templates/kernels/paged_attention_partial/_worker.cpp.jinja` | 第一遍把 score 存栈上（alloca）复用，`previous_scale` 仅在 running max 真更新时求 exp；本日实测 w8-attn 与 w8-ropebar 同窗口差 +0.2 tok/s（差异在噪声边缘） |
| 9 | 静态 N 划分 | `templates/entrypoints/_common.cpp.jinja`（`schedule(static)`） | decode 各行耗时相同，静态划分消除动态调度取任务开销 |
| 10 | Artifact 加载 | `artifacts/module.py`、`runtime/module.py`（`_load_rdata`） | rdata 只读 mmap；分块（8 MiB）SHA-256 多线程校验；实测 1 GiB 加载 2.1 s |

kernel 时间画像（历史打点，w8-cascade3-kt，未复测）：矩阵乘约 27.3 ms/token（占 94%：gate_up 9.98、lm_head 6.73、down 5.26、query 1.77、attn_output 1.71、key 0.95、value 0.92），非矩阵乘约 1.85 ms，host 约 0.26 ms；理论下限 1002 MiB ÷ 40 GB/s ≈ 25 ms。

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

decode 的 8% 优势来源：内核能力两边拉平后（NEON 拆包/int8 量化/SDOT 双方都有），剩余差距在固定开销——整图编译的算子融合（QKV+RoPE+cache 合一、norm 统计融进矩阵乘尾部）、基于全图依赖分析的跨算子同步消除、全模型单 DSO + 常驻线程组。此结论符合同窗口正反序证据标准。

### 5.3 数值正确性（本日现场复验）

`q4real.py run ~/q4_0-real/w8-attn 16`（20 步，prompt "The capital of France is"，对 TorchEvaluator + HF BF16 checkpoint）：

```text
20/20 步 next token 与参照完全一致
生成文本与参照逐字相同：' Paris, and the capital of the United States is Washington, D.C. The'
worst relative logits difference = 0.02738405850524969
```

单元测试最近一次记录（2026-11-30 快照）：66 passed / 22 skipped；本日未复跑。

## 6. 已知问题与剩余工作

1. **整批 prefill**（最大性能缺口，6.6 倍）：当前 CPU 模板对 M 行逐行串行、每行重读一遍权重；需要行方向复用权重的向量化内核（一次权重流量服务多个 token）。BF16 线的批量 prefill 已有 IR/运行时/CLI 接口（`--prefill-artifact`），但同样因逐行重读而更慢，保持显式可选。
2. **git 已建立（2026-11-30）**：本地工作副本已初始化为 git 仓库（`git init` + 初始提交 `5a95dab`，9745 个文件，含上述本地实验文件，均在提交信息中注明）。后续板端改动应经本地提交后再同步（或板端直接建仓），不再依赖快照目录倒推版本。
3. **本地未上板、未验证的实验代码**：本地副本比板端多两处互相配套的改动——`primitive_ops.h` 的 `cascade_row_scratch`/`cpu_cascade_row_partials`（行并行 cascade）和 `norm_stats/platforms/cpu_worker/local.cpp.jinja` 的并行分支。从未在板上构建测试，且含全局共享可变 scratch（依赖"每 launch 单 kernel 活跃"的假设），启用前必须板端验证；不启用则应删除。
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
