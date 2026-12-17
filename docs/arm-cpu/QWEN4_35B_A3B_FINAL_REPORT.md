# Qwen4-35B-A3B 在 Radxa Orion O6N（CIX CD8180）CPU 上的推理优化——最终结果报告

> 日期：2026-12-16 ｜ 分支：`arm-cpu-qwen4-moe`（自 `arm-cpu-qwen35-moe` 延续开发）
> 数据均为 llama-bench 进程内实测（目标口径），每项 ≥2 轮全报，含完整环境与复现命令。

---

## 1. 摘要

| 指标 | 文章目标 | llama.cpp 原生基线 | **最终结果（实测）** | vs 目标 | vs 基线 |
|---|---|---|---|---|---|
| pp512（prefill） | 62.16 | 53.72 ± 0.83 | **65.95 / 66.16 / 65.51**（±0.02，3 轮） | **+5.3~6.5% 达标** | +22.7% |
| tg128（decode） | 13.91 | 12.16 | **14.28 / 14.30 / 14.31**（±0.00–0.01，3 轮全报） | **+2.7~2.9% 达标** | +17.4~17.7% |

**两项硬目标全部达成**（llama-bench 进程内口径，分块 A/B 协议，同场对照 k13 = pp512 64.5~64.9 / tg128 13.56~13.65）。

**技术路线一句话**：不修改 llama.cpp 一行代码，以 ggml-flagos provider 在 llama-bench 进程内把 qwen4exp 整图桥接给 FlagMega 编译化执行（decode m=1 + prefill 多程序），权重单份 rdata 池（18.74GiB）POPULATE_READ 全驻留；k15 追加 opt-in 融合（hc_norm 三核链 + gate·scale 五站点链各并成单核，数值逐位一致）。

**正确性**：P3 分进程逐位数值门 PASS（k13 vs k15，logits 与 GDN recurrent 状态在 step 8/16/32 全部 `torch.equal`）。
**稳定性**：decode launch median 69ms / min 68ms / p90 69ms，三轮零尖峰，轮内 σ ±0.00–0.01。

---

## 2. 目标与测量口径

- **目标来源**：Cix 微信文章（同芯片同模型第三方实测）：pp512 = 62.16、tg128 = 13.91，明确要求 llama-bench 进程内口径。
- **基线**：llama.cpp 原生 build-kai（clang-19 + KleidiAI，8 大核 dotprod/i8mm/bf16/SVE2）：pp512 53.72 ± 0.83、tg128 12.16。（更早引用的 45.22/12.16 为旧 gcc 无 KleidiAI 构建，已作废。）
- **硬件**：Radxa Orion O6N（CIX CD8180）：8× Cortex-A720 @ 2.6GHz、30GB 物理内存、NVMe ext4、内核 6.6.89-3-sky1；跑批统一 `taskset -c 0,1,6-11`（8 个 A720 大核）。
- **模型**：Qwen4-35B-A3B-Q4_0.gguf（llama.cpp `qwen4exp`，29.95GiB，41 层 = 30 GDN 线性注意力 + 10 全注意力）。
- **测量协议**：
  ```sh
  B=~/clean/llama.cpp-qwen4/build-kai/bin
  export GGML_BACKEND_PATH=~/clean/ggml-flagos-fm/build/bin/libggml-flagos.so
  export FLAGMEGA_RT_LIBRARY=~/qwen4-work/ggml4k9/libflagmega_rt.so
  export FLAGOS_CPU_AARCH64_FM_MANIFEST=~/qwen4-work/ggml4k15/ggml-cpu.manifest
  export FLAGOS_CPU_AARCH64_SHARE_MAP=<manifest 内声明路径>
  export FLAGOS_CPU_AARCH64_POOL=file FTT_MOE_SCHEDULE=slot FTT_PREFILL_RELAXED=1
  export OMP_WAIT_POLICY=passive FLAGOS_CPU_AARCH64_RDATA_POPULATE=1 FTT_PF_BYTES=32768
  export FTT_MOE_TAIL=15 FTT_CPU_BALANCE_TAIL=15
  taskset -c 0,1,6-11 $B/llama-bench -m Qwen4-35B-A3B-Q4_0.gguf -ngl 99 \
    -ot ".*=FlagOS:CPU-AArch64:0" -fa on -ctk bf16 -ctv bf16 -t 8 -r 3 -o md \
    -p 512 -n 0     # pp512；tg128 用 -p 0 -n 128
  ```
  - 每项 ≥2 轮全报（含回归、平局）；数值门分进程（P3）；同版本 A/B 硬链 rdata 同一 inode（P2），**跨 rdata 版本对照（k13 vs k15）用分块清缓存协议**（每块先 `POSIX_FADV_DONTNEED` 清对方 rdata，见 §3）。
  - artifact = `~/qwen4-work/ggml4k15/`（k15 = k13 基础 + opt-in 融合 `--fused-hc-norm`，见 §5）。

---

## 3. 最终数据（2026-12-16 定版复测，k15 工件，分块 A/B 协议）

协议：每块先 `POSIX_FADV_DONTNEED` 清掉对照版本 rdata 页缓存再进场（块间驻留实测 0%→100%），1 次 pp512 热身后 3 轮 pp512/tg128 交替；pp WILLNEED=1 / tg WILLNEED=0（N8），tg 开 launch trace（P4）。同场对照臂 = k13（融合前最优）。

### 3.1 pp512（prefill，3 轮）

| 轮 | k15 | k13（同场对照） |
|---|---|---|
| 1 | 65.95 ± 0.02 | 64.55 ± 0.50 |
| 2 | 66.16 ± 0.02 | 64.50 ± 0.29 |
| 3 | 65.51 ± 0.02 | 64.90 ± 0.14 |

三轮收敛（±0.02），**超过 62.16 目标 +5.3~6.5%**。历史轨迹：2026-12-13 定版 63.96/63.99（k9）→ k13 复测 64.87/64.88 → k15 65.5~66.2（融合减少每层 kernel 发射数，prefill 同样受益）。

### 3.2 tg128（decode，3 轮全报 + 同场对照）

| 轮 | k15 | launch median/min/p90 | k13（同场对照） | launch median/min/p90 |
|---|---|---|---|---|
| 1 | 14.28 ± 0.01 | 69 / 68 / 69 ms | 13.56 ± 0.21 | 72 / 71 / 72 ms |
| 2 | 14.30 ± 0.00 | 69 / 68 / 69 ms | 13.65 ± 0.02 | 72 / 71 / 72 ms |
| 3 | 14.31 ± 0.01 | 69 / 68 / 69 ms | 13.61 ± 0.03 | 72 / 71 / 73 ms |

**结论：tg128 = 14.28 ~ 14.31，超过 13.91 目标 +2.7~2.9%，超 llama.cpp 原生基线（12.16）+17.4~17.7%。** 中间态 k14（仅 hc_norm 融合，非分块协议）13.74~13.85、median 70~71ms——两级归因：hc_norm 融合 −1.5~2ms/步，hc_gate_scale 融合再 −1~2ms/步。

- launch 级稳定性：median 69ms / min 68 / p90 69，三轮零尖峰；轮内 σ ±0.00–0.01（k13 为 ±0.02–0.21）。
- 72.6ms/步归因（T12，k12 态）中"norms/casts/glu 胶水 ~5ms"的逃逸链大头已被 T13 融合吃掉（72→69ms）；GEMV 部分仍全部贴 ~41GB/s 内存带宽墙。**T12 当时的"硬件天花板 ≈13.8~14.0"以胶水不可动为前提，已被 k15 实测修正**；纯权重流量意义上的天花板仍然成立。

### 3.3 数值正确性（P3 门，分进程）

k13 与 k15 各自独立进程、相同输入（33 步、seed 7），dump step 8/16/32 的 logits 与 `gdn_state.recurrent`：

```
gdn8/gdn16/gdn32: equal    logits8/logits16/logits32: equal    → P3 GATE PASS
```

融合链的三处 bf16 舍入边界（sigmoid→store_as→×2→store_as→外积→store_as）逐位复现旧多核链，另有算子级单测 rtol=0/atol=0 全过。历史门记录：k12 vs k13 逐位一致；decode logits 与独立产物逐位一致；prefill512 argmax 全 220 token 一致；MoE 动态尾（TAIL）对 0/15/25 三档 bitwise 一致。

---

## 4. 系统架构

```
llama-bench（llama.cpp build-kai，主进程，未改库）
  │ GGML_BACKEND_PATH=libggml-flagos.so        ← provider 以 dlopen 注入
  │ -ot ".*=FlagOS:CPU-AArch64:0"              ← qwen4exp 整图路由给 provider
  ▼
ggml-flagos provider（独立代码库，全新代码）
  │  识别主干图形状 → 重放为 FlagMega 程序；PLE n-gram 行按需从 GGUF gather
  │  FLAGMEGA_RT_LIBRARY / FM_MANIFEST / SHARE_MAP
  ▼
FlagMega runtime（进程内，libflagmega_rt.so）
  │  decode m=1 + prefill512/128/32/8 五个程序
  ▼
rdata 权重池 18.74GiB（decode/prefill 硬链共享同一 inode）
   + MADV_POPULATE_READ 同步全驻留（加载即读盘+建页表，运行期零缺页）
```

**三条设计原则**：
1. **llama.cpp 零修改**：build-kai 只是编译配置（clang-19 + KleidiAI）；provider 走 GGML_BACKEND_PATH 官方后端加载机制。
2. **权重一份**：rdata 池全模型共享（10.7GiB PLE n-gram 表留在 GGUF 文件内由 host 按行取，不占 rdata）——这是 18.74GiB < 30GiB 内存、全驻留可行的前提。
3. **序列状态一份**：KV cache / GDN 状态仍由 llama.cpp 原生管理，provider 只做计算桥接。

---

## 5. 优化历程（tg128 台阶：12.03 → 14.31）

| 阶段 | tg128（进程内，多轮） | 关键手段 |
|---|---|---|
| 独立 k6（起点参照） | 8.3 ~ 12.7（随缓存态波动，max 尖峰 306–866ms） | Q6_K 标量核 |
| 独立 k9 | 13.06 / 13.09–13.13 | T4：logits GEMV Q6_K 四行分组 `dot_rows<q6_k,4>` |
| k11（PLE 在 rdata） | 12.59 / 11.84 / 12.01 | 页缓存战争期（PLE 表与专家页互逐，N7/N8 归因） |
| k12（PLE 外置 GGUF） | 13.08 / 13.21 / 13.27 | rdata 降到 18.74G，全驻留可行 |
| k12 + T9 POPULATE | 13.64 / 13.61 / 13.68 | **+0.4~0.6，且消除全部尖峰** |
| + T10 PF 32KiB | **13.73** | +0.1（预取距离扫描定版 32KiB） |
| k13 = + T11 TAIL15 | 13.69 / 13.69（专项 A/B +0.13） | routed 专家 slot 头 + 跨专家动态尾 |
| k13 定版复测（12-16 早） | 13.64 / 13.66 / 13.69 / 13.72 | T12 归因：GEMV 贴带宽墙，胶水 ~5ms 待融合 |
| k14 = hc_norm 融合（opt-in） | 13.74 / 13.84 / 13.85（非分块协议） | T13 第一级：norm_apply `wider_parameters`，median 72→70~71ms |
| **最终 k15 = + hc_gate_scale 融合** | **14.28 / 14.30 / 14.31**（分块协议，同场 k13 = 13.56~13.65） | **T13 第二级：新算子五站点链单核化，median →69ms；本报告 §3.2 定版** |

**有效优化项一览**（每项一行，完整数据见优化决策日志）：

| # | 手段 | 效果 |
|---|---|---|
| T1 | FTT_PREFILL_RELAXED=1（tile-owner 运行时开关） | 独立 prefill 29.4 → 64.4 |
| T2 | FTT_MOE_SCHEDULE=slot（专家槽位调度） | decode 稳态基座 |
| T3 | PLE gather 定向 WILLNEED 预取 | prefill 8192 冷行异步化 |
| T4 | `dot_rows<q6_k,4>` logits 四行分组 | k9，本轮最大计算优化（独立 13.06） |
| T5/T10 | FTT_PF_BYTES 预取距离 8K→32K | +0.1 |
| T6 | OMP_WAIT_POLICY=passive | 进程内 decode 收益 |
| T7 | manifest/share_map 修复 | 此前测到的是假数据（provider 静默回退） |
| T8 | pp→tg 交替收敛协议 | pp512 定版 63.96/63.99 |
| T9 | provider 端 MADV_POPULATE_READ 全驻留 | **+0.4~0.6 + 消尖峰**（30% 专家页 NVMe 首读与页表填充一并消除） |
| T11 | FTT_MOE_TAIL=15 动态尾（bitwise 安全） | +0.1~0.15 |
| T12 | 全站点归因（72.6ms 分解） | 证明 GEMV 带宽饱和；"天花板 13.8–14.0"后被 T13 修正 |
| **T13** | **hc_norm + hc_gate_scale 融合（opt-in 属性门控，逐位一致）** | **+0.6~0.7（median 72→69ms），tg128 达标的关键一步；pp512 同步 +1** |

已验证**不可行/关闭**的方向（完整负结果留档于优化日志 N1–N10）：THP 匿名大页（带宽假设证伪，N9）、tg-only 连续序列（N7/N8）、dot_rows<8>（N6）。hc_norm 链融合曾以"需改 4 处共享编译器契约"被叫停（N10），后按 opt-in 属性门控（默认关、仅 qwen4 importer 显式开启）重启并成功落地（T13）——N10 的等价论证与 solver 失败归因被直接复用。MTP 全量建设仍是通往 15 tok/s 的结构性路线（经济门槛：草稿接受率 p ≥0.875，见可行性报告）。

---

## 6. 代码修改内容

> 分类标准：**共享** = 位于编译器共享路径（`src/flagmega/` 的 IR/算子/规则/pass/codegen/运行时），修改会影响其他模型或其他目标芯片的编译；**新增** = 新文件。新增共享能力对既有模型是纯加法（注册新算子/新模板，不改既有路径）。
> 涉及两层：`arm-cpu-qwen4-moe`（本模型线，自 qwen35-moe 分叉）与基础分支 `arm-cpu-qwen35-moe`（自 main 分叉）。

### 6.1 arm-cpu-qwen4-moe 分支（2026-12-11 ~ 12-13，5 个提交，70 文件 +5066/−165；另有未提交工作树改动）

**（a）修改的编译器共享代码（30 个 `src/flagmega` 下修改文件）**

| 文件 | 改动内容 | 对其他模型的影响 |
|---|---|---|
| `egraph/graph.py`、`egraph/extractor.py` | runtime_boundary 机制：带 `runtime_only` 元数据的节点在 e-class 合并时视为不透明边界（支撑 k3 hc_norm gamma 冻结） | **零影响**：无该元数据的模型不经过此路径 |
| `passes/constants.py`、`passes/functions/lift_constant_expressions.py` | `runtime_only` 广播豁免常量冻结 | 同上，元数据门控 |
| `ir/functional.py`、`ir/ops/nn/__init__.py` | 注册 PLE 新算子入口 | 加法 |
| `ir/ops/nn/gdn_recurrent_core.py` | 新属性 `output_gate_mode`（默认 "silu" 保持原行为，qwen4 用 "sigmoid"） | **零影响**：默认值即原行为 |
| `codegen/triton/{kernel_call_renderers, lowering, vectorization, candidates/__init__, candidates/simple}.py` | PLE 新算子的 descriptor 生成/向量化/候选支持 | 加法（新算子路径） |
| `codegen/cpp/ftt/include/ftt/quantized_ops.h` | `dot_rows<q6_k,4>` 四行分组核（T4） | 新变体，不替换原路径 |
| `codegen/cpp/templates/`（8 个修改：`entrypoints/_common`、`elementwise/_function`、`dense_matmul/packed_k_major_gemv`、`embedding/decode`、`gdn_recurrent/persistent` ×2、`quantized_moe_decode/gemv`、`block_fp8/simt`） | cpu_worker 内核修正与新变体（MoE C/D tiling、embedding chunks 等，见提交 57ceacd） | **影响所有 cpu-aarch64 目标编译**（受回归测试覆盖） |
| `codegen/triton/kernels/elementwise/_function.py.jinja` | elementwise 模板扩展（ple_gate 挂接） | 加法 |
| `targets/cpu_aarch64.py`、`targets/portable_triton_implementations.py` | 目标注册（PLE 实现/工作区上限） | cpu-aarch64 目标范围 |
| `passes/auto_distributed/policy.py` | solver 策略注册 `nn.ple_gate/ple_convolution/ple_state_slice` | 加法 |
| `importer/checkpoint.py`、`importer/model.py` | GGUF 读取与 qwen4 导入器注册 | 加法 |
| `evaluator/__init__.py`、`runtime/module.py`、`export/ggml_cpu.py` | 求值器/运行时/导出支持 PLE 状态（`qwen4_ple_state` 角色） | 加法 |

**（b）新增代码（35 个新文件）**

- **新增共享能力**（18 个，落 `src/flagmega`，纯加法）：
  - IR 算子：`ir/ops/nn/ple_{convolution, gate, state_slice}.py` + `_ple_state.py`（qwen4 PLE 四算子）
  - CPU 模板：`ple_convolution/persistent`（×2）、`elementwise/ple_gate`（×2 含 cpu_worker）、`elementwise/platforms/cpu_worker/{ple_gate, silu}`、`reduce_sum/slice` 的 cpu_worker 模板
  - Triton 侧：`kernels/elementwise/ple_gate`、`kernels/ple_convolution/{_function, persistent}`
- **模型/项目专属**（17 个）：`importer/qwen4/{__init__, config, gguf, importer}.py`（qwen4exp 图构建——**模型专属**）、`scripts/arm_cpu/qwen4_{compile, probe, prefill_probe, ref}.py`、docs ×3、tests ×9

**（c）工作树改动（k10–k15，2026-12-13 ~ 12-16，随本报告提交）**

| 文件 | 内容 | 门控 |
|---|---|---|
| `codegen/cpp/templates/entrypoints/_common.cpp.jinja`（+23） | `balanced_loop` 宏（快核先完先领尾部迭代） | `FTT_CPU_BALANCE_TAIL`，**默认 0 = 原 static 行为不变** |
| `codegen/cpp/templates/kernels/quantized_moe_decode/.../gemv.cpp.jinja`（+140） | MoE routed 专家 slot 头 + 跨专家原子尾池（T11） | `FTT_MOE_TAIL`，**默认 0 = 行为不变**；0/15/25 三档 bitwise 一致有测 |
| `codegen/cpp/templates/kernels/block_fp8/.../simt.cpp.jinja`（+5） | `static_loop → balanced_loop` 替换 | 同 BALANCE_TAIL 门控 |
| `codegen/cpp/ftt/include/ftt/balanced_loop.h`（新增） | cursor 实现（被上述宏引用） | 新文件 |
| `ir/ops/nn/norm_apply.py` | 新属性 `wider_parameters`（scale/bias 端对齐覆盖归一化轴前维度）+ `round_before_scale`（保 bf16 舍入边界）（T13/k14） | **属性默认 False，False 时不序列化，默认路径零变化** |
| `passes/auto_distributed/norm_providers.py` | scale/bias policies 由 `policies[axis:]` 改端对齐切片 `policies[value.rank - rank:]` | **等秩参数下数学恒等**，仅 wider 节点走新语义 |
| `ir/ops/nn/hc_gate_scale.py` + `ir/functional.py` + `ir/ops/nn/__init__.py` + `passes/auto_distributed/policy.py` + `codegen/triton/candidates/{__init__, simple}.py` + `rules/ftt/vectorize/norm_apply.py` + `targets/portable_triton_implementations.py` | 新算子 `nn.hc_gate_scale` 全链注册（IR/函数式/广播 inference/候选 provider/实现/向量化规则）（T13/k15） | **纯加法**：仅 qwen4 importer 发射该算子 |
| `codegen/triton/kernel_call_renderers.py` + `codegen/triton/kernels/hc_gate_scale/` + `codegen/cpp/templates/kernels/hc_gate_scale/` | hc_gate_scale 渲染器与 Triton/C++ 模板 | 新算子路径 |
| `importer/qwen4/gguf.py` | PLE n-gram 表外置 GGUF（k12：`--ple-table-input`）；hc_norm+gate_scale 融合发射（k14/k15：`--fused-hc-norm`） | **模型专属文件**；两开关默认关闭需显式开启 |
| `scripts/arm_cpu/qwen4_{probe, prefill_probe, compile}.py` | probe 修正（PleTable/feed_ple 等）+ `--fused-hc-norm` 编译入口 | 项目专属 |
| `tests/ir/ops/nn/test_hc_gate_scale.py`、`tests/passes/auto_distributed/test_wider_norm_apply_provider.py`、`tests/importer/test_qwen4_ple_table_input.py`、`tests/ir/ops/nn/test_norm_apply.py`、`tests/integration/auto_vectorize/test_norm.py`、`tests/codegen/cpp/test_native_quantized_kernels.py` | k10–k15 回归测试（含融合算子 rtol=0/atol=0 逐位单测、wider norm_apply solver 测试） | — |
| `scripts/arm_cpu/qwen4_{decode_checks, pagecache_watch, sys_check}.sh/.py` | 板上检查脚本 | 项目专属 |

**（d）本仓库之外**

- **ggml-flagos provider**（板上 `~/clean/ggml-flagos-fm/`，独立代码库，**全新代码**）：主干图识别→程序重放、PLE 行 gather、`ple_willneed` 定向预取、`MADV_POPULATE_READ` 全驻留（T9；改前源码备份 `flagos-cpu-aarch64.cpp.bak-pre-populate-20261216`）。
- **llama.cpp 本体**：零修改。

### 6.2 基础分支 arm-cpu-qwen35-moe（自 main 分叉，2026-11-30 ~ 12-11，30 个提交，165 文件 = 82 修改 + 83 新增）

**（a）修改的编译器共享代码（82 个修改文件，按层分组）**

| 层 | 文件数 | 代表项与内容 |
|---|---|---|
| 编译器管道 | 3 | `compiler.py`、`options.py`、`stages.py` —— 新增 opt-in 编译选项 `execution_policy` / `worker_count` / `weight_quantization`（**默认 None，零行为变化**）与阶段挂接 |
| 共享运行时 | 3 | `runtime/{loader, module, cpp_module}.py` |
| FTT 基础头 | 6 | `ftt.h`、`compiler_defs.h`、`runtime.h`、`shape.h`、`primitive_ops.h`、`quantized_ops.h`（CPU 执行基础设施） |
| 既有内核模板 | ~30 | `dense_matmul`（含 packed_k_major_gemv_norm_stats）、`dense_matmul_glu`、`norm_apply`、`norm_stats`、`paged_attention_{partial, combine}`、`qkv_parallel_linear`（fused SME）、`qkv_rope_with_cache`、`rope`、`rotary_embedding`、`matmul_glu`、`greedy_sample`、`embedding`、`elementwise`、`gather_reduce_add_norm_apply`、`block_fp8`、`distributed_boxing`、`entrypoints/{call_graph, _common}`、`module.cpp` 等 cpu 路径改造 |
| codegen/triton | 8 | `kernel_call_renderers`、`lowering`、`renderer`、`candidates/{dense_matmul, simple}`、`qkv_statistics_renderer`、`microkernels/paged_attention_split` |
| IR 算子 | 7 | `ir/ops/math/_quantized`、`ir/ops/nn/_paged_attention_state`、`ir/ops/ntt/{paged_attention ×3, gather_reduce_qkv_rope_with_cache}` |
| 规则/Pass | 8 | `rules/neutral/{auto_packing, fold_pack_bitcast}`、`rules/ntt/` ×3、`passes/{auto_distributed ×2, functions/post_boundary_pack, interleaved_projection, g3_adapter_inventory}` |
| 打包/导入/目标/服务 | 10 | `artifacts/{module, rdata}.py`（rdata 打包格式）、`importer/{checkpoint, model, qwen3}.py`、`targets/__init__.py`、`serving/{backend, chat_cli}.py` |

**（b）新增代码（83 个新文件）**

- **新增共享能力**（61 个，落 `src/flagmega`）：CPU 执行策略整条线——`ftt/arch/cpu/` 4 个头（`packed_dot`、`packed_int8_dot`、`arch_types`、`primitive_ops`：CPU 向量核基础）、`ftt/{gdn_ops, phase_profile}.h`、`entrypoints/cpu_worker_call_graph`、约 40 个新 cpu_worker/cpu 平台内核模板（add_norm_stats、broadcast_to、dense_matmul、paged_attention_partial、distributed_boxing、elementwise 等）、`runtime/native` ×4、`export` ×2、`weight_quantization.py`
- **项目专属**（22 个）：`scripts/arm_cpu/` ×8（build_ggml、prefill_probe、slot_test、verify_board 等）、docs ×4、tests ×10

### 6.3 共享修改的兼容性汇总

| 类别 | 门控机制 | 对未采用的其他模型 |
|---|---|---|
| 编译选项 `execution_policy` 等（qwen35 分支） | opt-in，默认 None | 零变化 |
| `runtime_only` 元数据路径（qwen4 分支 k3） | 仅显式标注节点生效 | 零影响 |
| `FTT_MOE_TAIL` / `FTT_CPU_BALANCE_TAIL` / `FTT_PF_BYTES`（qwen4 分支 k10–k13） | 环境变量，默认 0/0/8K = 原行为 | 行为不变（另有 bitwise 一致测试） |
| `output_gate_mode`（qwen4 分支） | 属性默认 "silu" = 原行为 | 零变化 |
| `wider_parameters` / `round_before_scale`（norm_apply，k14/k15） | 属性默认 False，False 时不写入序列化 | 零变化 |
| auto_distributed `norm_providers` 端对齐切片（k14） | 等秩参数下与 `policies[axis:]` 数学恒等 | 零变化（新测试覆盖） |
| 新算子/新模板（PLE、`nn.hc_gate_scale`、dot_rows 新变体、cpu_worker 平台模板） | 新增注册路径；hc_gate_scale 仅 qwen4 importer `--fused-hc-norm` 发射 | 纯加法 |
| 既有内核模板 cpu 路径改造（两分支合计约 38 文件） | 无条件 | **影响所有 cpu-aarch64 目标编译**（由 CPU 测试套件回归覆盖；本板全套通过，1347 passed / 8 项预存在 fp8 失败与改动无关） |

---

## 7. 结论与后续空间

**结论**：
1. **两项硬目标全部达成：pp512 = 65.5~66.2（超 62.16 目标 +5.3~6.5%）；tg128 = 14.28~14.31（超 13.91 目标 +2.7~2.9%，超 llama.cpp 原生基线 12.16 约 +17.6%）**；三轮收敛 ±0.02 内，launch median 69ms 零尖峰。
2. 达标的关键最后一步是 T13 opt-in 融合（hc_norm 三核链 + gate·scale 五站点链各并为单核，median 72→69ms）；此前 T12 归因给出的"硬件天花板 ≈13.8~14.0"以胶水逃逸链不可动为前提，已被实测修正——GEMV 部分的带宽墙结论（~41GB/s）依然成立。
3. 数值正确性有逐位级证据（P3 分进程门 k13 vs k15 全等 + 算子级 rtol=0/atol=0 单测），性能数据全部可复现（命令、环境、轮次、分块清缓存协议全报）。
4. 共享代码改动全部经属性/环境变量/新算子注册门控（§6.3），默认路径零变化；板上全套回归通过。

**通往 15 tok/s 的路线**（详见 `QWEN4_35B_A3B_MTP_FEASIBILITY.md`）：距 15（66.7ms/步）还差 ~2.3ms/步。剩余单 token 手段有限——缺口 2–3（glu 尾/QSA combine 链融合，可按 T13 同一 opt-in 模式复制，估 ~1–2ms）+ attention/recurrent 微优化（≤1ms）；结构性杠杆仍是 MTP 两 token 步进（理论 14–16.5），门槛是草稿接受率 p（bench 随机 token 口径需 ≥0.875）；建议先做 1–2 天零改动的 Stage 0 p 测量再决策。

**资产与复现**：
- 工件：`~/qwen4-work/ggml4k15/`（decode + prefill×4 + manifest/share.map；rdata 五份单 inode 硬链，18.74GiB）；对照臂 `~/qwen4-work/ggml4k13/`
- 文档：本报告、`QWEN4_35B_A3B_OPTIMIZATION_LOG.md`（T/N/P 全记录，T13 为本轮）、`QWEN4_35B_A3B_SPEC.md`、`QWEN4_35B_A3B_MTP_FEASIBILITY.md`
- 验证脚本：板上 `/tmp/q15_build.sh`（构建）、`/tmp/q15_gate.sh`（P3 门）、`/tmp/q15_block.sh`（分块 A/B，结果 `~/qwen4-checks/inproc_k15_block/`）；k13 时代 `/tmp/qfinal_verify.sh`（结果 `/tmp/qfinal/summary.txt`）
