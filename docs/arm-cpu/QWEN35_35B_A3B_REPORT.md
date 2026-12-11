# Qwen3.5-35B-A3B Q4_0 在 FlagMega ARM CPU（cpu-worker/v1）上：性能、精度、迁移与限制

板子：Radxa Orion O6N（12 核，30 GiB 内存，内核 6.6.89，governor performance），模型从 NVMe 加载。8 个 worker，绑在 `taskset -c 0,1,6-11` 上；开 int8 激活（`FLAGMEGA_CPU_INT8_ACTIVATIONS=1`），rdata 用匿名大页（`FLAGMEGA_RDATA_ANON_THP=1`）。模型是 `Qwen3.5-35B-A3B-Q4_0.gguf`（19.40 GiB；40 层，其中 30 层 GDN、10 层全注意力；256 个专家取 top-8，另有 shared expert）。

代码在 [`liuyanjeankerr/FlagMega-llama`](https://github.com/liuyanjeankerr/FlagMega-llama) 的 `arm-cpu-qwen35-moe` 分支（基于 `main` 98cfb6f，共 22 个提交），测试于 `52396c6`。下文的数字凡未特别注明，都是 2026-12-10 在板上实测的，复现脚本是 [`scripts/arm_cpu/verify_board.sh`](../../scripts/arm_cpu/verify_board.sh)。方法和逐项数据见 [`FLAGMEGA_ARM_CPU_VERIFICATION.md`](FLAGMEGA_ARM_CPU_VERIFICATION.md)。

## 0. 摘要

| decode | prefill-128（放宽） | 自洽 | 精度（对 F32 参考） |
|---|---|---|---|
| **15.62 ± 0.11 tok/s**，llama.cpp tg20 为 13.95，**+12%** | **65.13 ± 0.24 tok/s**，llama.cpp pp128 为 43.14，**+51%** | 精确模式下 prefill 与 decode 的 logits、状态、KV **逐位相同**；greedy 64 个 token 两条路径的 md5 相同 | KLD **0.00300**，Top-1 **97.6%**；llama.cpp CPU 跑 Q4_0 是 0.00320 / 97.2% |

decode 在测到的每个上下文位置都领先 llama.cpp：@16K 是 8.90 对 7.26，快 23%。放宽 prefill 在 4K 以内领先，8K 起落后（§1.1）。迁移到 FlagMega-llama 后，性能和数值都与迁移前一致；kernel 测试 141/141 通过；验证过程中找到并修复了 7 个代码 bug（§6）。

## 1. 结果

| 测试 | FlagMega 3 轮 | 均值 ± 标准差 | llama.cpp `202f912`（同板同核） |
|---|---|---|---|
| decode（tok/s） | 15.50 / 15.63 / 15.72 | **15.62 ± 0.11**（0.7%） | tg20：13.92 / 13.97 / 13.96，13.95 ± 0.03 |
| prefill-128 精确模式（tok/s，512 token） | 37.10 / 37.71 / 36.42 | 37.08 ± 0.65（1.7%） | pp128：42.93 / 43.84 / 42.65，43.14 ± 0.62 |
| prefill-128 放宽模式（tok/s，512 token） | 65.07 / 65.39 / 64.92 | **65.13 ± 0.24**（0.4%） | 同上 |

上表是 3 轮交替运行，每次 FlagMega 运行前都清了页缓存；括号里是变异系数。decode 比 llama.cpp 快 12%；放宽模式的 prefill 快 51%，精确模式慢 14%。迁移前（09:24，flagmega-arm 代码）测得 decode 15.75、放宽 prefill 64.87，和迁移后一致。

精确模式下，prefill-128 跑 4 段与 decode 跑 512 步得到的 logits、conv 状态、recurrent 状态和 KV **逐位相同**，3 轮都是如此。

**greedy 一致性**：prompt 取 wikitext 第 1 段的前 128 个 token。一条路径做 128 步 decode，另一条做 1 次 prefill-128，之后两条路径都 greedy 生成 64 个 token。精确模式和放宽模式下，两条路径的 64 个 token 都完全相同，md5 都是 `b42ffb52`。这个 md5 可以作为回归基准：`ctx_bench.py greedy`。

**内存**：一个运行时进程常驻约 20.5 GiB（VmRSS：prefill 20.45，decode 20.47），其中匿名大页里的 rdata 占 18.56 GiB。30 GiB 的板子同一时间只放得下一个运行时，所以 prefill 和 decode 要轮流加载，中间搬运状态。F32 精度参考有 142 GB，只能从 NVMe 上 mmap。

### 1.1 随上下文长度变化

两套 artifact 都重编成 16K 容量（`FLAGMEGA_NUM_BLOCKS=64`），用 `ctx_bench.py curve` 测量。prefill 一栏是从 0 填到 N 的整体吞吐，和 llama-bench 的 ppN 口径相同。decode 一栏是在该位置连续 32 步的吞吐，前面另跑 4 步预热；16K 那档受容量限制，从第 16348 个位置开始。每档测 1 次。llama.cpp 的 pp 每档 1 次，tg32 每档 2 次（波动不超过 ±0.16），tg @0 取 §1 里同进程预热后的 tg20。全程最高温度 33–47°C，CPU 频率保持 2.6 / 2.3 GHz。

| prefill（tok/s） | pp512 | pp1K | pp2K | pp4K | pp8K | pp16K | 512→16K |
|---|---|---|---|---|---|---|---|
| FlagMega 放宽 | **64.15** | **61.92** | **57.01** | **48.94** | 38.09 | 25.69 | −60% |
| FlagMega 精确 | 35.09 | 34.89 | 34.31 | 31.84 | 27.14 | 20.17 | −43% |
| llama.cpp | 48.35 | 50.65 | 49.71 | 47.65 | **43.96** | **37.49** | −22% |
| 放宽 / llama.cpp | +33% | +22% | +15% | +3% | −13% | −31% | |

| decode（tok/s） | @0 | @1K | @4K | @8K | @16K | 0→16K |
|---|---|---|---|---|---|---|
| FlagMega | **15.53** | **15.31** | **13.45** | **11.58** | **8.90** | −43% |
| llama.cpp tg32 | 13.95 | 13.46 | 11.65 | 9.94 | 7.26 | −48% |
| FlagMega / llama.cpp | +11% | +14% | +15% | +16% | +23% | |

- 在测到的每个位置上 decode 都领先，上下文越长领先越多：@16K 快 23%，median 112.5 ms/token。
- prefill 的放宽模式在 4K 以内领先，8K 起落后，16K 时慢 31%。原因在 attention：prefill 的 attention 是对每个 (head, query token) 逐个走完整段上下文。到 16K 时，一个 128-token chunk 精确模式要 10.1 秒，第一个 chunk 只要 3.9 秒。MoE 和投影的耗时不随上下文变化，所以长上下文下 attention 成了瓶颈。llama.cpp 的 prefill attention 按矩阵做，衰减只有 22%。

## 2. Decode：时间花在哪，上限在哪

以下是 2026-12-01 的数据（`w35b-a3b-shared`，大页，kernel 级站点合计 64.6 ms/token；见 [`FLAGMEGA_ARM_CPU_QWEN35_MOE.md`](FLAGMEGA_ARM_CPU_QWEN35_MOE.md) §5.10）：

| 站点 | ms/token | 每 token 权重流量 | 有效带宽 |
|---|---:|---:|---:|
| MoE（routed + shared + router） | 26.23 | 763 MB | 29.1 GB/s |
| lm_head（Q6_K） | 10.96 | 417 MB | 38.1 GB/s |
| GDN in_proj | 10.90 | 425 MB | 39.0 GB/s |
| GDN out_proj | 5.27 | 200 MB | 38.0 GB/s |
| attention 投影 | 4.63 | 181 MB | 39.1 GB/s |
| GDN recurrent / conv / norm 等 | 6.40 | — | 计算 |

- 每 token 读 2.0 GB 权重。dense 站点都已经到了 38–39 GB/s 的 DRAM 墙。按这个墙算，理论下限是 51.5 ms/token，即 19.4 tok/s。
- MoE 是唯一没贴墙的大站点。之后去掉 C→D 的 barrier、按专家连续打包、改原子计数器动态分发（§5.12、§5.13），MoE 降到 24.2 ms/token（31.5 GB/s），整链到 15.86 tok/s。离墙还差约 4.6 ms/token。
- 想超过 19.4 tok/s，只能靠多个 token 分摊权重流量。GGUF 自带 1 层 MTP，可以做投机解码，但还没做。

decode 优化的过程（每一步都在同一窗口里交替 A/B 测，token 流和上一步完全相同）：

| 改动 | decode（tok/s） |
|---|---:|
| Q4_0 cpu-worker 线首次跑 35B（11-30） | 10.49–10.87 |
| MoE 多行交错 `dot_rows` 内核 | 12.83 |
| GDN recurrent 用 NEON 重写（16.01 → 5.26 ms/token） | 13.98 |
| shared expert 并入 MoE 融合算子 + rdata 大页 + 去 barrier/打包 + 动态分发 | 15.86 |

## 3. Prefill

prefill 程序是 N-token 的 Qwen3.5 MoE GGUF 程序（每次调用 N 行，状态从一个 token 传到下一个），有三种数值模式：

| 模式 | 内容 | 与 decode 的关系 |
|---|---|---|
| 精确（默认） | 每个 token 的算术与 decode 那一步相同；MoE 按专家分组，每个专家的权重对路由到它的所有 token 只读一遍；GDN 按 value head 归属 worker | 逐位相同 |
| 放宽（`FTT_PREFILL_RELAXED=1`） | 量化点积走 i8mm tile，每次 4 行权重 × 8 个 token | 不逐位相同；精度见 §4 |
| BF16（`=2`） | dense 投影把权重反量化成 BF16 做 GEMM | 实验性，这轮没测 |

提交记录里的过程数据（迁移前，flagmega-arm）：prefill-128 精确模式从 phase 0 的 26.7 tok/s 提到 37.3（MoE 分组后 28.0，加 tile 后 35.3，加 head 归属的 GDN 后 37.3）；放宽 v1 是 50.8，v2 是 61.0。放宽模式下的 MoE 分相（prefill-128，40 层 × 2 次调用）：gate/up 1051 ms，down 722 ms，router 96 ms。prefill-512 每个专家分到的 token 是 4 倍，但每 token 的 MoE 时间只少了约 12%，说明 gate/up 和 down 的 tile 受计算和开销限制，瓶颈不在读权重。

## 4. 精度

参考是**同一份 Q4_0 权重反量化成 F32**、在 llama.cpp CPU 后端上跑出的结果（`llama-quantize --allow-requantize ... F32`，142 GB）。llama.cpp 直接跑 Q4_0 文件不能当参考，因为它会把激活量化成 Q8；这和 Hexagon 报告的口径一致。语料是 wikitext-2，`n_ctx 4096`，2 段，每段打分后半段，共 4094 个位置：

| 运行 | KLD 均值 ± se | 中位 | p99 | 最大 | Top-1 一致率 | PPL |
|---|---|---|---|---|---|---|
| F32 参考 | — | — | — | — | — | 6.8136 |
| FlagMega decode | 0.00300 ± 0.00013 | 0.00125 | 0.0275 | 0.318 | 97.61% | 6.8096 |
| FlagMega prefill 精确 | 与 decode 逐位相同 | | | | | |
| FlagMega prefill 放宽 | 0.00328 ± 0.00029 | 0.00129 | 0.0264 | 0.996 | 97.53% | 6.8154 |
| llama.cpp CPU，Q4_0 | 0.00320 ± 0.00016 | 0.00143 | 0.0286 | 0.382 | 97.19% | — |

- FlagMega 精确模式比 llama.cpp CPU 更接近 F32 参考：KLD 低 6%，Top-1 高 0.4 个百分点。
- 放宽模式的 KLD 比精确模式高 9.5%，有 98 个位置的 Top-1 和精确模式不同。最大值 0.996 只出现在一个位置，那里精确模式是 0.082。
- 两份 PPL 的口径不同：F32 参考那行是 llama-perplexity 的 Final estimate。在同一批打分位置上，我们的打分器给参考算出来的 PPL 是 6.8010。

## 5. 迁移到 FlagMega-llama

arm 线原本基于 FlagTree 的 flagmega（`python/triton/flagmega`）。这次把 19 个提交按原提交说明搬到 FlagMega-llama `main`（`src/flagmega`、`tests`）上，再加 3 个提交：迁移适配、验证套件、V1 修复。迁移本身改了这些：

| 问题 | 处理 |
|---|---|
| GDN recurrent renderer 在合并时把两边的行字段都丢了，prefill-128 编不出来 | 保留 main 的 Triton 字段，cpu_worker 的逐 token 字段另起名字；Triton 的 5 行上限挪到 Triton renderer 里检查 |
| main 新增的 `add_norm_stats/local_rows_rms` 没有 C++ 模板 | 新写 cpu_worker 模板，平方和走与单行 `rms` 相同的 cascade |
| arm 线把 `PackToBitcast` 加进了全局规则，main 上十几个 GPU pack 测试失败 | 只对 `cpu-aarch64` 启用 |
| `paged_attention_gated_combine` 缺 cpu_worker 模板 | 补上 |

迁移后重新编译，35B 的 decode 和 prefill 生成代码、IR、rdata 与修复前的版本逐字节相同；§1 和 §4 的数据都是在迁移后的代码上测的。Mac 上跑 main 与迁移后的分支做逐文件对比测试：迁移带来的失败全部消除，剩下的失败在 main 上同样存在。

## 6. 验证与测试，以及它们抓到的 bug

验证照 Hexagon 的做法分四层：V1 kernel 测试、V2 prefill 与 decode 自洽、V3 对 F32 参考的 KLD、V4 交替性能测试。脚本是 `verify_board.sh STAGE...`，完整一遍约 72 分钟（12-10 实测 15:31–16:43）。V1（`tests/codegen/cpp` 在板上原生跑）现在 141 个全部通过。修复前有 32 个失败，迁移前的 arm 原代码也是同样 32 个。

验证、对比测试和上下文测量一共抓到 7 个代码 bug。前 2 个是迁移引入的，后 5 个是 arm 线原有的：

| # | 怎么发现的 | 根因 | 修复 | 修复后 |
|---|---|---|---|---|
| 1 | Mac 上逐文件对比：main 能过、迁移后失败的有十几个文件，`post_boundary_pack`、`interleaved_projection` 等 | arm 线把 `PackToBitcast` 加进了所有目标共用的 post-boundary 规则，GPU 目标的 pack 不再传到生产者 | 只有 `cpu-aarch64` 启用（`post_boundary_pack_to_bitcast`） | 这些文件共 148 个用例通过；CPU artifact 逐字节不变 |
| 2 | 板上编译 prefill-128 报 `TIR GDN recurrent supports at most 5 owner-local rows; got 128` | 合并时 `_gdn_recurrent_call` 把两边的字段都丢了：arm 的逐 token 行字段和 main 的 `local_m` / `z_offset` / `result_offset`；main 的 Triton GDN 模板也会缺字段 | 两组字段都恢复，CPU 那组另起名字；Triton 的 5 行上限挪到 Triton renderer 里检查 | prefill-128 编译成功，与 decode 逐位一致 |
| 3 | V1 的 `-U__ARM_NEON` 标量对照编过后段错误，ASan 报 `stack-buffer-overflow`，位置 `packed_int8_dot.h:99` | `PackedDotInt8::run` 的非向量路径把整个 k 交给只容纳 16 个元素的 `scalar_run` | 两条路径都按 16 宽的 run 遍历 | ASan 干净 |
| 4 | V1 的向量路径对比报 `mask=1 ... got=-0x1.a15184p+8 want=0` | 向量路径不看 `active` 掩码，掩码外的行也写了和 | 掩码外的行写 0 | 21 个 int8 dot 用例通过 |
| 5 | `test_cpu_worker_fused_qkv_rope_cache_two_calls_publish_once` 偶发失败（原代码 4 次跑失败 2 次），KV 有 44/768 个元素不对 | worker 形式的 `qkv_rope_with_cache` 由 0 号线程在调用末尾推进 `sequence_lengths`，晚进入的线程读到推进后的值，KV 写偏一个位置 | 推进前加一次 team barrier | 稳定通过 |
| 6 | V1 int8 编码用例 `expected_scales[zero] == 1.0` 断言失败 | `quantize_rows` 对全零行返回 scale 0，注释和测试要求单位 scale | 返回 `safe` scale | 通过 |
| 7 | 测上下文曲线时，16K 容量的 prefill 一到 8K 上下文就段错误；2K、4K 正常，调大 `OMP_STACKSIZE` 也没用 | `paged_attention_partial` 的 worker 模板在 (head, query token) 循环里用 `alloca` 申请两段与上下文等长的缓冲，要到函数返回才释放：一个 prefill chunk 每个 worker 要循环 256 次，8K 时 0 号线程需要约 16 MiB，而它是主线程，栈上限是 ulimit 的 8 MiB | 改成每个 worker 一块 `thread_local` 缓冲，随上下文增长，反复复用 | 16K 正常跑完；4K artifact 重编后 V2 仍逐位一致，速度不变（decode 15.79，精确 / 放宽 prefill 36.64 / 64.20） |

另外还修了几处构建和测试问题，它们不影响数值：
- GCC 的 dotprod 属性会输出 `.arch armv8-a+dotprod`，GNU as 2.40 不认，改为 armv8.2-a 基线。
- `packed_dot.h` 无条件包含 NEON 头文件，导致标量对照版本编不过。
- 3 处测试本身的期望值写错了（见 [`FLAGMEGA_ARM_CPU_VERIFICATION.md`](FLAGMEGA_ARM_CPU_VERIFICATION.md) V1 一节）。

35B 不经过 bug 3–6 的路径，修复后重编的 artifact 与修复前逐字节相同。bug 7 改动了 35B 的生成代码，但数值不变：rdata 相同，V2 仍逐位一致。所以 §1 和 §4 的数据仍然有效。

## 7. 限制与待办

- 只有一条序列；模型只有 Qwen3.5-35B-A3B Q4_0；平台只有这块板子（A720 大核，i8mm，没有用 SVE dot 构建）。
- 大页 rdata 是实验开关：每个进程独占约 19 GiB；就绪时间从 19 秒变成 45–57 秒，因为要拷贝和校验。
- llama.cpp 基线是 `202f912`，不是文档 §5.4 的 `aa631e0`：pp128 从 30.67 涨到约 43，tg20 从 14.36 降到约 13.9。
- 没有测任务级准确率（gsm8k、mmlu）。数据在板上的 `eval-data/` 里，还没跑。
- `test_qwen3_decomposed_attention_preserves_qkv_output_sharding` 在 Mac 上失败，main 上也一样失败，这次没处理。
- 长上下文的 prefill attention：8K 起落后于 llama.cpp（§1.1）。需要把一个 chunk 的 128 个 query 作为矩阵一起算 attention，而不是逐个 token 走完整段上下文。
- 下一步：MoE 带宽从 31.5 GB/s 提到约 39 GB/s（约 −4.6 ms/token）；在计算段把下一个站点的权重预取进来（上限约 5 ms）；用 MTP 投机解码突破带宽下限；放宽 prefill 的 gate/up 和 down tile 受计算限制，需要另外优化。

## 8. 实现方案

### 8.1 链路

```text
Qwen3.5-35B-A3B-Q4_0.gguf
   │  GGUFCheckpoint：量化张量按文件字节范围直读，不反量化；dense 张量正常加载
   ▼
Qwen35MoeGgufImporter（execution_phase = decode | prefill，num_tokens = 1 | N，可选 all_logits）
   │  MoE、GDN、attention 进 IR；专家权重以一个 3D 节点加 rdata_group 进来，不拆成上万个权重节点
   ▼
FlagMega IR（融合算子：nn.quantized_moe_shared_decode、gdn_recurrent、block_scaled_matmul ...）
   │  stages：CpuAarch64Target（PyNTT，单 block mesh）→ 自动分布 → bufferize → TIR
   ▼
C++ codegen（cpu_worker 模板，clang++ -march=armv8-a -fopenmp -ffp-contract=off
             -DFTT_CPU_NO_SVE_DOT -DFTT_CPU_INT8_ACTIVATIONS -O3）
   ▼
单个 DSO artifact：libflagmega_generated.so + rdata.bin（19,927,282,176 字节）+ manifest（含 build_provenance）
   ▼
runtime：rdata 用只读 mmap 加分块 SHA-256 校验，或者拷贝到匿名大页（FLAGMEGA_RDATA_ANON_THP=1）
         prepare / run_into → logits、paged KV 和 GDN 状态
```

**入口**：报告里的数字都来自 FlagMega 独立运行。主进程是 Python 脚本（`prefill_probe.py`、`ctx_bench.py`、`kld_fm.py`、`q4real.py`），通过 FlagMega runtime 加载 artifact 的 DSO，直接调用 prepare / run_into；prefill 和 decode 都由 FlagMega 完成。llama.cpp 只在两处出现：一是作为对照基线（llama-bench），二是用来生成 F32 精度参考（llama-perplexity）。FlagMega 作为 llama.cpp 后端接入的那条路（ggml-flagos 的 CPU provider，以及原 arm 线的 `llama_bridge/`、`serving/llama_prefill.py`）这次没有迁移到 FlagMega-llama，也不在本报告的测量范围内。

decode 和 prefill-128 是两个独立的 artifact，各自带一份 rdata。两者的 KV 和 GDN 状态布局相同，状态可以在两者之间直接搬。一个 artifact 渲染 16 个 kernel 模板：MoE、GDN 的 conv 与 recurrent、paged attention 的 partial 与 gated combine、量化 GEMV、norm、RoPE、KV 写入、embedding、argmax 等。

### 8.2 执行模型：cpu-worker/v1

- 每次 launch 只做一次 `#pragma omp parallel`，起一个 8 个 worker 的常驻团队，所有 kernel 事件在团队内按顺序执行。grid 固定为 (1, 1, 1)，没有 CTA 模拟。
- 同步用自研的 sense-reversing 原子 barrier，约 0.9 µs 一次。调度器按内存依赖决定哪里需要 barrier，相邻且没有依赖的 kernel 之间不放 barrier。
- 跨 worker 交接数据用函数级 static 数组。decode 流被 launch mutex 串行化，所以这样做是安全的。

### 8.3 数值契约

- 权重保持 GGUF 原始块格式（Q4_0、Q4_1、Q5_0、Q6_K、Q8_0），kernel 内 NEON 拆包。激活按 GGML q8_0 的方案动态量化成 int8：每 32 个元素一块，int32 累加。累加用内联汇编的 `sdot`，运行时检测硬件是否支持；结果精确。
- 编译固定 `-ffp-contract=off`，禁止编译器自行融合 FMA，归约顺序由模板写死。
- 精确模式的 prefill 让每个 token 的算术与 decode 那一步完全相同，所以两者逐位相等（V2 在每轮都检查）。放宽模式换成 i8mm tile，改变了累加顺序，用 KLD 衡量它的代价（§4）。

### 8.4 decode 的关键 kernel

| kernel | 做法 | 关键改动（decode 收益） |
|---|---|---|
| `nn.quantized_moe_shared_decode` → `quantized_moe_decode/gemv` | 一个融合算子完成 router logits → softmax → top-8 → 重归一 → 8 个专家的 gate/up（激活量化一次）→ SiLU·up → down → 加权合并 → shared expert（sigmoid 门控） | 4 行交错的 `dot_rows`（routed −32%）；shared expert 并入（+4%）；专家权重按专家连续打包，C→D 之间不加 barrier（+1.2%）；原子计数器按块动态分发（`FTT_MOE_CHUNK_C=32`、`_D=128`，+1.0%） |
| `gdn_recurrent/persistent` | 状态 S 的 delta-rule 更新，加上融合的 RMSNorm 和 SiLU 门控 | NEON 全量重写，16.01 → 5.26 ms/token |
| 量化 GEMV（`block_fp8` 系列，native GGUF 编码） | int8 激活 × GGUF 块，SDOT。35B 里残差加和 RMSNorm 统计是单独的 kernel（`add_norm_stats/rms`、`norm_stats/local`），没有像 1.7B 那样放进 GEMV 的 epilogue | 权重流在 4 KiB TLB walk 之前做软件预取 |
| `paged_attention_partial` / `gated_combine` | 在线 softmax，score 缓存在栈上；10 层全注意力带输出门控 | — |
| rdata 加载 | 匿名大页拷贝（实验开关） | +4% |

### 8.5 prefill 程序

- 导入时取 `execution_phase="prefill", num_tokens=N`。每次调用处理 N 行，写入缓存中这条序列接下来的 N 个位置；返回最后一行的 logits，设了 `all_logits` 时返回每一行的。
- MoE 按专家分组：每个 token 先按它在 decode 时的路由选专家，再把每个被选中专家的 gate/up 和 down 权重，对路由到它的所有 token 只读一遍。
- 量化点积用 `dot_tile<Format, R>()`：一个权重块解码一次，作用到最多 8 个已准备好的激活上。每一对的 int32 乘积、scale 和归约都与 `dot()` 相同，所以结果逐位一致。
- GDN 让一个 value head 的所有 token 在同一个 worker 上按顺序跑，每个 token 之间不需要 team barrier；同时在一个 chunk 的 token 上做行块流式处理。
- 放宽模式（`=1`）：token 两两交错一次，每次 i8mm 处理 4 行权重 × 8 个 token。BF16 模式（`=2`）：把 dense 投影的权重反量化成 BF16 后做 GEMM，仍是实验状态。

### 8.6 代码位置（FlagMega-llama）

| 内容 | 位置 |
|---|---|
| 35B 导入（decode / prefill） | `src/flagmega/importer/qwen3_5_moe/gguf.py`，`importer/checkpoint.py` |
| MoE 融合算子 | `src/flagmega/ir/ops/nn/quantized_moe_decode.py` |
| CPU 目标与实现目录 | `src/flagmega/targets/cpu_aarch64.py` |
| C++ 渲染、构建 | `src/flagmega/codegen/cpp/{renderer,build,package}.py` |
| cpu_worker 模板 | `src/flagmega/codegen/cpp/templates/kernels/*/platforms/cpu_worker/`，入口 `templates/entrypoints/cpu_worker_call_graph.cpp.jinja` |
| 量化点积、GDN、barrier 等原语 | `src/flagmega/codegen/cpp/ftt/include/ftt/{quantized_ops,gdn_ops,primitive_ops}.h`，`ftt/arch/cpu/` |
| 运行时、rdata 大页 | `src/flagmega/runtime/{module,cpp_module}.py`，`src/flagmega/artifacts/` |
| 板上脚本 | `scripts/arm_cpu/`：`q4real.py`（decode 构建、运行），`prefill_probe.py`（编译和 fullrun），`kld_fm.py`（KLD），`ctx_bench.py`（上下文曲线和 greedy），`verify_board.sh`（四层验证） |

更细的设计记录：1.7B dense 基线的执行链路、组件和融合见 [`FLAGMEGA_ARM_CPU_IMPLEMENTATION.md`](FLAGMEGA_ARM_CPU_IMPLEMENTATION.md) §4；35B 的 MoE、GDN 实现和每一步优化见 [`FLAGMEGA_ARM_CPU_QWEN35_MOE.md`](FLAGMEGA_ARM_CPU_QWEN35_MOE.md) §3 和 §5。
