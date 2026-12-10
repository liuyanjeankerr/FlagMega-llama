# FlagMega ARM CPU 验证方案与板上结果：Qwen3.5-35B-A3B Q4_0（cpu-worker/v1）

> 板子：Radxa Orion O6N（12 核，30 GiB，内核 6.6.89，governor performance），`taskset 0,1,6-11`，8 worker。
> 模型：`Qwen3.5-35B-A3B-Q4_0.gguf`（19.40 GiB）。执行日期 2026-12-10，代码为迁移到 FlagMega-llama 后的 `port` 分支。
> 一键脚本：`scripts/arm_cpu/verify_board.sh`（结果写到 `~/fmverify/result.txt`）。

## 1. 方法：借鉴 Hexagon 的做法

| Hexagon（`hexagon_v81_verification_report.md`、`ggml-provider/flagmega/hexagon/REPORT.md`） | 本方案 |
|---|---|
| 第 1 层：18 个算子 vs PyTorch FP32 golden | **V1**：`tests/codegen/cpp` 在板上原生跑（NEON / i8mm 路径） |
| 投机回滚 vs 同引擎 greedy 逐位一致；prefill vs 自家 decode 的 cos | **V2**：prefill-128 × 4 段 vs 512 步 decode，比 logits、conv/recurrent 状态、KV；精确模式要求逐位相等 |
| 精度参考取**同一份权重反量化成 F32** 在 llama.cpp CPU 上的结果；llama.cpp 直接跑 Q4 不算参考（它把激活量化成 Q8） | **V3**：同上。wikitext-2，`n_ctx 4096`，2 段，每段打分后半段（与 `llama-perplexity` 一致），指标 KLD 均值/中位/p99/最大、Top-1、PPL |
| A/B 交替跑、两次运行之间留间隔 | **V4**：3 轮交替；每次 FlagMega 运行前清页缓存；同核跑 llama-bench 作外部基线 |

## 2. 结果

### V2 自洽（3 轮都一致）

| 模式 | logits / conv / recurrent / KV 相对误差 | argmax |
|---|---|---|
| 精确（`FTT_PREFILL_RELAXED=0`） | **0 / 0 / 0 / 0（逐位一致）** | 一致 |
| 放宽（`=1`） | 0.0377 / 0.0297 / 0.0144 / 0.0526 | 一致 |

放宽模式的四个数和迁移前（2026-12-10 09:24，`~/fmprefill/full/fullrun_n128x4.json`）逐位相同。

### V3 精度（对 F32 参考，4094 个打分位置）

| 运行 | KLD 均值 ± se | 中位 | p99 | 最大 | Top-1 | PPL |
|---|---|---|---|---|---|---|
| FlagMega decode | 0.00300 ± 0.00013 | 0.00125 | 0.0275 | 0.318 | 97.61% | 6.8096 |
| FlagMega prefill-128 精确 | 与 decode 逐位相同（逐位置 KLD/argmax 数组 `np.array_equal` 为真） | | | | | |
| FlagMega prefill-128 放宽 | 0.00328 ± 0.00029 | 0.00129 | 0.0264 | 0.996 | 97.53% | 6.8154 |
| llama.cpp CPU（Q4_0 原文件） | 0.00320 ± 0.00016 | 0.00143 | 0.0286 | 0.382 | 97.19% | — |

F32 参考自身 PPL：6.8136（llama-perplexity 口径）。在同一批打分位置上，我们的打分器给出的参考 PPL 是 6.8010。

- 精确模式比 llama.cpp CPU 更接近 F32 参考：KLD 低 6%，Top-1 高 0.4 个百分点。
- 放宽模式的 KLD 均值比精确模式高 9.5%，和 Top-1 翻转 98 个位置（共 4094 个）。最大值 0.996 只出现在一个位置（第 2 段第 1335 个打分位置，精确模式在这里是 0.082），其余位置都在 0.4 以下。
- 量级参照 Hexagon：MiniCPM-V-4.7-35B decode KLD 0.0035，Qwen3.5-4B 0.0033。

### V4 性能（3 轮，tok/s）

| 测试 | 第 1 轮 | 第 2 轮 | 第 3 轮 |
|---|---|---|---|
| FlagMega decode | 15.63 | 15.50 | 15.72 |
| FlagMega prefill-128（精确） | 37.10 | 37.71 | 36.42 |
| FlagMega prefill-128（放宽） | 65.07 | 65.39 | 64.92 |
| llama.cpp tg20 | 13.92 | 13.97 | 13.96 |
| llama.cpp pp128 | 42.93 | 43.84 | 42.65 |

- decode 比 llama.cpp 快 12%；放宽 prefill 比 llama.cpp pp128 快 52%；精确 prefill 慢 14%。
- 迁移前（09:24）：decode 15.75，放宽 prefill 64.87，和这次一致。
- llama.cpp 是 `202f912`，不是文档 §5.4 的 `aa631e0`；pp128 从当时的 30.67 涨到 43，tg20 从 14.36 降到 13.9。
- 第 3 轮期间 2–5 号核上在跑 arm 原代码的 kernel 测试（不占测试用核，但共享内存带宽）；第 3 轮数字和前两轮在同一范围内。

### V1 kernel 测试

`tests/codegen/cpp`：109 通过，32 失败。

迁移前的 arm 原代码（`flagmega-arm`）也跑了对应的 5 个测试文件。两边都开着 `FLAGMEGA_CPU_INT8_ACTIVATIONS=1` 时，失败集合**完全相同**：都是 33 个，逐个用例 id 对比过。所以这些失败都是 arm 线原有的，不是迁移引入的。多出来的那 1 个是 `test_cpu_add_artifact_reloads_and_rejects_a_reduced_team`，它会把这个环境变量写进 manifest 再和期望值比较，所以 V1 改成不带这个变量跑。

| 用例 | 数量 | 原因 |
|---|---|---|
| `test_cpu_packed_int8_dot_neon_matches_the_scalar_path_and_a_double_sum` | 20 | 测试用 `-U__ARM_NEON` 编标量对照，但 `packed_dot.h` 的非 SVE 分支直接用了 NEON intrinsics，编译失败 |
| `test_cpu_worker_gdn_recurrent_*` | 6 | 测试手写的 call 字典里没有 prefill 引入的 `qkv_row` 等逐 token 字段 |
| `test_int8_activation_build_matches_q8_block_scheme`（Q4_0/Q4_1/Q6_K） | 3 | 定义 ILUVATAR 宏的那次编译失败 |
| `test_cpu_artifact_runtime`（packed / projected QKV） | 2 | call 缺 `weight_scale_group_rows` |
| `test_encode_packed_weight_int8_matches_its_logical_rows` | 1 | 数值断言失败 |

这些测试没有覆盖整模型实际走的路径（整模型由 V2/V3 覆盖），修它们不在这次迁移范围内。

## 3. 发现的问题

V2/V3/V4 用的 artifact 是在下面 1、2 修复之前编的；修复后重编，decode 与 prefill-128 的 `generated_kernels.cpp`、`ir/final.py`、`rdata.index.json` 与验证所用版本 md5 完全相同，所以上面结果对最终代码有效。

1. arm 线在全局 post-boundary pack 规则里加了 `PackToBitcast`，导致 GPU 目标的 pack 传播出错（target 有十几个测试文件失败）。现改为只有 `CpuAarch64Target`（`post_boundary_pack_to_bitcast = True`）启用。
2. `_gdn_recurrent_call` 合并时丢了两边的字段，prefill-128 编不出来；`add_norm_stats/local_rows_rms` 没有 C++ 模板。已修，新增 `add_norm_stats/platforms/cpu_worker/local_rows_rms.cpp.jinja`。

## 4. 复现

```bash
# 板上，代码在 ~/fmport（src scripts tests）
bash ~/fmport/scripts/arm_cpu/verify_board.sh                 # 全部：env unit build ref kld perf
bash ~/fmport/scripts/arm_cpu/verify_board.sh kld perf        # 只跑某几段
ROUNDS=5 V=~/fmverify2 bash ~/fmport/scripts/arm_cpu/verify_board.sh perf
```

耗时：build 约 8 分钟，F32 参考约 14 分钟（142 GB 的 F32 GGUF 从盘上 mmap），4 组 KLD 约 28 分钟，3 轮性能约 15 分钟。
