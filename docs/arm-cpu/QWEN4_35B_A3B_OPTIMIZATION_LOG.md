# Qwen4-35B-A3B ARM CPU 优化记录（有效 / 无效 / 踩坑）

> 本文是优化决策日志：每个方法记录**做了什么、数据、为什么有效或无效**，无效方法与踩坑同样留档，后续优化继续追加。
> 进度总览见 `QWEN4_35B_A3B_REPORT.md`（§0–8），本文不重复其背景，只补齐决策链。

## 0. 目标与环境

- **硬目标**（Cix 微信文章，同芯片同模型第三方数字）：`llama-bench` 口径 **pp512 ≥ 62.16 tok/s，tg128 ≥ 13.91 tok/s**，且必须在 **llama.cpp 进程内**（ggml-flagos provider 桥接 FlagMega runtime）验证，不是独立 probe 口径。
- 板子：Radxa Orion O6N，8× Cortex-A720 @2.6GHz，**物理内存 30GB**（`free -g`），NVMe，内核 `6.6.89-3-sky1`，跑批统一 `taskset -c 0,1,6-11`。
- 模型：`Qwen4-35B-A3B-Q4_0.gguf`（llama.cpp `qwen4exp`，29.95 GiB，41 层 = 30 GDN + 10 全注意力）。
- 工作集现实：rdata 权重池 29.95 GiB + PLE n-gram 表 ~11 GiB ≈ **41 GiB 文件页 > 30GB 物理内存**，页缓存只能装下其中一部分——这是后文多个"波动/恶化"现象的根源（见 P4/P7、N7）。

### 0.1 两个测量口径（不可混用）

**独立 probe**（FlagMega 自有 runtime，无 llama.cpp、无 PLE）：

```sh
ssh radxa@172.16.15.27
export PYTHONPATH=$HOME/fmport/src:$HOME/flagmega-arm-q4/pydeps:$HOME/llama.cpp-src/gguf-py
export FTT_MOE_SCHEDULE=slot FLAGOS_CPU_AARCH64_POOL=file
taskset -c 0,1,6-11 ~/venv-fm/bin/python /tmp/qwen4_tg2.py \
  ~/qwen4-work/ggml4k9/decode/artifact        # 128 步, warmup 32, 输出 TG {median/min/max…}
```

**进程内 llama-bench**（目标口径，全套环境）：

```sh
B=~/clean/llama.cpp-qwen4/build-kai/bin
export GGML_BACKEND_PATH=~/clean/ggml-flagos-fm/build/bin/libggml-flagos.so
export FLAGMEGA_RT_LIBRARY=~/qwen4-work/ggml4k9/libflagmega_rt.so
export FLAGOS_CPU_AARCH64_FM_MANIFEST=~/qwen4-work/ggml4k9/ggml-cpu.manifest
export FLAGOS_CPU_AARCH64_SHARE_MAP=~/qwen4-work/ggml4k9/share.map
export FLAGOS_CPU_AARCH64_POOL=file FTT_MOE_SCHEDULE=slot FTT_PREFILL_RELAXED=1
export FLAGOS_CPU_AARCH64_PLE_WILLNEED=1 OMP_WAIT_POLICY=passive
taskset -c 0,1,6-11 $B/llama-bench -m ~/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf \
  -ngl 99 -ot ".*=FlagOS:CPU-AArch64:0" -fa on -ctk bf16 -ctv bf16 -t 8 -r 3 \
  -p 512 -n 0 -o md      # tg128 用 -p 0 -n 128
```

### 0.2 当前最优 artifact

板上 `~/qwen4-work/ggml4k15/`（k15：hc_norm + hc_gate_scale 融合，opt-in `--fused-hc-norm`，见 T13；rdata 18.74G，PLE 留在 GGUF 由 host 取行，全驻留可行；数值与 k13 逐位一致）。rt 库仍用 `~/qwen4-work/ggml4k9/libflagmega_rt.so`。provider DSO 为 12-16 加了 T9 POPULATE 的构建（原版备份 `flagos-cpu-aarch64.cpp.bak-pre-populate-20261216`）。

标准进程内 env（相对 §0.1 追加）：`FLAGOS_CPU_AARCH64_RDATA_POPULATE=1`、`FTT_PF_BYTES=32768`（`FTT_CPU_BALANCE_TAIL=15` 沿用 k10/k11 的 balanced_loop，属工作区未提交改动）。

## 1. 最终数据（2026-12-13 收敛协议）

### 1.1 进程内（目标口径），llama-bench `-r 3`，三轮全报

| 轮次 | 序列 | pp512 | tg128 |
|---|---|---|---|
| 1（冷启动） | pp→tg | 60.34 ± 3.10 | 9.65 ± 1.90 |
| 2 | pp→tg | **63.96 ± 0.37** | 10.37 ± 0.51 |
| 3 | pp→tg | **63.99 ± 0.67** | 12.00 ± 0.86 |

- **pp512 = 63.96/63.99 tok/s：超过 62.16 目标，+2.9%，两轮收敛（±0.4/0.7）。**
- tg128 尚未收敛（9.65→10.37→12.00，根因见 §3 N7/N8：PLE 表与专家页的页缓存战争）。此前进程内最好单轮 12.73/12.54/12.95（k9 修复 manifest 后首测，12-12 晚间）。
- 连续 tg-only（不插 pp512）反而恶化：WILLNEED=1 时 10.45±1.54 → 9.77±2.27 → 6.80±4.69 → 8.84±3.07；WILLNEED=0 时稳定 10.91/10.85/10.50（不塌但也无重热）。
- **本轮收官**：pp512 目标达成；tg128 进程内最好 12.95（仍差 13.91 约 7%），根因与下一步协议已写进 §3 N7/N8 与 §5。

### 1.2 独立 probe（decode launch 级，128 步 steady64）

| 版本 | tok/s（overall / steady64） | ms median / min / max |
|---|---|---|
| k6（标量 Q6_K） | 8.3–12.7（随板子缓存态波动） | median 79–102 / min 77 / **max 306–866** |
| k9（logits 四行分组，本文 T4） | **13.06 / 13.09–13.13** | **76.2 / 74.2–74.6 / 87–89** |

- prefill 独立 probe：**64.39 tok/s**（T1 的 RELAXED=1 生效后；不设时只有 29.4）。
- 进程内 prefill 最好单 rep 8.305s（≈61.6）；正式三轮收敛后 63.96/63.99（§1.1）。

### 1.3 当前进程内最优（2026-12-16 收官，k15 融合 + POPULATE + PF32K + TAIL15）

- **k15（hc_norm+hc_gate_scale 融合，T13）：tg128 14.28/14.30/14.31（launch median 69ms / min 68 / p90 69，轮内 σ ±0.00–0.01）；pp512 65.95/66.16/65.51。两项硬目标（pp512 ≥62.16、tg128 ≥13.91）全部达成。** 分块 A/B 同场对照：k13 = tg128 13.56–13.65（median 72）、pp512 64.5–64.9。
- 演化：k11（PLE 在 rdata）12.59/11.84/12.01 → k12（PLE 在 GGUF）13.08/13.21/13.27 → +T9 POPULATE 13.64/13.61/13.68 → +T10 PF32K 13.73 → +T11 TAIL15 13.69/13.69（= k13）→ **+T13 融合（k15）14.28/14.30/14.31**。
- 标准环境（相对 §0.1 追加）：`FLAGOS_CPU_AARCH64_RDATA_POPULATE=1`、`FTT_PF_BYTES=32768`、`FTT_MOE_TAIL=15`、`FTT_CPU_BALANCE_TAIL=15`；artifact = `~/qwen4-work/ggml4k15/`。
- T12 的"硬件天花板 ≈13.8–14.0"已被 k15 修正（该估算把胶水逃逸链当不可动税，见 T13 结论 2）；GEMV 部分仍贴带宽墙。**距 15 仍需结构性改变（MTP，见 §5），但起点已从 13.7 抬高到 14.3。**

## 2. 有效优化（按时间线）

### T1 FTT_PREFILL_RELAXED=1（tile-owner 运行时开关）—— 有效

- **数据**：独立 prefill probe 29.4 → **64.39 tok/s**（2.2×）。
- **为什么有效**：prefill 的 tile-owner 调度让每个 tile 的所有算子由同一线程顺序完成（激活驻 L1/L2），关掉它则每算子跨线程同步，m=512 的宽 GEMM 摊不平 barrier。详见 `QWEN4_35B_A3B_REPORT.md` §3.4。
- 性质：运行时环境变量，无代码改动、无数值风险。

### T2 FTT_MOE_SCHEDULE=slot —— 有效（decode 稳态基座）

- MoE decode 用 slot 调度：每线程认领一段专家行流，长连续读。C_gate_up 相位实测约 **45 GB/s**（8 线程、4kB 文件页），是全部相位里最贴 DRAM 的。
- 与 T5 的 prefetch 配合后成为 decode 稳态 76ms 的基础。

### T3 PLE gather 预取 FLAGOS_CPU_AARCH64_PLE_WILLNEED=1 —— 有效（prefill）

- **数据**：进程内 prefill launch 9.9s → 8.5s（单 launch -1.4s）；修复后最好 rep 8.305s。
- **机制**（provider `ple_willneed()`，flagos-cpu-aarch64.cpp:1877）：POOL=file 下 PLE n-gram 表（~11GiB）被 gather 的行首次触碰 = 在 gather 内部**串行**吃一个 NVMe major fault；launch 前把本批 token 涉及的行 `madvise(MADV_WILLNEED)`，内核并行排队读，gather 时变页缓存命中。
- **代价/边界**：预取本身会把 ~11GiB 读进页缓存 → 驱逐专家页（这正是 N7 tg 恶化的另一半，decode 密集场景要权衡，见 N8 对照）。

### T4 k9：logits GEMV Q6_K 四行分组 dot_rows<q6_k,4> —— 有效（本轮最大计算优化）

- **改动**：`simt.cpp.jinja` m=1 分支，对 `weight_encoding==Q6_K && n%4==0 && n≥65536` 的站点（实际只有 logits，n=248320）用 `dot_rows<q6_k,4>` 真交错四行；非均匀行距/掩码回退标量体。逐行累加链、块顺序、store 与标量形式一致 → **结果位一致**。
- **数据**（独立 probe，128 步）：
  - logits 站点 11.08 → **10.28 ms/步**（417MB/步：~37.6 → 40.6 GB/s）；
  - 步级 **max 401–759ms → 87–89ms**（延迟尖峰被四条独立链吸收）；
  - A/B 2×2（k6/k9 交替、rdata 硬链同 inode）k9 两轮全胜：13.06/13.01 vs 10.17/10.78（k6 侧受板子坏态影响，但 steady64 与 max 的差异方向一致）。
- **数值门**：分进程 dump step 8/16/32 的 logits+gdn_state.recurrent，`torch.equal` 全部位一致（协议见 P3）；板上 native kernel 测试 34 项 + Q6CHECK_OK。
- **为什么有效**：单行 GEMV 的累加链是串行的，一个 superblock 的 DRAM 延迟直接暴露；4 行交错 = 4 条独立依赖链 + 每次激活加载服务 4 行 → 内存级并行（MLP）填满延迟；同时也把 DRAM 尖峰摊平（max 拉平比均值下降更重要——坏态步的 300–800ms 尖峰正是被它消掉的）。

### T5 prefetch 距离 8KiB（FTT_PF_BYTES，历史）—— 有效

- 2026-12-01 板测：4kB 文件页映射的 GEMV 只有 25–41 GB/s；`prefetch_bytes(row+distance)` 从 4KiB 提到 8KiB 恢复到匿名映射的 ~41 GB/s。现为默认值（quantized_ops.h:43 `FTT_CPU_PREFETCH_BYTES 8192`），运行时可用 `FTT_PF_BYTES` 覆盖。

### T6 OMP_WAIT_POLICY=passive —— 有效（进程内 decode）

- **数据**：进程内 launch 稳态 median 80.5–81.0 → **77.0ms**（2×2 交叉 A/B）；尾部 max 163–199 → 87–94ms。
- **为什么有效**：llama.cpp 的 ggml-cpu 线程在图间隙自旋（active），与 FM 的 OMP worker 抢 8 个核；passive 让它们睡眠，FM launch 独占核。独立 probe 无此干扰，所以该开关只影响进程内口径（数字与独立 probe 的差距由它抹掉了一大半）。

### T7 进程内配置修复（manifest hash + share_map 路径）—— 修复的是"测到假数据"

- **现象**：k9 首测进程内 10.20 tok/s（低于 k6 的 12.5+）。
- **根因**：`SHARE_MAP` 导出 k9 路径，但 manifest 里 `share_map` 行仍声明 k6 路径 → provider 字符串比对失败，打印一句 "FLAGOS_CPU_AARCH64_FM_MANIFEST is set but unusable" 后**静默回落 llama.cpp 原生 kernel**，测的是 llama.cpp 的数字。
- **修复**：sed 改 manifest（libflagmega_generated.so 路径+hash、share_map 路径）→ 12.73/12.54/12.95。
- 教训归入踩坑 P1。

### T8 收敛协议（pp512→tg128 交替轮）—— 有效（定版 pp512）

- pp512 第 1 轮冷启动 60.34（含页缓存冷读），第 2/3 轮 63.96/63.99 收敛。**定版：pp512 过线。**
- 协议本身是测量方法不是优化：连续 pp 进程会把 rdata 全量读热，后续轮次进入好态。

### T9 provider 端 MADV_POPULATE_READ 全量驻留 rdata（k12 结构红利）—— 有效

- **改动**：provider `open_pool()` 的 POOL=file 分支（板上 flagos-cpu-aarch64.cpp），mmap 成功后对整块 rdata 映射 `madvise(MADV_POPULATE_READ)`，env `FLAGOS_CPU_AARCH64_RDATA_POPULATE=1` 门控（默认关），`#ifndef MADV_POPULATE_READ 22` 兜底（内核 6.6.89 ≥ 5.14 原生支持）。失败仅 WARN 继续按需缺页。
- **机制**：POPULATE_READ **同步**完成"读盘 + 填页表"才返回，major（30% 从未被任何 prompt 路由的专家页首触从 NVMe 读）与 minor（每页首次触的页表填充）一并消掉。与 WILLNEED（只发起异步 readahead，返回不保证完成）和 dd 预热（只热页缓存、不建本进程页表）都不同。k12 把 PLE（10.7G）挪出 rdata 后 18.74G 全驻留**首次可行**：全驻留后 MemAvail 23G、watcher 全程 pgsteal/pgscan=0，N7/N8 的页缓存战争结构性结束。`ple_willneed` 在 k12 模式（`ple_row_bytes>0`）只预取本次调用要 gather 的 GGUF 行 span（每 call 16 行），不再有 11G 预取，PLE_WILLNEED 协议不再需要权衡。
- **数据**（进程内收敛协议：清 rdata 页缓存 → 1 次 pp512 热身 → 3 轮 pp512+tg128，三轮全报）：
  - POPULATE=0：tg128 12.90±0.52 / 13.48±0.14 / 13.29±0.38；launch median 72–73、p90 74–77；跑完 experts 驻留 70%。
  - POPULATE=1：tg128 **13.64±0.07 / 13.61±0.17 / 13.68±0.14**；launch median 72、p90 73–74；跑完 **experts 驻留 100%**。
  - tg128 +0.4 tok/s，轮间方差大降（p90 77→73）；pp512 稳态两臂一致（63.5）；warmup pp512 58.04→64.27（populate 后 prefill 也全命中，附赠）。
- **数值面**：只做缺页填充不改字节，无数值风险（同 T3 类别）。表值 13.64 与 launch median 73ms≈13.7 的预测精确吻合。
- **资产**：`~/qwen4-checks/inproc_k12_populate/`（result.txt + 两臂完整 log + watcher 曲线）。

### T10 FTT_PF_BYTES 扫描（进程内新基线）—— 有效（小）

- **数据**（k12+POPULATE=1，tg128，各 2 轮全报）：8KiB（对照 = T9 pop1 臂）13.64/13.61/13.68；16KiB 13.72/13.72；**32KiB 13.73/13.73**；64KiB 13.71/13.71。launch median 全部 72ms，p90 32KiB 收到 72ms。
- 32KiB **+0.1 tok/s（~0.5ms/步）**，组内 σ ±0.01–0.02，差距真实（>5σ）但幅度小。**结论：标准环境固化 `FTT_PF_BYTES=32768`。**
- 为什么 8KiB 不再是最优：T5 的 8KiB 结论出自 4kB 文件页 demand-paged 时代；POPULATE 全驻留后更长的预取距离贴得住满速流；64KiB 略回落（过度预取挤 L2）。
- **资产**：`~/qwen4-checks/inproc_k12_pf/`。

### T11 routed 专家 slot 头 + 跨专家动态尾（FTT_MOE_TAIL，k13）—— 有效（小，+0.1~0.15）

- **改动**：`gemv.cpp.jinja` slot 分支——C 头部 [0, I−tail) 保持 owner 连续流；C 尾按 chunk_c 进单原子池（复用 `ftt_moe_next_c`，B 相 barrier 前已有复位发布）跨专家认领；routed D 移到 section barrier 之后（发布被偷的 C 尾行，D 头+尾池同构，`ftt_moe_next_d`）；env `FTT_MOE_TAIL`（百分比，0=原行为，100/负值回退）。行内算术与 merge 序不变。
- **门**：P3 分进程 dump tail 0/15/25 三方 **BITWISE_EQUAL**；板上 MoE 测试套件 31 passed（新增 5 个位一致变体 + 结构断言测试，改前失败）。
- **数据**（进程内 k13，POPULATE+PF32K 基线，各 2 轮全报）：TAIL=0 13.40±0.35 / 13.56±0.18；**TAIL=10 13.61/13.68；TAIL=15 13.69±0.01/13.69±0.03（最优且最稳）；TAIL=25 13.67±0.00/13.46±0.41**。launch median 全部 72ms（可回收量 0.83ms 在 ms 级 trace 粒度内不可见）。
- 与 T9 前置测量（[ftt-moe-w] busy 上限 0.83ms/步）预测的 +0.1~0.15 精确吻合。**结论：标准环境固化 `FTT_MOE_TAIL=15`**；k13 成为最优 artifact。
- **资产**：`~/qwen4-work/ggml4k13/`（decode 重编，prefill 符号链接复用 k12，rdata 硬链 k12 同 inode 21904）、`~/qwen4-checks/inproc_k13_tail/`。
- 副产品：tailed 形态的 routed D 落在 MARK(2) 之后的 D_down 桶，相位归因更干净；构建陷阱见 P10。

### T12 全站点归因（[ftt-site] 聚合，THP-all 零缺页态）—— 72.6ms/步 的完整分解

- **方法**：函数站点（每内核对象覆盖其共享层群）之和 61.4 + logits 9.8 + glue 1.4 ≈ 72.6 ✓；事件级按 call site 分组（call 与 function 覆盖同一工作，分组表即真值）。
- **分解（ms/步）**：MoE 融合核 20.2 / logits 9.8 / qkv 6.6 / hc 四投影 6.5 / out_proj 5.1 / recurrent(GDN core) 5.0 / z（GDN 门投影）3.8 / attention 机制（q/gate/k/v proj+combine+output）~5.5 / norms/casts/glu 胶水 ~5 / 卷积 0.6 / 其余 ~2.5。
- **结论：decode 端到端带宽饱和。** qkv 270MB@6.6ms=41GB/s、MoE 775MB@16.2、logits 417MB@9.8——全部贴 ~40–45GB/s 墙（72.6ms×~41GB/s≈3GB/token 权重流量，与激活字节模型吻合）。可挖的只剩 compute-bound 胶水 ~5ms 与 attention/recurrent 微优化（上限 1–3ms）。**单 token decode 的硬件天花板 ≈ 13.8–14.0；15 需要结构性改变（MTP 2-token 步进摊薄 dense 权重：logits+qkv+out+z+hc ≈ 32ms/token 的读取每 2 token 摊一次）。**
- **修正（同日 T13）**："天花板 ≈13.8–14.0" 的前提是胶水逃逸链不可动；opt-in 融合落地后 k15 实测 **14.28–14.31**（median 69ms）。带宽墙结论对 GEMV 部分依然成立，被修正的是"胶水不可压缩"的隐含假设。15 仍需 MTP 的判断不变。

### T13 k15：hc_norm + hc_gate_scale 融合（opt-in 属性门控）—— 有效，两项硬目标达成

- **背景**：N10 因"不动共享代码"叫停 hc_norm 融合，但留了口子："若政策允许 opt-in 属性门控（默认关、仅 qwen4 importer 显式开启）可重启"。2026-12-16 该路线放行，分两步实现：k14 = 仅 hc_norm 融合，k15 = k14 + `hc_gate_scale` 新算子（同一 `--fused-hc-norm` 开关控制两族）。
- **方法**：
  - `nn.norm_apply` 新增 `wider_parameters` 属性（默认 False，False 时不写入序列化，默认路径零变化）：允许 scale/bias 覆盖归一化轴之前的维度，端对齐 + 单位维广播；`round_before_scale=True` 保留旧链 norm→mul→cast 的 bf16 舍入边界。每处 hc_norm 一个 norm_apply 替代 norm / gamma 物化 / mul+cast 三核链，gamma 作为端对齐 (hc,e) 广播 scale 进 rdata（k15 rdata 比 k12 小 8448B）。
  - auto_distributed solver `norm_providers.py`：`policies[axis:]` → 端对齐切片 `policies[value.rank - scale.rank:]`。等秩参数下两式数学恒等（存量模型走原语义），仅 wider 节点取到更前的 policies——这正是 N10 首版 k14 的 solver 失败点（rank-2 IRSchemaError 全候选被弃）。
  - 新算子 `nn.hc_gate_scale`（sigmoid→×2→外积链单核化）：IR 定义/函数式/广播 inference/candidate provider/实现注册/渲染器/Triton+C++ 模板全链新建，仅 qwen4 importer 在 `--fused-hc-norm` 下发射；三处 bf16 舍入边界（store_as）逐位复现旧五站点链，单测 rtol=0/atol=0 通过。
  - **渲染器表达式坑（新 P 级教训）**：渲染器字段值先过 Python `ast.parse`（C++ 侧 `cppexpr` filter），整型常量的 `LL` 后缀由 translator 自动生成；直接写 C++ 风格 `8192LL` 会 CodegenError（invalid decimal literal），写 `/` 会被翻成浮点除法。渲染器必须写纯 Python 表达式：`//` 整除、`%` 取模、无后缀整数。
- **数值门（P3 分进程）**：seed 7、33 步，step 8/16/32 的 logits + gdn recurrent，k13 vs k15 六项 `torch.equal` **逐位一致**（`/tmp/q15_gate.sh`）。
- **数据（分块 A/B，2026-12-16 15:47–15:55；每块先 `POSIX_FADV_DONTNEED` 清掉对方版本 rdata 再进场，驻留实测 0%→100%；1 次 pp512 热身 + 3 轮 pp512/tg128；pp WILLNEED=1 / tg WILLNEED=0（N8），tg 开 launch trace（P4）；标准环境 POPULATE=1 + PF32K + TAIL15 + BALANCE_TAIL15）**：

| 版本 | pp512（三轮） | tg128 表格值（三轮） | launch median/min/p90 |
|---|---|---|---|
| k13 | 64.55±0.50 / 64.50±0.29 / 64.90±0.14 | 13.56±0.21 / 13.65±0.02 / 13.61±0.03 | 72 / 71 / 72–73 ms |
| **k15** | **65.95±0.02 / 66.16±0.02 / 65.51±0.02** | **14.28±0.01 / 14.30±0.00 / 14.31±0.01** | **69 / 68 / 69 ms** |

  - 中间态 k14（仅 hc_norm 融合，非分块协议 13:26–13:33，数字不与上表同口径混比）：tg128 13.74–13.85、median 70–71ms、pp512 66.5–67.2。两级归因：hc_norm 融合 −1.5~2ms/步，hc_gate_scale 融合再 −1~2ms/步，合计 median 72→69。
- **结论**：
  1. **tg128 14.28–14.31 ≥ 13.91（+2.7~2.9%）、pp512 65.5–66.2 ≥ 62.16（+5.3~6.5%）：两项硬目标在 llama-bench 进程内口径全部达成。**
  2. T12 的"硬件天花板 ≈13.8–14.0"被修正：该估算把 norms/casts/glu 胶水 ~5ms 当作不可动税；GEMV 部分确实全贴带宽墙，但融合掉逃逸链后 median 再降 3ms。天花板只对"不融合"的结构成立。
  3. 方差塌缩到 ±0.00–0.01（k13 为 ±0.02–0.21）：POPULATE 全驻留 + 分块清缓存协议下 P4 双态不再出现；k15 三轮 launch p90=median=69ms 零尖峰。
- **对路线图的影响**：缺口 1（hc_norm）+ gate_scale 链完成；缺口 2–3（glu 尾/QSA combine）可按同一 opt-in 门控模式复制；MTP（通往 15）起点从 13.7 抬高到 14.3。
- **资产**：`~/qwen4-work/ggml4k15/`（decode+4 prefill，rdata 单 inode 硬链）、`~/qwen4-checks/inproc_k15_block/`、`/tmp/q15_{build,gate,block}.sh`、`/tmp/q14_ab/`（k14 中间态数据）、`/tmp/q4_dump_k1{3,5}.pt`（门 dump）。

## 3. 无效方法（同样重要）

### N1 Q4_0 四行分组（k7 实验）—— 回归，弃用

- q4_0 编码的 dot_rows 分组在板上 A/B 回归（数字见 12-11 会话记录）。
- **为什么无效**：Q4_0 的块结构（每 32 权重 2 字节 scale + 16 字节 payload）按 4 行交错时，每块的解包/移位开销 ×4 行重复，且 q4 行只有 18B/32w，行间地址跨度小、单行 MLP 本来就不缺——分组只加开销不加拉宽。

### N2 小 n Q6_K 分组（k8 实验：attention_1/9/10 的 q/gate_proj，n=4096）—— 回归，弃用

- k8 = logits + 6 个小 n 站点都分组：A/B 总体仍赢（MoE 拖尾波动掩盖），但**站点级**小 n 站点各 +0.7ms（~5.5ms 站点 +13%）。
- **为什么无效**：n=4096 / 4 行组 / 8 线程 ≈ 每线程只有 128 个组迭代，组头开销（uniform 检查、4 个 lambda 间接、4 路掩码）摊不平；而 DRAM 流时长反而由行数决定。**阈值 n≥65536 写进模板**（k9 形态），注释里说明了测量依据。

### N3 E 杆：file 池 MADV_COLLAPSE 折叠 2MB 大页 —— 平台不支持，关闭

- **假设**：4kB 文件页 TLB 未命中拖慢 GEMV（45 vs 54GB/s 差距的一部分），若 pool 能折叠成 PMD 文件大页（FilePmdMapped>0）可提升。
- **实证**（`/tmp/q4_smaps_check.sh`）：bench 运行中 16 次采样 `/proc/<pid>/smaps` rdata.bin VMA：**KernelPageSize 全部 4kB、FilePmdMapped=0** → 从未折叠。
- **根因**：内核 6.6.89 的 ext4 页缓存**没有 large folio 支持**（上游 6.8 才进 iomap large folio），只读文件映射里没有 2MB 可折叠对象；provider 里 `collapse_pool_locked()`（MADV_COLLAPSE=25，首个 plan 时调用）对该映射无对象可折，也不报 WARN（成功分支的 INFO 只在 TRACE=1 打，这是最初排查困惑点）。
- **替代方案评估**：rdata 拷进 tmpfs（shmem 可折叠）需 29.95GB 匿名 + PLE 11.5GB > 30GB 物理内存 → 不可行；hugetlbfs 需重启预留 → 不做。**结论：此内核上 E 杆无解，已关闭。**

### N4 SVE —— 无效（前期结论）

- A720 的 SVE 与 NEON 128bit 吞吐相同（见 REPORT §4），换 SVE intrinsic 无收益。

### N5 shared GGUF 文件页 / 双份权重桥接 —— 无效（历史，详见工作周报 2026-12-04）

- 共享 GGUF 文件页实测否定（decode 下降）；双份权重 38.4GB > 板子内存。

### N6 dot_rows<8>（R=8 更深交错）—— 未实施，评估为高风险

- R=8 需要 16 条 fp32x4 累加链常驻 > A720 32 个 SIMD 寄存器 → 必然溢出到栈，大概率回归。记录备查，不执行。

### N7 tg-only 连续收敛序列 —— 失败，且暴露根因

- **数据**：连续 4 个 tg-only bench 进程：10.45±1.54 → 9.77±2.27 → **6.80±4.69** → 8.84±3.07（越跑越差，±4.69 表示 rep 之间剧烈分裂）。
- **根因**（`free -g` + meminfo 实证）：buff/cache 23GB < rdata 29.95GB；PLE 表 ~11GiB + rdata 29.95GiB ≈ 41GiB 争 30GB。每个新进程 warmup prefill 触发 PLE gather → PLE 页进缓存驱逐专家页 → tg rep 里专家按步从 NVMe major fault（坏 rep ≈ 100–300ms/步 ≈ 3–6 tok/s）。**独立 probe 没有 PLE、没有 llama.cpp，所以它的 76ms 稳态不受此战争影响**——这就是两个口径 decode 差距的结构性来源。
- 推论：进程内 tg128 的可达上限被"专家页驻留比例"钉死，单纯收敛协议拉不平（与 pp512 不同，pp 的全量流反而把权重读热）。

### N8 PLE_WILLNEED=0 的 tg-only 对照 —— 证实 N7 因果链

- **数据**（连续 3 个 tg-only 进程，紧接 N7 的恶化序列之后跑）：
  - WILLNEED=1（N7）：10.45±1.54 → 9.77±2.27 → **6.80±4.69** → 8.84±3.07（逐轮塌方）
  - WILLNEED=0（本对照）：10.91±1.52 → 10.85±0.98 → 10.50±1.92（**稳定不塌**）
- **结论**：塌方是 PLE 预取造成的——每个新进程的 warmup prefill 触发 `ple_willneed` 把 ~11GiB PLE 表读进页缓存，逐批驱逐专家页，跨进程累积成灾（±4.69 的 rep 分裂 = 专家 major fault 步）。关掉预取则无大规模驱逐，代价只是 warmup prefill 里 PLE gather 行按需串行 fault（tg-only 场景可接受）。
- **边界**：WILLNEED=0 也只到 ~10.9（前序序列已把缓存打乱，无 pp512 全量重热）。**tg128 的最优协议应是：先跑一轮 pp512 把 rdata 全量热起来，再跑 tg128 且 PLE_WILLNEED=0**（避免预取驱逐）——本记录轮未再执行（按约定停止），留作下轮第一个实验。prefill 场景结论不变：WILLNEED=1 对 pp512 明确有效（T3）。

### N9 THP 匿名大页（k12 布局重测）—— 带宽假设证伪，median 零收益，不必移植 provider

- **背景**：N3 时代 THP expert_bank 回退被 29.5G 挤兑污染无法归因；k12 后 17.4–18.7G 匿名可行，独立 probe 干净重测（tg2，32 warmup+128 步，各 2 轮全报，每轮先 cat 热文件页）。
- **数据**：
  - off（热 4kB 文件页，无 PTE 预建）：overall 12.797/13.219，median 78.09/73.40，max 83.08/328.93（测量步内 minor fault 污染，非公平对照）。
  - explr（expert_bank+output_weight → 17.4G 匿名大页）：overall 13.219/12.908，median 72.55/72.67，max 281.34/390.10（离群）。
  - **all（全部 18.74G 匿名大页）**：overall **13.812/13.819**，steady64 13.79/13.79，median 72.38/72.31，min 71.69/71.71，**max 73.48/73.32（两轮零离群）**。
  - 门：P3 分进程 dump **位一致**；smaps 实证 **17952 MiB AnonHugePages**（P6：看 smaps 不看日志）。`output_weight` 子串顺带命中 10 个 attn_output 小张量（无害）。
- **结论**：
  1. **median 72.3–72.7 vs 进程内 POPULATE 基线 72.0：大页零带宽收益。** N3 的"45 vs 54GB/s = 4kB 文件页 TLB 损耗"假设在全驻留 + PTE 热状态下证伪——当年匿名 54GB/s 是"页已 fault"的状态红利，不是页大小红利；POPULATE_READ 用 4kB 页拿到同样效果（T9）。
  2. THP 的真实价值 = 零缺页稳态（all 臂 max≈median）——进程内已由 T9 达成（p90=median≈72），**provider 移植取消**。
  3. all 臂 13.81 vs 进程内 13.73 的 ~0.4ms = llama.cpp 进程开销（与 P4 一致）。
  4. explr 的 281/390ms 离群仅 2 样本且 off 臂亦有 328ms——板上偶发噪声或残余 compaction，不下定论。
- **路线图影响**：内存侧杠杆（全驻留 + PTE 预建 + 32KiB 预取）**全部用尽**；到 15 只剩计算/调度：routed 专家尾巴均衡（C 相 wall 含等待成分，量待 profile）+ others ~34ms 归因。
- **资产**：`~/qwen4-checks/thp_k12/`。

### N10 hc_norm 三核融合（缺口 1）—— 共享编译器契约改动被叫停，完整负结果留档

- **目标**：消除每层 2 处（hc_attn/hc_ffn）的 5 站点逃逸链（T12 归因 ~2ms/步，launch 开销主导：gamma 物化复制核 15µs/实例纯固定税，64KB 往返带宽成本仅 ~3µs）。方案：hc_norm 改写为单 `norm_apply`（gamma (hc,e) 作为端对齐广播 scale，`round_before_scale=True` 保留旧链 bf16 舍入边界 → 数值逐位一致，含等价单测验证）。
- **必然波及面（实证）**：融合要求 `nn.norm_apply` 接受覆盖归一化轴之前维度的 scale——该契约在**共享 IR 层**（`ir/ops/nn/norm_apply.py`），`math.mul` 强制同形、广播必须显式、物化不可避免。实现需改 3 个共享件（op 契约 + ftt vectorize 规则 + 共享 descriptor 偏移生成）；真实构建到 auto_distributed 即失败：`AutoDistributed produced no candidates for 'decode_linear_0_hc_attn_norm_norm'`（solver 的 `norm_providers.py` 用 `policies[axis:]` 构造 scale 的 DistributedType，rank-2 直接 IRSchemaError 全候选被弃）——即还需第 4 个共享件。**契约级共享改动没有模型/芯片门控的干净切面**（op 语义是目标无关的）。
- **决定**：按"不动编译器共享代码"的约束全线回退（4 源文件 + 2 测试，板上 ~/fmport 与本地均已还原并跑绿：norm 相关 13 passed 原样；qwen3 分片/fp8 失败经改动前代码复跑证实为预存在环境项）。失败构建 `~/qwen4-work/ggml4k14` 已删。
- **对路线图的影响**：缺口 1–3（hc_norm/glu 尾/QSA combine 链融合）同属一类——都要动 elementwise 融合机制或算子契约（共享），**整族在当前约束下关闭**。缺口家族的量（~2–3ms/步）转入"若未来政策允许 opt-in 属性门控（默认关、仅 qwen4 importer 显式开启）可重启"的备而未用清单。
- **资产**：`/tmp/q14_*.sh`（构建/门/A/B 脚本）、本节设计要点（round_before_scale 数值等价论证可直接复用）。
- **后续（同日）**：opt-in 门控路线放行并按本节设计落地成功——k14（hc_norm 融合，tg128 13.74–13.85）→ k15（+hc_gate_scale，tg128 **14.28–14.31**，median 72→69ms，P3 门逐位一致）。完整记录见 **T13**。本节的负结果价值：等价论证与 solver 失败归因被直接复用，两步实现零数值返工。

## 4. 踩坑记录（测量协议铁律）

### P1 SHARE_MAP 路径必须与 manifest 声明逐字符一致

不一致 → provider 判 manifest 不可用 → **静默回落 llama.cpp 原生 kernel**，测到的是假 FlagMega 数字（T7 的 10.20）。排查特征：stderr 只有一行 "…FM_MANIFEST is set but unusable…"。

### P2 A/B 必须硬链 rdata 同一 inode

两个 artifact 各自 31.6GB rdata = 63GB 争 30GB 页缓存 → A/B 差异是**缓存互逐**不是计算差（k8 首次 A/B 假回归 +11ms 即此）。协议：`rm kX/rdata.bin; ln k6/rdata.bin kX/rdata.bin`，`ls -i` 验证 inode 相同（k9=23533）。

### P3 数值门必须分进程

同进程先后加载两个 runtime，reset() 不彻底 → 第二个运行被状态污染产生**假失配**（k8 首次 gate 假失败 rel 0.23/maxabs 2.16；k6-vs-k6 同进程自对照复现出完全相同的假数字实锤）。正确协议：分进程各跑、把 step 8/16/32 的 logits+gdn_state.recurrent 落盘 `/tmp/*.pt`，再 `torch.load` + `torch.equal`（板上 `/tmp/q4_k8_diff_dump32.py`）。

### P4 板子双态（页缓存驻留态）—— 一切"波动"的第一嫌疑

好态 launch median ~77ms；坏态 86–94ms+尖峰（专家页被逐）。进程内 bench 表数字随之 9.6–13.0 波动，**与热无关**（实测 thermal 35–38°C）。对策：launch 级 trace（`FTT_CPU_TRACE=1`，regex `flagmega_main workers=8 ([0-9.]+)s`）取 steady64 做可靠指标；正式数字用收敛协议（§T8）+ 多轮全报。

### P5 站点级计时的 MoE 拖尾污染

小叶子站点（out_proj/qkv 等）逐层 10× 方差（0.16 vs 1.54 ms/步）——slot 调度的等待尾巴混进站点计时，**"out_proj 35GB/s"是伪带宽**。可信分解只有两个：launch 级总量 + MoE 内部 `[ftt-phase]` 分相（A_router 2.22 / B_topk 0.24 / C_gate_up 18.69 / D_down 1.23 / D_merge 0.24 ms/步，站点外杂项 ~4.9ms）。

### P6 大页验证别看日志看 smaps

`/proc/<pid>/smaps` 的 `KernelPageSize` / `FilePmdMapped` 是 ground truth；provider 的 collapse INFO 行受 TRACE 门控，失败也可能静默（N3）。

### P7 工具/环境坑

- 板上 mawk 无 `match(arr)` 语法 → python 重写聚合（`/tmp/leafagg2.py`）；
- 本地 harness 阻断长 sleep → 用 Monitor until-loop；
- `grep -r ~/qwen4-work` 会扫 31GB rdata 挂起 → 定向路径；
- llama-bench `-o md` 表数字含进程冷启动效应，与 launch 级 steady 是两个量（表 9.65 vs steady 76ms≈13.0）。

### P8 被杀 bench 留下的缓存态会污染下一组测量

smaps 探测中途 kill bench 后 30 分钟内的测量都受其残留页缓存态影响——对照组之间留恢复间隔或显式重置基线（跑一轮 pp512 热身）。

### P9 [ftt-phase]/[ftt-site] 的"层"是共享内核代码对象，不是层——不均衡归因差点被带偏

40 层 MoE 映射到 **11 个编译内核实例**（同形状层共享同一份生成代码与函数级 static：相位数组、launch 计数、[ftt-moe-w] 打印）：linear_3 的一个内核实例覆盖 11 层（其 [ftt-moe-w] 行数 14080 = 11 层 × 160 步 × 8 worker；其余实例 1/2/3/4/5/6 层，合计 40）。**相位序列累计的是全部共享层的时间**——"同形状层间 10.7× wall 差异"实为共享计数差异，不是等待；按"min 层 = 纯工作量"推等待全是错的。唯一可信的不均衡测量是 **[ftt-moe-w] 每次调用的 busy**（打印后数组清零，逐调用独立）：FTT_MOE_WORKER_TRACE>0 打开，stderr 输出，格式含每 worker 的 A–M 秒数与 busyA–busyM。2026-12-16 实测（THP-all 零缺页态）：五相位合计可回收 0.83ms/步，straggler 均匀分布（非慢核）。

### P10 k13 构建必须从 k12 的 IR resume，不是 k3 的

`flagmega resume --input k3/decode/ir/final.py` 产出的是 PLE-in-rdata 旧布局（rdata 29.95G），与 k12（PLE 在 GGUF，18.74G）sha 不同——构建脚本的 rdata 断言（对照 k12 的 index sha256）拦住了它。正确源：`~/qwen4-work/ggml4k12/decode/artifact/ir/final.py`。断言 + `ls -i` 同 inode 校验（P2）应成为每次 artifact 重建的固定步骤。

### P11 SITE_PROFILE 的相位计时在 tailed 形态下 +4.2ms——仪表形态相关，勿用带站点计时的运行做性能结论

k13 首次 profile（qwen4_tg2 + FTT_CPU_SITE_PROFILE）median 76.7ms vs 进程内 72.6ms。隔离实验（k13 无 SITE_PROFILE，THP-all，各 1 轮）：TAIL=0 median 72.892（max 150.59 尖峰、overall 13.555）；**TAIL=15 median 72.45 / max 73.446（零尖峰）/ overall 13.796**——tail=15 干净且优于 tail=0，76.7ms 是该次带 SITE_PROFILE 运行的仪表开销（相位计时宏与 tailed 代码路径的交互），生产运行不开 SITE_PROFILE 无影响。结论：带 SITE_PROFILE/TRACE 的运行只用于归因，不用于性能比较；tail=15 的独立口径 13.80 为当时最好 standalone 数字。


## 5. 剩余差距与备而未用的方向

**2026-12-16 更新（k15 收官）**：进程内最优 tg128 **14.28–14.31**（k15 = k13 + hc_norm/hc_gate_scale 融合，T13；launch median 69ms，pp512 65.5–66.2）。**两项硬目标（pp512 ≥62.16、tg128 ≥13.91）已全部达成。** 距 15 tok/s（66.7ms/步）还差 ~2.3ms/步。T12 分解中 GEMV 仍全贴带宽墙；胶水逃逸链的大头（norms/casts/gate_scale ~5ms 中的 ~3ms）已被 T13 融合吃掉。

| 方向 | 预期 | 状态 |
|---|---|---|
| ~~THP expert_bank+logits（匿名 2MB 页重映射 17.4G）~~ | **证伪（N9）**：median 零收益，N3 的 TLB 假设不成立；POPULATE 已拿到其全部价值 | 关闭 |
| ~~routed 专家 slot 头 + 跨专家动态尾~~ | T11：TAIL=15 +0.1~0.15（与 0.83ms busy 上限吻合），已固化 | 完成 |
| ~~others ~34ms 归因~~ | T12：完整分解完成——qkv 6.6/hc 6.5/out 5.1/recurrent 5.0/z 3.8/attention ~5.5/GEMV 全部贴带宽墙 | 完成 |
| ~~缺口 1：hc_norm 链融合~~ + gate_scale 链 | **T13 完成（opt-in 门控落地）**：k14 −1.5~2ms、k15 再 −1~2ms，median 72→69，P3 逐位一致 | 完成 |
| 缺口 2–3：glu 尾 / QSA combine 链融合 | 按 T13 同一 opt-in 门控模式复制（norm_apply wider_parameters 契约已就位）；N10 估算族余量 ~1–2ms/步 | **下一步候选** |
| **MTP 2-token 步进（结构性，通往 15+ 的主路）** | 理论 14–16.5 tok/s（形态 A/B，见可行性报告）；门槛 = MTP top-1 接受率 p（分离循环 p≥0.875、融合 p≥0.725）；k15 后基线 69ms/步，MTP 摊薄收益更明显 | **可行性分析完成（2026-12-16）：`QWEN4_35B_A3B_MTP_FEASIBILITY.md`**。GGUF 有完整 blk.40 MTP 层、llama.cpp 库层要件全在（MTP ctx / h_nextn 管线 / seq_rm 回滚），缺驱动循环 + 3 个 FlagMega 新件。**下一步：Stage 0 的 p 测量（1–2 天，零 FlagMega 改动）是 go/no-go** |
| attention/recurrent 微优化（compute-bound 部分） | 胶水大头已融合，余量收窄；recurrent 内核模板属共享件，走 opt-in 门控可行但收益封顶 ~1ms | 备选 |
| ~~tg128 最优测量协议（pp512 热身 + WILLNEED=0）~~ | 被 T9 取代（全量驻留 > 热身协议）；T13 起用分块清缓存协议（q15_block.sh） | 完成 |
| ~~FTT_PF_BYTES 扫描~~ | T10：32KiB +0.1 | 完成 |
| ~~MoE C 相带宽 45→54GB/s（N3 平台受限）~~ | k12 后匿名 THP 路径解锁 | 并入第一行 |
| dot_rows<8> | 寄存器压力，大概率回归 | N6，不执行 |
| 进程内 vs 独立 probe 的非 launch 开销 | 好态 0–2ms/步 | 已摸清（P4） |

## 6. 板上资产索引

- `~/qwen4-work/ggml4k15/`：**当前最优 decode+prefill 包**（T13 融合，数值与 k13 逐位一致；rdata 五份单 inode 硬链）；`~/qwen4-checks/inproc_k15_block/`：T13 分块 A/B 全套数据
- `~/qwen4-work/ggml4k13/`：融合前基线包（A/B 对照臂）；`~/qwen4-work/ggml4k14/`：k15 中间态（仅 hc_norm 融合，20G，已被 k15 取代，可删腾空间）
- `~/qwen4-work/ggml4k9/`：rt.so 来源（`libflagmega_rt.so` 各版本通用）+ 历史 decode 包
- `~/qwen4-work/ggml4k6/`：基线 decode 包 + prefill 程序（k9 的 prefill 仍指向 k6 .so）
- `~/clean/ggml-flagos-fm/`：provider 源码（ple_willneed :1877、collapse :820、首个 plan :2006、SHARE_MAP 校验 :555）；源备份 `flagos-cpu-aarch64.cpp.bak-pre-populate-20261216`（T9 改动前）
- 脚本：`/tmp/q15_build.sh`（k15 构建）、`/tmp/q15_gate.sh`（P3 门 k13vs15）、`/tmp/q15_block.sh`（分块 A/B，**k13 之后版本对照的标准协议**）、`/tmp/q14_{build,gate,ab,pp}.sh`（k14 中间态）、`/tmp/q10_dump.py`（门 dump）、`/tmp/q4_group_res.py`（驻留检查）、`/tmp/q4_drop_file.py`（单文件页缓存清除）、`/tmp/q4_formal_ab.sh`（收敛协议）、`/tmp/q4_k8_diff_dump32.py`（旧数值门）、`/tmp/q9_build.sh`（k9 构建）
- `~/qwen4-work/ggml4k12/`：k13 前基线包；`~/qwen4-checks/inproc_k12_populate/`、`~/qwen4-checks/inproc_k12_pf/`、`~/qwen4-checks/thp_k12/`：T9/T10/N9 全套数据
- 本地 repo 改动（未提交，按约定等用户指示）：`simt.cpp.jinja`（T4）、`quantized_ops.h`（dot_rows_q6）、`test_native_quantized_kernels.py`、`gemv.cpp.jinja`、`decode.cpp.jinja`、`qwen4_prefill_probe.py`、k10–k12 的 balanced_loop/PLE-GGUF 改动（`balanced_loop.h`、`gguf.py`、probe 三件套）；**k14/k15 融合改动（T13）**：`norm_apply.py`（wider_parameters/round_before_scale）、`hc_gate_scale.py` 新算子全链（IR/functional/inference/provider/实现注册/渲染器/Triton+C++ 模板）、`norm_providers.py`（端对齐切片）、`policy.py`、`simple.py`、`gguf.py`（--fused-hc-norm 门控分支）、`qwen4_compile.py`、`test_hc_gate_scale.py` 等新测试
