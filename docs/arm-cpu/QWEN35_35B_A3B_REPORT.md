# Qwen3.5-35B-A3B Q4_0 在 ARM CPU 上：llama.cpp 主入口，FlagMega 做 prefill 和 decode

> ARM CPU 上已实现以 llama.cpp 为主进程、由 FlagMega 执行 Qwen3.5-35B-A3B 的全流程，prefill 比 llama.cpp 原生快 43%–91%，decode 快 15%–17%，精度更接近 F32 参考。（基线为 2026-12-12 clang-19 + KleidiAI 重测值；pp4096 的 +91% 含 stock 基线在该项回归的因素，见 §3.4。）

**板子**：Radxa Orion O6N。12 核（用 `taskset -c 0,1,6-11` 绑定 8 个 A720 大核），30 GiB 内存，内核 6.6.89，governor performance，模型从 NVMe 加载。

**模型**：`Qwen3.5-35B-A3B-Q4_0.gguf`，19.40 GiB。共 40 层，其中 30 层 GDN、10 层全注意力；256 个专家取 top-8，另有一个 shared expert。

**方案**：结构和 Hexagon 的 ggml-flagos provider 一样（`flagos-dev/ggml-provider/flagmega/hexagon`）。主进程是没改过的 llama.cpp（`llama-completion` / `llama-bench` / `llama-server` / `llama-perplexity`），模型计算图和全部内存由 llama.cpp 构建和分配。provider 把每张整模型图交给 FlagMega 编译出的 CPU 程序执行。权重和序列状态都只有一份，用的就是 llama.cpp 自己的张量。

**代码**（目前都只在本地提交，还没有 push）：

| 仓库 | 分支 | 提交 | 内容 |
|---|---|---|---|
| [`liuyanjeankerr/FlagMega-llama`](https://github.com/liuyanjeankerr/FlagMega-llama) | `arm-cpu-qwen35-moe` | `a39c068`（报告在其后的提交里） | CPU 程序与 kernel；`scripts/arm_cpu/build_ggml.py` 一条命令构建；manifest 导出；share map；`libflagmega_rt` |
| [`kevinzs2048/ggml-flagos`](https://github.com/kevinzs2048/ggml-flagos) | `cpu-aarch64-flagmega-provider` | `81be265` | cpu-aarch64 provider：ggml 图 ↔ FlagMega 程序、prefill chunk 规划、KV 和 GDN 状态的放置 |
| llama.cpp | ggml-flagos 子模块（`7a7142b20`） | — | 未修改 |

下文数字凡未注明的，都是 2026-12-10 至 12-11 在板上实测的。

## 0. 摘要

| | llama.cpp + FlagMega（本方案） | llama.cpp 自带 CPU 实现（clang-19 + KleidiAI 重测） | 提升 |
|---|---|---|---|
| decode（llama-bench tg32） | **15.64 ± 0.03 tok/s** | 13.38 ± 0.89 | **+17%** |
| decode tg32 @ 4000 | **13.25 ± 0.04 tok/s** | 11.52 ± 0.02 | **+15%** |
| prefill pp128 | **93.61 ± 1.21 tok/s** | 53.65 ± 5.58 | **+74%** |
| prefill pp512 | **91.12 ± 0.25 tok/s** | 63.62 ± 0.38 | **+43%** |
| prefill pp2048 | **76.34 ± 0.55 tok/s** | 45.96 ± 0.34 | **+66%** |
| prefill pp4096 | **62.85 ± 0.13 tok/s** | 32.94 ± 0.20 | **+91%** |
| 正确性 | 精确模式下，313 token 的 prompt 生成 64 个 token：llama.cpp 进程里的输出和 FlagMega 独立运行**逐 token 相同** | | |
| 精度（llama-perplexity，对 F32 参考的 KLD，llama.cpp 进程内） | 精确 0.002997，放宽 0.002997；Top-1 97.61% / 97.41% | 0.00320，Top-1 97.19% | KLD 低 6% |

- 本方案一列都是 llama.cpp 进程内 llama-bench 的结果，每项 3 轮（2026-12-11）。
- llama.cpp 一列：2026-12-12 用板子当前最佳环境 `build-kai`（clang-19 + KleidiAI v1.32 + NATIVE + OpenMP）重测，合并测法（与旧 `base35.sh` 同口径），每项 3 轮，详见 §3.4。旧 gcc 无 KleidiAI 基线（tg32 14.15、pp512 48.35、pp4096 47.65 等）保留在 §3.4 对照表里。**注意 pp4096 重测回归（47.65 → 32.94），该项 +91% 的领先主要来自 stock 基线变慢，不是本方案变快**；tg32 旧逐项冷启动值 8.52 是伪影，暖机后 13.38。
- prefill 用放宽数值模式（`FTT_PREFILL_RELAXED=1`），见 §5 和 §6。

## 1. 架构

```text
llama.cpp（未修改：llama-completion / llama-bench / llama-server / llama-perplexity）
  └─ ggml-flagos core            （placement 钩子：place_tensors、tensors_placed、tensor_alloc_size、tensor_layout）
       └─ providers/cpu-aarch64   ggml 图 <-> FlagMega 程序：图的识别、prefill chunk 规划、KV 和 GDN 状态的放置
            ├─ libflagmega_rt.so              FlagMega runtime C API：fmr_plan_prefill（chunk 规划）
            └─ FlagMega CPU 程序（每个程序一个 .so）  decode + prefill512/128/32/8，cpu-worker/v1，8 个 worker
```

- **权重只有一份**：provider 持有一个 18.56 GiB 的 rdata 池，所有程序共用，它们的 rdata 镜像 SHA-256 相同。llama.cpp 加载的 653 个 GGUF 张量（18.45 GiB）按 share map 直接放进这个池子：
  - routed experts 是按 stride 访问 FlagMega 打包权重库的 view；
  - 加载器交过来的每个张量都会和池子的字节比对，抽样比对首尾各 4 KiB；
  - llama.cpp 自己另存的私有副本约 107 MiB，主要是被 FlagMega 按 head 拆开的 `attn_q`。
- **序列状态只有一份，就是 llama.cpp 的张量**：
  - `cache_k_l<il>` / `cache_v_l<il>` 按程序的偏移放进同一块 buffer，作为程序的 paged KV。KV 布局用 llama.cpp 自己的：一个 block 覆盖整个上下文，每层先 K 后 V，每个 cell 一行 bf16。
  - `cache_s_l<il>` 的字节就是程序的 recurrent 状态（f32）。
  - `cache_r_l<il>` 存的是程序打包过的 bf16 卷积状态，属于自定义布局。llama.cpp 读写它时（session 保存/恢复、上下文 checkpoint），provider 和它自己的 f32 `[channel][history]` 布局互相转换。
  - 因此恢复的 session 或 checkpoint 直接就是程序的状态，不需要两边同步。
- **每张整模型图都由 FlagMega 执行，不回退到 ggml-cpu**：
  - 单 token 的图交给 decode 程序。
  - 多 token 的图用 `fmr_plan_prefill` 的精确规划：先尽量用最大的 prefill 程序，剩下的走 decode 步。例如 313 = 2×128 + 32 + 3×8 + 1。
  - 每个需要 logits 的行都安排成一段的末行；all-logits 构建则一次返回所有行，供 llama-perplexity 使用。
  - 图不符合预期结构（不是整模型、cell 不等于 position 等）时，在 plan 阶段直接拒绝。
- **内存**（4096 上下文）：
  - 模型 buffer 19,111 MiB，就是 rdata 池加上私有副本；
  - KV 80 MiB，GDN 状态 61.41 MiB，llama.cpp 的计算 buffer 501 MiB（实际不用来计算）。
- **加载**：llama.cpp 加载完成之后，provider 才把 rdata 池从镜像填满（§9 第 9 项）。llama-completion 的 load time 约 44 秒。

## 2. 构建与运行

```bash
# 1. FlagMega 侧（板上，约 16 分钟）：decode + 各档 prefill 程序、share map、manifest
cd FlagMega-llama/scripts/arm_cpu
PYTHONPATH=<FlagMega-llama>/src:<llama.cpp>/gguf-py FLAGMEGA_CPU_INT8_ACTIVATIONS=1 \
  python build_ggml.py --out OUT --context 4096 --prefill-sizes 512,128,32,8   # --all-logits 用于 llama-perplexity
bash ../../src/flagmega/runtime/native/build.sh OUT/libflagmega_rt.so

# 2. ggml-flagos + llama.cpp（板上）
cmake -S ggml-flagos-cpu -B build -DGGML_FLAGOS=ON -DGGML_FLAGOS_CPU_AARCH64=ON -DGGML_BACKEND_DL=ON -DGGML_OPENMP=ON \
      -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 12

# 3. 运行（任意 llama.cpp 工具）
GGML_BACKEND_PATH=build/bin/libggml-flagos.so FLAGMEGA_RT_LIBRARY=OUT/libflagmega_rt.so \
FLAGOS_CPU_AARCH64_FM_MANIFEST=OUT/ggml-cpu.manifest FLAGOS_CPU_AARCH64_SHARE_MAP=OUT/share.map FTT_PREFILL_RELAXED=1 \
taskset -c 0,1,6-11 build/bin/llama-completion -m Qwen3.5-35B-A3B-Q4_0.gguf \
  -ngl 99 -ot ".*=FlagOS:CPU-AArch64:0" -fa on -ctk bf16 -ctv bf16 -t 8 -c 4096 -p "..."
```

必需的参数：

| 参数 | 原因 |
|---|---|
| `-ctk bf16 -ctv bf16` | 程序的 KV 是 bf16，其他类型在 placement 时会被拒绝 |
| `-fa on` | 关掉 flash attention 时 llama.cpp 会把 V 转置存放，和程序的布局不符，plan 阶段拒绝 |
| `-c` 不超过构建时的 `--context` | KV 容量就是构建时的上下文 |
| 一条序列（默认 `-np 1`） | KV 的 cell 必须等于 position，不支持 context shift |
| 用 mmap 加载（llama.cpp 默认） | 加载器要通过 provider 交出 GGUF 字节，provider 才能比对并保留池子里的字节 |

## 3. 结果

### 3.1 llama.cpp 进程内 vs FlagMega 独立运行（放宽模式）

进程内是 llama-bench，每项 3 轮，2026-12-11。每次测试前清页缓存并整理内存。

| 测试 | llama.cpp 进程内（本方案） | FlagMega 独立运行（同一套程序） | llama.cpp 自带 |
|---|---|---|---|
| pp128 | 93.61 ± 1.21 | 86.7（128×4 共 512 token） | 43.14 ± 0.62 |
| pp512 | 91.12 ± 0.25 | 74.6（512×4 共 2048 token；GDN 卷积修改之前） | 48.35 |
| pp1024 | 85.90 ± 0.24 | — | 50.65 |
| pp2048 | 76.34 ± 0.55 | 74.3（128×16 共 2048 token；GDN 卷积修改之前） | 49.71 |
| pp4096 | 62.85 ± 0.13 | — | 47.65 |
| tg32 | 15.64 ± 0.03 | 15.4–15.6 | 14.15 ± 0.04 |

- **进程内与独立运行持平或更快**。独立运行那一列的 token 数和调用拆分与 llama-bench 不同，pp512 和 pp2048 两行还是 GDN 卷积修改之前测的。所以这一列只能说明大致持平，进程内更快的那部分主要来自之后的 kernel 改动，不是接入方式带来的。
- **12-10 的第一组进程内数据**（每项 2 轮）：pp128 93.84 ± 1.09，pp512 80.81 ± 13.59（其中一轮偏慢），pp2048 75.66 ± 0.05，tg32 15.60 ± 0.03。上表的 3 轮重测里，pp512 稳定在 91.12。
- **llama.cpp 自带 tg32 的异常值**：12-11 第一次测得 8.84 ± 2.41，重测得 9.80 ± 2.42。这两次 tg32 @0 都是进程里的第一项测试。把它放到第二、三项后，两次分别得到 14.15 ± 0.04 和 14.29 ± 0.03，上表取较低的 14.15。12-10 测得的 tg20 是 13.95 ± 0.03。
- **基线已用 clang-19 + KleidiAI 重测（12-12，§3.4）**：上表"llama.cpp 自带"列仍是旧 gcc 无 KleidiAI 值。同口径重测后 pp512 63.62、pp1024 56.89、pp2048 45.96、pp4096 32.94（回归）、tg32 暖机 13.38。本方案对重测基线的领先见 §3.4 末段。
- **大页修复前后差别很大**：修复前进程内只有 59–64 tok/s。原因是 llama.cpp 加载时对整个 GGUF 做了 `MAP_POPULATE`，把 rdata 池挤进 swap、拆散了大页，系统里只剩约 8.7 GB 匿名大页，而 rdata 池本身有 18.56 GiB。现在改为加载完成后再填池子（§9 第 9 项）。
- **精确模式**（prefill 与 decode 逐位一致）：llama-completion 里 313 token 的 prompt，prefill 34.1 tok/s，decode 14.95 tok/s。

### 3.2 正确性：llama.cpp 进程内 vs FlagMega 独立运行

| 测试 | 结果 |
|---|---|
| 313 token 的 wikitext prompt，greedy 生成 64 token，精确模式 | 两者逐 token 相同。prefill 规划为 2×128 + 32 + 3×8 + 1 个 decode 步 |
| `"The capital of France is"`，greedy 24 token | 两者相同：" Paris.\nThe capital of France is Paris. …" |
| llama-bench 每项测试新建上下文 | 状态 buffer 重新分配后，程序的参数指针跟着更新，连续 4 项测试都正常 |
| llama-server slot 保存/恢复，精确模式（`scripts/arm_cpu/slot_test.py`，`--cache-ram 0`） | 见下 |

**slot 保存/恢复**的测试步骤如下，每步都是 greedy 生成：
1. 用 217 token 的 prompt P 生成 32 token，得到 O1，然后保存 slot。保存了 248 个 token，文件 136.8 MB，其中含 1 个 62.8 MiB 的 context checkpoint，耗时 104 ms。
2. 以 P+O1 继续生成 32 token，得到 O2。这一步只新算 1 个 token。
3. 换一个无关的 prompt 生成，覆盖掉序列状态。
4. 恢复 slot，耗时 39 ms，恢复了 248 个 token。再以 P+O1 生成，只新算 1 个 token，输出与 O2 **完全相同**。
5. 清空 slot 后从头计算 P+O1，共 249 个 token，输出同样与 O2 相同。

这条路径上，llama.cpp 把 `cache_k/v/r/s` 写进文件、再读回来，其中 `cache_r` 要在程序的 bf16 打包格式和 llama.cpp 的 f32 布局之间来回转换。测试说明恢复出来的状态就是程序可以直接继续计算的状态。

FlagMega 独立运行内部的自洽检查如下（2048 token，prefill 与 decode 对比 logits、conv、recurrent 和 KV）：
- 精确模式下四项都逐位相同。
- greedy 64 token 时，prefill 路径和 decode 路径输出相同，md5 都是 `b42ffb52`。

### 3.3 随上下文长度变化

| prefill（tok/s） | pp512 | pp1K | pp2K | pp4K | pp8K | pp16K |
|---|---|---|---|---|---|---|
| **llama.cpp 进程内，放宽（本轮 kernel，12-11）** | **91.12** | **85.90** | **76.34** | **62.85** | — | — |
| FlagMega 独立运行，放宽（旧 kernel，12-10） | 64.15 | 61.92 | 57.01 | 48.94 | 38.09 | 25.69 |
| llama.cpp 自带（12-10，gcc 无 KleidiAI） | 48.35 | 50.65 | 49.71 | 47.65 | 43.96 | 37.49 |
| llama.cpp 自带（clang+KleidiAI 重测，12-12，§3.4） | 63.62 | 56.89 | 45.96 | 32.94 | — | — |

| decode（tok/s） | @0 | @1K | @2K | @4K | @8K | @16K |
|---|---|---|---|---|---|---|
| **llama.cpp 进程内（tg32，12-11）** | **15.64** | **14.98** | **14.37** | **13.25**（@4000） | — | — |
| FlagMega 独立运行（12-10） | 15.53 | 15.31 | — | 13.45 | 11.58 | 8.90 |
| llama.cpp 自带 tg32（12-11，gcc 无 KleidiAI） | 14.15 | 13.33 | 12.53 | 11.51（@4000） | — | — |
| llama.cpp 自带 tg32（clang+KleidiAI 重测，12-12，§3.4） | 13.38 | 12.07 | 12.72 | 11.52（@4000） | — | — |
| llama.cpp 自带 tg32（12-10） | 13.95（tg20） | 13.46 | — | 11.65 | 9.94 | 7.26 |

- 进程内的测试只到 4K：当前构建的 KV 容量是 4096（§2）。8K 和 16K 只有独立运行的数据。
- 进程内 decode 在每个深度都领先 llama.cpp（clang+KleidiAI 重测基线，§3.4）：@0 快 17%，@4000 快 15%。独立运行 12-10 的数据里，@16K 快 23%（该项基线未重测，仍是旧 gcc 值）。
- 进程内 decode 比独立运行在 @1K 慢 2%，@4K 慢 1.5%；两者的 token 数和测法不同（llama-bench tg32 对比 `ctx_bench.py`），还没有在同一测法下对比。
- 进程内 prefill 在 4K 时领先 91%（重测基线 32.94，含 stock 在该项回归的因素，§3.4；旧 gcc 基线 47.65 时领先 32%），但随长度下降得比 llama.cpp 快。按独立运行旧 kernel 的趋势，8K 以上会落后。原因在 attention：prefill 时每个 (head, query token) 都单独走完整段上下文。下一步要把一个 chunk 的 query 当作矩阵一起算（§10）。

### 3.4 llama.cpp 自带基线重测（clang-19 + KleidiAI，2026-12-12）

§0/§3.1/§3.3 的"llama.cpp 自带"列原先是用 `build-i8mm`（gcc 12.2、**未开 KleidiAI**）测的。板子当前最佳 llama 环境是 `build-kai`（**clang-19 + GGML_CPU_KLEIDIAI=ON（v1.32.0）+ GGML_NATIVE + OpenMP**，`HAVE_SVE=1`）。用同一块板、同样 8 大核（`taskset -c 0,1,6-11`）、`-ngl 0 -fa on -r 3`、每项前清页缓存整理内存，重测一遍。governor 全程 `performance`、锁定 2.6 GHz，thermal zone 49–55 °C（无热节流）。

两种测法都跑了：**逐项**（每项单独进程，`q35_kai_baseline.sh`）和**合并**（pp 系列单进程、tg 系列单进程且 d1024 先跑，与旧基线 `base35.sh` 同测法，`q35_kai_combined.sh`）。下表并列旧基线、逐项重测、合并重测：

| 测试 | 旧基线（gcc，无 KleidiAI） | build-kai 逐项 | build-kai 合并（同旧测法） |
|---|---|---|---|
| pp128 | 43.14 ± 0.62 | 58.05 ± 6.60 | 53.65 ± 5.58 |
| pp512 | 48.35 | 61.11 ± 1.51 | **63.62 ± 0.38** |
| pp1024 | 50.65 | 55.96 ± 0.65 | 56.89 ± 0.37 |
| pp2048 | 49.71 | 46.16 ± 0.24 | 45.96 ± 0.34 |
| pp4096 | 47.65 | 33.19 ± 0.10 | **32.94 ± 0.20** |
| tg32 @0 | 14.15 ± 0.04 | 8.52 ± 1.24（冷启动） | **13.38 ± 0.89**（暖机） |
| tg32 @1K | 13.33 | 12.70 ± 0.62 | 12.07 ± 0.65（进程首测） |
| tg32 @2K | 12.53 | 12.65 ± 0.06 | 12.72 ± 0.01 |
| tg32 @4K | 11.51（@4000） | 11.54 ± 0.10 | 11.52 ± 0.02 |

**判读（如实记录，含回归）：**

- **小/中 prefill 提升**：pp512 48.35 → 63.62（+32%）、pp1024 50.65 → 56.89（+12%）、pp128 43.14 → 53.65。印证 KleidiAI + clang 对中小 batch 的 Q4_0 matmul 有利。
- **大 prefill 真实回归**：pp4096 47.65 → 32.94（**−31%**），pp2048 49.71 → 45.96（−8%）。逐项（33.19）与合并（32.94）两种测法一致，**不是冷启动伪影**。clang + KleidiAI 在大 M 的 Q4_0 kernel 路径上反而比旧 gcc 基线慢；交叉点约在 pp1024–2048 之间。原因待查（KleidiAI 大 batch kernel 选择 / clang codegen），未在本轮闭合。
- **tg32 冷启动伪影坐实**：逐项里 tg32 是单独进程的第一项，得 8.52 ± 1.24（高方差）；合并测法里 d1024 先跑暖机后，tg32 @0 = 13.38 ± 0.89，与旧基线 14.15 接近。decode 内存受限，KleidiAI + clang 对它影响很小（@4K 11.51 → 11.52 持平）。这与 §3.1 注记的"tg32 不能是进程内首测"一致。
- **pp128 / tg32@1K 方差大**：两者都是各自进程的第一项（冷启动），±5.58 / ±0.65 的高方差来自频率/流水线 ramp，取值时以暖机后的合并数为准。

**对"提升"列的影响**：本方案（FlagMega 进程内）一列仍是 12-11 在 `ggml-flagos-fm`（gcc shell + clang-19 FlagMega DSO）测的，重测只换了 stock 基线的 llama.cpp 构建（`build-kai`）。两者 shell 编译器不同，但 FlagMega 的重计算都在 clang-19 编的 DSO 里，shell 差异对 FlagMega 列影响很小。以合并重测值为基线，本方案领先幅度：pp512 +43%、pp1024 +51%、pp2048 +66%、pp4096 +91%、tg32 +17%、tg32@4K +15%。**pp4096 领先变大主要是因为 stock 基线在该项回归，不是本方案变快**——读这个数字时要带上这个边界。

## 4. Decode：时间花在哪，上限在哪

数据来自 2026-12-01（`w35b-a3b-shared`，大页），kernel 级站点合计 64.6 ms/token，见 [`FLAGMEGA_ARM_CPU_QWEN35_MOE.md`](FLAGMEGA_ARM_CPU_QWEN35_MOE.md) §5.10。

| 站点 | ms/token | 每 token 权重流量 | 有效带宽 |
|---|---:|---:|---:|
| MoE（routed + shared + router） | 26.23 | 763 MB | 29.1 GB/s |
| lm_head（Q6_K） | 10.96 | 417 MB | 38.1 GB/s |
| GDN in_proj | 10.90 | 425 MB | 39.0 GB/s |
| GDN out_proj | 5.27 | 200 MB | 38.0 GB/s |
| attention 投影 | 4.63 | 181 MB | 39.1 GB/s |
| GDN recurrent / conv / norm 等 | 6.40 | — | 计算 |

- 每 token 要读 2.0 GB 权重。dense 部分已经到了 38–39 GB/s 的 DRAM 带宽上限；按这个带宽算，理论下限是 51.5 ms/token，即 19.4 tok/s。
- MoE 是唯一没贴到带宽上限的大站点，目前 24.2 ms/token（31.5 GB/s）。
- 要超过 19.4 tok/s，只能让多个 token 分摊同一份权重流量。GGUF 自带一层 MTP，可以做投机解码，但还没做。

## 5. Prefill

**模式**：

| 模式 | 内容 | 与 decode 的关系 |
|---|---|---|
| 精确（默认） | 每个 token 的算术与 decode 那一步相同；MoE 按专家分组；GDN 每个 head 固定由一个 worker 计算 | 逐位相同 |
| 放宽（`FTT_PREFILL_RELAXED=1`，本方案使用） | 量化点积走 i8mm tile | 不逐位相同，精度见 §6 |

**本轮 kernel 优化**（FlagMega 独立运行，prefill-128，放宽模式）：65.1 → **86.7 tok/s**。

| 改动 | 内容 |
|---|---|
| i8mm tile v3 | 每组 8 行权重在一次调用里只解码一次，再对所有 token pair 做 SMMLA。Q4_0 kernel 从 341 提到 503 GMAC/s，结果和 v2 逐位相同 |
| Q4_1 / Q5_0 / Q6_K 走 i8mm | 这几种格式原来只能走精确点积，kernel 分别快 5.4×、7.2×、5.6× |
| MoE 共享 token pair 集合 | 每个专家的 token pair 只构建一次，所有 worker 共用 |
| GDN 卷积 | 每个 worker 负责一段连续通道，token 放在最外层循环 |

**离 roofline 还有多远**：
- 板上实测峰值：SMMLA 1111 GMAC/s，SDOT 563，FP32 FMA 141 GFMA/s，读带宽 40 GB/s。
- 按这些峰值估算，prefill-128 的 roofline 约 190 tok/s，prefill-512 约 380 tok/s。现在只到 roofline 的 40–45%。
- 最大的差距在 MoE：每个 128-token chunk 都要把约 18 GB 专家权重读一遍。按 chunk 的平均分配，每个专家只分到约 4 个 token，解码权重的指令开销摊不开。
- 其次是 GDN recurrent：每 token 1.33 ms，约为理论值的 4 倍。

这部分的优化放到入口工作完成之后继续做（§10）。

## 6. 精度：llama.cpp 进程内 vs FlagMega 独立运行

**参考**：同一份 Q4_0 权重反量化成 F32（`llama-quantize --allow-requantize ... F32`，142 GB），在 llama.cpp CPU 后端上跑出的 logits，作为 `--kl-divergence-base`。llama.cpp 直接跑 Q4_0 文件不能当参考，因为它会把激活量化成 Q8。这和 Hexagon 报告的口径一致。

**测法**：wikitext-2，上下文 4096，2 段，每段打分后半段，共 4094 个位置。两种运行方式用同一份 F32 参考数据：
- **llama.cpp 进程内**：`llama-perplexity -c 4096 -b 4096 -ub 512 --chunks 2 --kl-divergence`，用 all-logits 版本的程序（decode + prefill 128/32/8），每个 ubatch 按 4 × 128 的 chunk 执行。
- **FlagMega 独立运行**：`scripts/arm_cpu/kld_fm.py` 直接调用同一套程序，读同一个 F32 参考文件计算。

| 模式 | 运行方式 | KLD 均值 ± se | 中位 | p99 | 最大 | Top-1 一致率 | PPL(Q) |
|---|---|---|---|---|---|---|---|
| 精确 | **llama.cpp 进程内** | **0.002997 ± 0.000132** | 0.001246 | 0.027544 | 0.3176 | **97.606%** | **6.8096** |
| 精确 | FlagMega 独立运行 | 0.00300 | 0.00125 | 0.0275 | 0.318 | 97.61% | 6.8096 |
| 放宽（本轮 kernel） | **llama.cpp 进程内** | **0.002997 ± 0.000094** | 0.001358 | 0.027563 | 0.1354 | **97.411%** | **6.8383** |
| 放宽（本轮 kernel） | FlagMega 独立运行 | 0.00300 | 0.00136 | 0.0276 | 0.135 | 97.41% | 6.8383 |
| 放宽（上一版 kernel） | FlagMega 独立运行 | 0.00328 | 0.00129 | 0.0264 | 0.996 | 97.53% | 6.8154 |
| llama.cpp CPU，Q4_0 | llama.cpp 自带 | 0.003197 ± 0.000156 | 0.001428 | 0.028595 | 0.3821 | 97.191% | — |

F32 参考自身的 PPL：llama-perplexity 报告 6.8010，`kld_fm.py` 算出 6.8136。两者读的是同一个参考文件。`kld_fm.py` 用文件里按 16 位量化存储的 log-prob 计算参考 PPL，llama-perplexity 的 6.8010 与它差 0.2%，具体原因还没核实。这个差别只影响参考 PPL 这一个数，KLD、Top-1 和 PPL(Q) 两边一致。

- **llama.cpp 进程内与 FlagMega 独立运行一致**：两种模式下 KLD 各项统计、Top-1 和 PPL(Q) 在独立运行的有效位数内完全相同。接入 llama.cpp 没有引入数值差异。
- **比 llama.cpp 自带 CPU 实现更接近 F32 参考**：KLD 低 6%，Top-1 精确模式高 0.4 个百分点，放宽模式高 0.2 个百分点。
- **放宽模式的代价**：Top-1 比精确模式低 0.2 个百分点，PPL 高 0.4%；KLD 均值相同，最大值更小（0.135 对 0.318）。本轮 kernel 把放宽模式的 KLD 最大值从 0.996 降到 0.135。
- **速度**（llama.cpp 进程内，每段 4096 token）：放宽模式 76.1 秒，精确模式 164.0 秒。

**内存**：这项测试是本方案内存最紧的场景。驻留内存峰值 23.7 GB，系统可用内存最低剩 0.57 GB。其中：
- rdata 池 18.56 GB；
- llama.cpp 为后半段 2048 行保留的 logits 约 2.0 GB；
- `result_output` 约 0.5 GB；
- KLD 参考数据每段 1.0 GB。

第一次测试时 OOM，根因见 §9 第 12 项。

## 7. llama.cpp 设置与拒绝情况

| 情况 | 行为 |
|---|---|
| `-ctk`/`-ctv` 不是 bf16 | placement 时拒绝，提示 `run with -ctk bf16 -ctv bf16` |
| `-fa off` | plan 时拒绝：`cache_v_lN is transposed (flash attention off): run with -fa on` |
| 多条序列、`-c` 超过构建时的上下文 | placement 时拒绝，状态张量的大小对不上 |
| context shift，或 cell 不等于 position | 执行前拒绝 |
| 新序列（position 0） | GDN 状态清零 |
| 恢复的 session 或 checkpoint（从非 0 的 position 开始） | 直接接受，状态就是 llama.cpp 写回的那一份 |

## 8. 迁移到 FlagMega-llama

- arm 线原本基于 FlagTree 的 flagmega。这次把 19 个提交按原提交说明搬到 FlagMega-llama `main` 上，之后又加了迁移适配、验证套件、kernel 测试修复、prefill 优化和 provider 支持几个提交。
- 迁移时改的几处：
  - GDN renderer 合并时丢了字段，已修复；
  - 补了 `add_norm_stats/local_rows_rms` 和 `paged_attention_gated_combine` 的 cpu_worker 模板；
  - `PackToBitcast` 原来对所有目标生效，现在只对 CPU 目标生效。
- 迁移后 35B 的生成代码和 rdata 与迁移前逐字节相同。
- 原 arm 线里与 llama.cpp 衔接的代码这次没有原样迁移（双进程 prefill 桥接、两份状态之间的转换）；只把 share map 移植了过来，provider 改成了 §1 的单份状态方案。

## 9. 验证与测试，以及它们抓到的 bug

验证照 Hexagon 的做法分四层：
- V1：kernel 测试，141 个全部通过；
- V2：prefill 与 decode 自洽；
- V3：对 F32 参考的 KLD；
- V4：交替性能测试。

脚本是 `scripts/arm_cpu/verify_board.sh`。另外在 llama.cpp 进程内做了端到端对比（§3.2）。一共找到 12 个问题：

| # | 在哪 | 根因 | 修复 |
|---|---|---|---|
| 1 | 迁移 | arm 线的 `PackToBitcast` 对所有目标生效，GPU 目标的 pack 传播失效 | 只对 `cpu-aarch64` 启用 |
| 2 | 迁移 | 合并时 `_gdn_recurrent_call` 丢了两边的字段，prefill-128 编不出来 | 两组字段都恢复 |
| 3 | arm 线原有 | `PackedDotInt8::run` 的标量路径在 k > 16 时栈溢出（ASan 确认） | 按 16 宽的 run 遍历 |
| 4 | arm 线原有 | 向量路径不看行掩码，掩码外的行也写了结果 | 掩码外的行写 0 |
| 5 | arm 线原有 | `qkv_rope_with_cache` 的 worker 竞争：先推进 sequence length 的线程影响了晚到的线程，KV 写偏一个位置 | 推进前加一次 team barrier |
| 6 | arm 线原有 | `quantize_rows` 对全零行返回 scale 0 | 返回单位 scale |
| 7 | arm 线原有 | attention 模板在循环里用 `alloca`，栈越用越多；8K 上下文时 prefill 段错误 | 改成每个 worker 一块 `thread_local` 缓冲 |
| 8 | provider | 状态张量按名字匹配时把 view 也算进去了 | 只匹配完整名字，跳过 view |
| 9 | provider | llama.cpp 的 `MAP_POPULATE` 把 rdata 池挤进 swap、拆散了大页，prefill 慢 20% | 加载完成后再填池子，加载期间改为和镜像文件比对；pp2048 59.0 → 75.7 |
| 10 | provider | 输出行 id 张量在 llama.cpp 里叫 `out_ids`，按错误的名字查找导致取错了 logits 行 | 改用 `out_ids` |
| 11 | provider | llama-bench 每项测试新建上下文，程序的参数指针没跟着更新，段错误 | 每次重新放置状态时刷新指针 |
| 12 | provider | llama-perplexity 被 OOM 杀掉：provider 先把每个输出行的 logits 复制一份，最后才写进 `result_output`；2048 行就多占约 2 GB，和 18.56 GB 的池子加在一起超过了可用内存 | logits 从程序输出直接写进 `result_output`；ubatch 512。峰值 23.7 GB，测试完整跑完 |

## 10. 限制与待办

- **内存余量**：llama-perplexity 测试时可用内存最低只剩 0.57 GB（§6）。可以再省的有：llama.cpp 为整张图分配的 501 MB 计算 buffer（本方案用不到）、各个 prefill 程序分开分配的输出 buffer。板子的 swap 是 zram，同样占物理内存，量化权重基本压缩不了，所以 swap 帮不上忙。
- **范围**：只支持一条序列；只有 Qwen3.5-35B-A3B Q4_0 一个模型；只在这块板子上验证过。
- **prefill 优化**（§5）：
  - MoE 的权重流量和解码开销；
  - GDN recurrent 改成 chunk 形式；
  - 长上下文 attention 改用矩阵形式；
  - chunk 更大时每个专家能分到更多 token，让 kernel 真正利用起来。
- **decode**：MoE 带宽从 31.5 提到约 39 GB/s；用 MTP 投机解码突破带宽下限。
- **还没测任务级准确率**（gsm8k、mmlu）。数据已经在板上的 `eval-data/` 里。

## 11. 实现方案

### 11.1 FlagMega 侧

```text
Qwen3.5-35B-A3B-Q4_0.gguf
   │  GGUFCheckpoint：量化张量按文件字节范围直读，不反量化
   ▼
Qwen35MoeGgufImporter（decode 1 行 / prefill N 行，可选 all_logits；num_blocks=1, block_size=上下文 → llama.cpp 的 KV 布局）
   ▼
FlagMega IR（融合算子 nn.quantized_moe_shared_decode、gdn_recurrent、block_scaled_matmul …）
   │  stages：CpuAarch64Target（PyNTT，单 block mesh）→ 自动分布 → bufferize → TIR
   ▼
C++ codegen（cpu_worker 模板；clang++ -march=armv8-a -fopenmp -ffp-contract=off -DFTT_CPU_INT8_ACTIVATIONS -O3）
   ▼
每个程序一个 .so（flagmega_launch），所有程序共用一份 rdata.bin（19,927,282,176 字节，硬链接）
   ▼
build_ggml.py → share.map（GGUF 张量在 rdata 中的位置）+ ggml-cpu.manifest（程序、参数和角色、容量、布局）
```

- **执行模型 cpu-worker/v1**：每次 launch 起一个 8 个 worker 的 OpenMP 团队，所有 kernel 在团队内按顺序执行。同步用自研 barrier，约 0.9 µs 一次；没有依赖关系的 kernel 之间不放 barrier。
- **数值契约**：
  - 权重保持 GGUF 原始块格式；
  - 激活按 GGML q8_0 方案量化成 int8，int32 累加；
  - 编译固定 `-ffp-contract=off`；
  - 精确 prefill 与 decode 逐位一致；放宽模式用 KLD 衡量误差。
- **decode 的关键 kernel**：
  - MoE 融合算子：router → top-8 → gate/up → down → 合并 → shared expert；
  - GDN recurrent 用 NEON 重写；
  - 量化 GEMV 用 SDOT；
  - paged attention 用在线 softmax。
- **prefill 的关键 kernel**：
  - MoE 按专家分组；
  - i8mm tile v3（8 行权重预解码）；
  - GDN 每个 head 固定由一个 worker 计算；
  - 卷积每个 worker 负责连续通道。

### 11.2 provider 侧（ggml-flagos `providers/cpu-aarch64`）

| 环节 | 做法 |
|---|---|
| 注册 | 读 manifest（`flagmega-ggml-cpu-manifest 2`），用 dlopen 打开每个程序库，核对参数个数、ABI 和执行策略；加载 `libflagmega_rt` |
| 权重 | `place_tensors` 按 share map 把权重放进 rdata 池，routed experts 是带 stride 的 view；加载器交出的字节和镜像比对；llama.cpp 加载完成后再从镜像填满池子，并合并成大页 |
| 状态 | `place_tensors` 把 `cache_k/v/r/s` 放进三块 buffer（KV、卷积、recurrent），偏移按程序布局计算；`tensors_placed` 把这三块绑定成所有程序的状态参数；`cache_r` 的读写经 `tensor_get`/`tensor_set` 做 bf16 打包格式与 f32 之间的转换 |
| 计算图 | `supports_op` 对所有算子都返回 true，让 scheduler 把整张图交给本设备；`plan_build` 识别 token 输入、`inp_pos`、KV 写入位置、`out_ids` 和 `result_output` |
| 执行 | 校验 position 和 cell；按输出行分段，每段调用 `fmr_plan_prefill` 得到 chunk 计划；每个 chunk 写入 `input_ids`、`seq_lens`、`slot_mapping`、`query_start_loc` 后 launch；把 logits 写回 `result_output` |

### 11.3 代码位置

| 内容 | 位置 |
|---|---|
| 一条命令构建 | FlagMega-llama `scripts/arm_cpu/build_ggml.py` |
| manifest 导出 | `src/flagmega/export/ggml_cpu.py` |
| share map | `src/flagmega/serving/shared_weights.py` |
| runtime C API | `src/flagmega/runtime/native/`（`flagmega_rt.h`，`fmr_plan_prefill`，`fmr_kv_set_length`） |
| CPU kernel 与模板 | `src/flagmega/codegen/cpp/ftt/include/ftt/`，`codegen/cpp/templates/kernels/*/platforms/cpu_worker/` |
| 板上测试脚本 | `scripts/arm_cpu/`：`verify_board.sh`、`ctx_bench.py`、`kld_fm.py`、`prefill_probe.py`、`slot_test.py`、`kernels/dense_bench.cpp` |
| provider | ggml-flagos `ggml-flagos/providers/cpu-aarch64/core/flagos-cpu-aarch64.cpp` |

更细的设计记录：1.7B dense 基线见 [`FLAGMEGA_ARM_CPU_IMPLEMENTATION.md`](FLAGMEGA_ARM_CPU_IMPLEMENTATION.md)；35B 的 MoE、GDN 和每一步 decode 优化见 [`FLAGMEGA_ARM_CPU_QWEN35_MOE.md`](FLAGMEGA_ARM_CPU_QWEN35_MOE.md)；验证方法和逐项数据见 [`FLAGMEGA_ARM_CPU_VERIFICATION.md`](FLAGMEGA_ARM_CPU_VERIFICATION.md)。
