# Qwen4-35B-A3B（llama.cpp `qwen4exp`）单序列前向规格

> 来源：llama.cpp `d3178706c` 的 `src/models/qwen4exp.cpp` 及其调用的代码，GGUF 取值来自 bartowski `Qwen4-35B-A3B-Q4_0.gguf` 的文件头。由代码阅读整理，尚未用真实权重逐算子验证。

**约定**
- 路径相对于 `llama.cpp`。`Q:` 代表 `src/models/qwen4exp.cpp`，`G:` 代表 `src/llama-graph.cpp`。
- 形状按 ggml 写法，ne0 在前。GGUF 权重 `W [in, out]` 的含义是 `y[o] = Σ_i W[i,o]·x[i]`（`ggml_mul_mat`）。
- 全部 RMSNorm 的 eps 都是 GGUF 里的 `layer_norm_rms_epsilon = 1e-6`。`RMS(x) = x / sqrt(mean(x²) + eps)`。
- 所有 norm 的 gamma 在 GGUF 里直接用作乘子。转换器已经把 `(1+w)` 折进了 HC norm（Q:375）。
- 层的划分：30 个 GDN 层，即 il % 4 ≠ 3 的层；10 个主干 full-attention 层，即 3, 7, …, 39；第 40 层是 MTP。PLE 只在第 1 层，而第 1 层是 GDN 层。GGUF `recurrent_layers` 和 `compress_ratios=[0,0,0,4,…,4,4]` 一致。

---

## 1. 顶层流程（Q:461-589）

1. **嵌入**：`e = get_rows(token_embd [2048, 248320] Q4_0, tok)`，得到 `[2048, T]`。没有缩放，`tok_scale` 默认为 1（G:2876，`llama-graph.h:1336`）。
2. **PLE 行先 gather**：得到 `ple_emb [2048, T]`（Q:479-484，见第 3 节）。
3. **HC 初始化**：`X = repeat(e, 4 份)`，形状 `[2048, 4, T]`，4 条流完全相同（Q:500-506）。
4. **逐层循环** `il = 0..39`（Q:508-564），不包括第 40 层：
   - 若 `il == 1`：`X = PLE(X)`（Q:515-517）。
   - `(a, inj_a) = HC_mix(X, hc_attn_*)`，然后 `y = GDN(a)` 或 `y = Attn(a)`，最后 `X = HC_combine(X, y, inj_a)`。
   - `(f, inj_f) = HC_mix(X, hc_ffn_*)`，然后 `y = MoE(f)`，最后 `X = HC_combine(X, y, inj_f)`。
   - `build_cvec` 在没有 control vector 时什么也不做。
5. **MTP 输入**：`h_nextn = reshape(X, [8192, T])` 保存给 MTP 用，此时还没有经过最终 mixer（Q:566-569）。
6. **最终 mixer 就是 output norm**，没有单独的 `output_norm`（Q:189, Q:577-581）：
   - 使用 `HC_mix(X, output_hc_norm, output_hc_down, output_hc_up)`，不带 inject。
   - GGUF 里 `output_hc_norm [8192]` 是 F32，加载时 reshape 成 `[2048, 4]`；`output_hc_down [8192, 256]` 和 `output_hc_up [256, 8192]` 都是 BF16（Q:191-193）。
   - 输出 `h [2048, T]`。
7. **logits**：`logits = output.weight [2048, 248320] (Q6_K) · h`（Q:586）。只有当 GGUF 没有 `output.weight` 时才回退到 tied 的 `token_embd`（Q:195-198）。

## 2. Hyper-connection 包装（Q:361-459）

输入 `X [2048, 4, T]`，`hc = 4`。

```
xn_s   = RMS(X_s) ⊙ γ_s            # 每条流单独 RMS（对 2048 维归约）；γ = hc_*_norm [8192] 按 [2048,4] 读，γ_s = γ[2048·s : 2048·(s+1)]
xn     = flatten(xn)  [8192]        # 流 s 占 [2048s, 2048s+2048)
li     = (W_down_inject · xn) / 4   # W [8192, 260]；输出 260 维，整体先乘 1/4（Q:385-387）
lo     = li[0:256]                  # hc_down 部分，low_rank = 256
inj    = li[256:260]                # hc_inject 部分，每条流一个标量
gate   = W_up · silu(lo)            # W_up [256, 8192]，得 [8192]，按 [2048,4] 读（Q:394-395）
mixed  = (1/4) · Σ_s xn_s ⊙ σ(gate_s)      # [2048]，即 block 的输入（Q:406-419）
```

- **为什么是 260**：260 = 256 + 4。它把 `hc_down [8192→256]` 和 `hc_inject [8192→4]` 按行拼在一起，这样两者只需一次 matmul（Q:261-262, Q:383-389）。如果 GGUF 里存的是分开的两块权重，结果相同：inject 也乘 1/4（Q:424）。
- 被混合的是归一化后的 `xn`，不是原始的 `X`。block 内部（attention、GDN、MoE）之前没有别的 norm。
- **combine**（Q:431-459）：`X'_s = X_s + 2·σ(inj_s) · y`，其中 `y [2048]` 是 block 输出。inject 为 0 时，这一步退化成普通的残差相加。
- 最终 mixer 和 MTP 的 head mixer 只计算 `mixed`，不带 inject（Q:578-580）。
- 融合算子 `ggml_dsv4_hc_pre_gated` 和 `ggml_dsv4_hc_post(comb=NULL)` 与上面这段非融合路径的数学相同（`ggml/include/ggml.h:2561-2591`）。

## 3. PLE（n-gram 哈希嵌入，第 1 层）

### 3.1 n-gram id 的计算（host 端，Q:1428-1499）

hparams：`ngram = 3`，`heads_per_ngram = 8`，`n_heads = (3-1)·8 = 16`，`head_dim = 128`（Q:117-118）。

GGUF 常量：
- `m = [23703573157769, 20109073645365, 8052911324071]`，类型为 uint64（`src/llama-hparams.h:412`）。
- `offsets[h]` 和 `vocab[h]` 各 16 个，见 header。最大行号是 150002747 + 10000339 = 160003086，表本身 pad 到 160003584 行（Q:203-216）。
- `ple.eos_token_id = 248044`。注意它等于 padding id，不是 tokenizer 的 eos 248046。`image_token_id = 248056`。

对每个 token i：

1. **构造上下文窗口**：`ctx[0]` 是当前 token。`ctx[s]`（s = 1, 2）是往前 s 个位置的 token。
   - 前驱 token 从 attention KV cell 的 `ext.tok` 读取（Q:1458-1459, `src/llama-kv-cache.cpp:2159-2215`）。
   - 从第 1 个前驱往旧的方向扫。一旦遇到缺失（序列开头之前，或者没有 cell）或者遇到 EOS，就设置 `cut = true`，该位置以及所有更旧的位置都填 EOS（Q:1465-1473）。
   - 当前 token 自己是 EOS 不触发截断。
2. **图像 / embd token**：`ctx[0]` 用 `image_token_id` 代替，没有这个 key 时用 EOS（Q:1434-1440）。存进 `ext.tok` 的也是这个 id（`llama-kv-cache.cpp:1189-1209`）。
3. **哈希**：对 `n = 2, 3`，计算 `mixed = (u64)ctx[0]·m[0] ^ (u64)ctx[1]·m[1] [^ (u64)ctx[2]·m[2]]`，乘法按 mod 2^64 回绕。
   - n = 2 对应 head 0..7，n = 3 对应 head 8..15。同一个 n 的 8 个 head 共用同一个 `mixed`。
   - 行号：`row[h] = mixed % vocab[h] + offsets[h]`，转成 int32（Q:1475-1486）。
4. 每个 token gather 16 行，每行 128 个 Q4_0 元素，也就是 4 个 block × 18 B = 72 B。每 token 合计 1152 B。
5. 拼接：`get_rows` 得到 `[128, 16·T]`，reshape 成 `ple_emb [2048, T]`，按 head 主序排列，即 `emb[128h + d]`（Q:1549-1553）。
6. 可选的 `per_layer_token_embd.scale`（F32 [1]，用于 FP8 表）在 gather 之后乘上去。本 GGUF 没有这个张量（Q:221, Q:1550）。

### 3.2 PLE 模块数学（Q:1559-1643）

输入 `X [2048, 4, T]`，是第 1 层 HC_mix 之前的残差流。

```
key   = ple_key [2048, 8192] · emb            -> [2048,4]，K_s = RMS(key_s) ⊙ ple_norm_key_s
Q_s   = RMS(X_s) ⊙ ple_norm_query_s
s_s   = (Σ K_s ⊙ Q_s) / sqrt(2048)            # 每条流一个标量
g_s   = σ( sign(s_s) · sqrt(max(|s_s|, 1e-6)) )
val   = ple_value [2048, 2048] · emb          # [2048]，广播到 4 条流
Gv_s  = val · g_s
N_s   = RMS(Gv_s) ⊙ ple_norm_conv_s           # 展平成 8192 个通道
C[c,t]= Σ_{k=0..3} w[k,c] · N[c, t-(3-k)·3]  # 深度可分离因果卷积，dilation = ngram = 3，k = 3 为当前 token
X'_s  = X_s + Gv_s + silu(C)_s
```

- 卷积权重 `ple_conv1d` 是 `[4, 8192]` F16，`w[k,c]`。
- 卷积历史是 `(4-1)·3 = 9` 个 token 的 `N` 值，在 prefill 时同样会拼在前面（Q:1599-1613）。
- 两条实现路径数学相同：`conv_2d_dw_direct`（dilation 为 3），或者 `im2col + mul_mat`（Q:1618-1636）。

### 3.3 懒加载（子 agent 查证）

- **参数**：`-lzm/--lazy-mode on|auto|off`，默认 `auto`（`common/arg.cpp:2697-2709`，`include/llama.h:220-223`，`common/common.h:520`）。`auto` 只对大于 4 GiB 的张量启用懒加载（`src/llama-model-loader.cpp:1185-1213`），这张 10.7 GiB 的表在 `auto` 下会启用。
- **机制是 mmap 加缺页**。没有 pread，没有自定义 op，没有行缓存（LRU 之类）：
  - 这个张量始终放在 CPU buffer，即使其他权重在 GPU 上（`llama-model-loader.cpp:1177-1183, 1362-1367`）。
  - 它直接指向 mmap 地址，不复制（`:1882-1912`）。这段范围设成 `POSIX_MADV_RANDOM`，不做 WILLNEED，不加 MAP_POPULATE，也不 mlock（`src/llama-mmap.cpp:710-755`）。
- **`llama_prefetch_rows`**：在 `set_input` 线程上同步执行。它对本 step 要用的行所在页做排序、按页对齐、合并，然后调用 `madvise(MADV_WILLNEED)`（`src/llama-impl.cpp:22-40`，`llama-mmap.cpp:1065-1138`）。
- `ggml_get_rows` 在 CPU 后端执行。
- **跨 decode step 需要的状态**：
  - 每个序列的前 2 个 token：来自 KV cell 的 `ext.tok`，会随 state 一起保存和恢复。
  - PLE 卷积历史 `cache_ple_r_l1`：F32，`[9·8192 = 73728, n_rows]`。
  - 唯一的跨 step 缓存是 OS 的 page cache。

## 4. GDN 层（Q:1212-1342，`src/models/delta-net-base.cpp`）

参数：`n_k_heads = 16`，`n_v_heads = 32`，`d = 128`，`key_dim = 2048`，`value_dim = 4096`，`conv_dim = 8192`。

1. **qkvz 投影**：`qkvz = attn_qkv_gate [2048, 12288] · x`，按行切分为 `[q 2048 | k 2048 | v 4096 | z 4096]`。qkv 是前 8192 行，z 是后 4096 行（Q:282-283, Q:697-703, Q:1295-1311）。
2. **beta / alpha**：`ba = ssm_beta_alpha [2048, 64] · x`，切分为 `[beta 32 | alpha 32]`（Q:1242-1245）。
   - `β = σ(beta)`
   - `g = softplus(alpha + ssm_dt.bias) · ssm_a`，其中 `ssm_a` 是存好的 `-exp(A_log)`，形状 [32]（Q:1256-1264）。
3. **卷积**：只作用于 qkv 的 8192 个通道，z 不经过卷积。
   - 拼接 `[3 列历史 | 当前 token]`，计算 `out[c,t] = Σ_{k=0..3} w[k,c]·x[c, t+k]`，`w = ssm_conv1d [4, 8192]` F32，没有 bias，然后过 silu（Q:1277-1287）。
   - 卷积求和的实现见 `ggml/src/ggml-cpu/ops.cpp:10112-10134`。
4. **L2 归一化**：q 和 k 每个 head 做 `x / sqrt(Σx² + 1e-6)`（`models.h:13-17`，Q:1320-1321）。
5. **递推**：每个 v head h 对应 k head `h % 16`，即平铺（tiled）广播（`ops.cpp:11392-11393`）。状态 S 是 128×128，初始值来自 `cache_s`（`ops.cpp:11440-11476`）：
   ```
   S *= exp(g_h)
   δ_j = β_h · (v_j − Σ_i S[i][j]·k_i)
   S[i][j] += k_i·δ_j
   o_j = (Σ_i S[i][j]·q_i) / sqrt(128)
   ```
6. **输出**：`RMS_128(o) ⊙ ssm_norm[128] ⊙ σ(z)`，然后 `ssm_out [4096, 2048]`（Q:1329-1338）。

**与 Qwen3.5（`qwen35moe.cpp`）的唯一数值差别**：输出门是 `σ(z)`，Qwen3.5 是 `silu(z)`（Q:724-728 对比 `qwen35moe.cpp:276-279`）。merged 的 `qkv_gate` 和 `beta_alpha` 只是打包方式不同。V head 的平铺顺序与 Qwen3.5 的 GGUF 约定一致，Qwen3Next 用的是另一种顺序（`src/llama-model.cpp:788-790`）。

## 5. Full-attention 层（Q:1134-1210）加上 QSA 索引器（Q:895-1132）

### 5.1 主干 attention

1. **投影**：`attn_q [2048, 8192]` 的输出按 head 交织，每个 head 占 512 维，即 `[q 256 | gate 256]`（Q:269-270, Q:1160-1176）。`attn_k` 和 `attn_v` 都是 `[2048, 512]`，即 2 个 head × 256。
2. **norm**：`attn_q_norm` 和 `attn_k_norm` 是 [256]，对每个 head 做 RMS。V 不做 norm。
3. **RoPE**：类型 IMROPE（`llama-model.cpp:4034`），`n_rot = 64`，`sections = [11, 11, 10, 0]`，`base = 1e7`。
   - 只旋转前 64 维，配对为 (i, i+32)，i < 32；`θ_i = p · base^(−2i/64)`。第 64..255 维保持不变（`ops.cpp:6351-6420, 6566-6574`）。
   - 纯文本时 4 个位置分量都等于 p，所以等价于部分 NEOX RoPE。
4. **缩放**：`1/sqrt(256)`。qwen4exp 不加载 `f_attention_scale`（Q:1189）。
5. **GQA**：16 个 q head，2 个 kv head。按 ggml 的常规 broadcast，q head h 用 kv head `h/8`。这一点我没有在 flash-attn 内核里逐行核对。
6. **输出**：`attn · σ(gate)`，然后 `attn_output [4096, 2048]`（Q:1200-1206）。
7. **K/V 写缓存**：Hadamard 旋转（`self_k_rot`）只在 K/V cache 被量化时才启用，它是正交变换，不改变数学结果（Q:1067-1073）。

### 5.2 QSA 索引器

只要 `compress_ratio > 0`、idx cache 存在，就会构建 QSA。它与上下文长度无关，静态决定（Q:493, Q:1145）。计算步骤：

1. `k_raw = indexer.k_proj [2048, 128] (BF16) · x`。原样写入 idx cache 行 `[raw 128 | pooled 128]`，pooled 半段写 0（Q:913-918）。
2. **分块**：同一序列的 cell 按 (pos, cell) 排序后的 rank，每 4 个连续 rank 组成一个块。只有满 4 个的块才算 pool（`src/llama-memory-hybrid-idx.cpp:388-480`）。
3. **pooled key**：`rope(RMS(mean_4(k_raw)) ⊙ indexer.k_norm, pos = 块首成员的 pos)`，存进 rep cell（块内最后一个成员）的 pooled 槽（Q:924-944, `hybrid-idx.cpp:664`）。只有本 ubatch 刚补全的块，或被编辑过的块，才重新计算 pooled key。
4. **query**：`q = indexer.q_proj [2048, 512] (BF16) · x`，reshape 成 `[128, 4 heads]`，每个 head 做 RMS 并乘 `indexer.q_norm`，然后在 token 的 pos 上做 RoPE（Q:948-951）。
   - 这里用的是 `build_rope`，即与主 attention 同一套 IMROPE 参数，作用在 128 维的前 64 维上。没有用 `build_rope_indexer`。
5. **打分**：`score[pool] = Σ_h relu(q_h · K_pool) / sqrt(128) + mask`（Q:956-957, `ops.cpp:12963-12986`）。
   - mask 只对本序列中、所有成员 rank ≤ 自身 rank 的完整块为 0，其余为 −inf（`hybrid-idx.cpp:952`）。
6. **选块**：`top_k(score, min(n_pool, 2048/4 = 512))`，结果无序（Q:960-961）。
7. **attend 的 cell 集合**：被选中且可见的块的 4 个成员，加上 tail。
   - tail 是自身所在的未满块中到自己为止的部分，长度 `(rank+1) % 4`，最多 3 个（`hybrid-idx.cpp:976-993`）。
   - 这个集合替代原来的 causal mask。之后对这些 cell 做普通的 dense softmax attention（Q:967-1052, Q:1099-1123）。

**短上下文**：可见完整块数 `C = ⌊(r+1)/4⌋`。当 `C ≤ 512`，即 rank r ≤ 2050（每个序列的前 2051 个 token）时，所有可见块都会被选中，再加上 tail，正好是 rank 0..r。结果在数学上等于 dense causal attention，但图里仍然走 QSA 的 op。

**超过这个长度时**（推断，未与参考实现核对）：若 `r % 4 == 3`，tail 为空，自己所在的块只是普通候选，可能不被选中，token 就可能 attend 不到自己。

## 6. MoE FFN（Q:1344-1398，G:2409-2575）

1. **router**：`logits = ffn_gate_inp [2048, 256] (F32) · x`，对 256 个专家做 softmax。
2. **选专家**：按 prob 取 top-8（`argsort_top_k`）。
3. **权重**：取所选的 8 个 prob，除以它们的和；和先 clamp 到不小于 6.1035e-5（G:2550-2567）。
4. **不再缩放**：qwen4exp 没有加载 `expert_weights_scale`，它保持 0，因此跳过缩放（G:2572，`llama-hparams.h:138`）。
5. **专家计算**：SwiGLU，`down(silu(gate·x) ⊙ up·x)`。GGUF 里 `gate_exps` 和 `up_exps` 分开存放，形状 `[2048, 512, 256]`；`down_exps` 是 `[512, 2048, 256]`。
6. **共享专家**：`down_shexp(silu(gate_shexp·x) ⊙ up_shexp·x)`，FFN 维度 512，乘以标量 `σ(ffn_gate_inp_shexp [2048] · x)`。
7. **输出**：`moe + shared`。

与 qwen35moe 完全相同（`qwen35moe.cpp:481-513`）。

## 7. MTP（第 40 层，Q:591-684）

- **只在独立的 `LLAMA_CONTEXT_TYPE_MTP` 草稿上下文中使用**，用于投机解码。主干循环 `il < n_layer() = 40`，所以正常 decode 会跳过它（Q:508）。
- **输入**：token 的嵌入 `e`，以及主干的 `h = h_nextn [8192]`。
  - 按 nextn 惯例，e 应该是下一个 token；我没有查驱动代码，属于推断。
- **计算**：
  1. `hn = RMS_8192(h) ⊙ nextn.hnorm`：对整条 8192 维做 RMS，而不是按流分别做。
  2. `en = RMS(e) ⊙ nextn.enorm`，复制到 4 条流。
  3. 每条流 `X_s = nextn.eh_proj [4096, 2048] · [en ; hn_s]`，e 在前（Q:643-655）。
  4. 然后是一层 HC 加 QSA attention，再一层 HC 加 MoE。
  5. 用 `nextn.hc_head_*` 做 mixer，最后乘共享的 `output.weight`（Q:657-683）。
- MTP 输出的残差 `[8192]` 作为下一步草稿的 h（Q:668-670）。

## 8. 缓存布局（子 agent 查证）

- **结构**：`llama_memory_hybrid_idx`，由 attention KV、recurrent、indexer KV 三部分组成（`src/llama-model.cpp:3460, 3485-3497, 3529-3550`）。
- **MTP**：MTP 上下文另建一套，只有第 40 层的 attention 和 idx，没有 recurrent（`:3500-3506`）。

| 层 | 张量 | 形状 | dtype |
|---|---|---|---|
| attention（3, 7, …, 39） | `cache_k_l{il}`, `cache_v_l{il}` | `[512, kv_size, n_stream]` | 由 `-ctk`/`-ctv` 决定，默认 F16；不开 flash-attn 时 V 转置存放（`llama-kv-cache.cpp:209-237`） |
| attention 层（indexer） | `cache_idx_k_l{il}` | `[256 = raw128 \| pooled128, kv_size, n_stream]` | 同 `-ctk`；没有 V，rope_type NONE（`hybrid-idx.cpp:51-72`） |
| GDN（30 层） | `cache_r_l{il}` 卷积历史 | `[3·8192 = 24576, n_rows]` | F32 |
| GDN | `cache_s_l{il}` 状态 | `[128·128·32 = 524288, n_rows]` | F32（`llama-memory-recurrent.cpp:83-149`） |
| 第 1 层 | `cache_ple_r_l1` | `[9·8192 = 73728, n_rows]` | F32 |
| 每个 attention cell | `ext.tok` | host 侧 int | 存 token id，供 n-gram 哈希使用 |

- idx cache 与 attention cache 逐 cell 对齐，`n_kv` 相同（Q:473-476）。
- `rs_replay`（`n_rs_seq > 0`）模式下，recurrent 行会加宽，并多出 `cache_spk`、`cache_spv`、`cache_spgb`，用于回滚时重放（`llama-context.cpp:200-204`）。这个模式不改变数学结果。

## 9. 图中用到的 ggml op

**与 qwen35moe 共有的**：`mul_mat`（`mul_mat_ext`）、`mul_mat_id`、`get_rows`、`set_rows`（写 KV）、`rms_norm`、`mul`、`add`、`scale`、`silu`、`sigmoid`、`softplus`、`soft_max`、`argsort_top_k`、`swiglu_split`、`sum_rows`、`div`、`clamp`、`ssm_conv`、`gated_delta_net_ext`、`rope_multi`（IMROPE）、`flash_attn_ext` 或 `soft_max_ext`、`concat`、`transpose`、`cont`、`view`、`reshape`、`repeat_4d`。

**qwen4exp 新增或少见的**：
- **HC 融合**：`ggml_dsv4_hc_pre_gated` 和 `ggml_dsv4_hc_post`，可选，可退回非融合实现。
- **QSA 选块**：
  - `ggml_lightning_indexer`
  - `ggml_top_k`（结果无序）
  - `ggml_top_k_mask`（可选融合）
  - 自定义 op `ggml_internal_top_k_rows`，通过 `ggml_custom_4d` 实现（Q:858-889）
  - `ggml_flash_attn_ext_rows`，每组 query 有自己的 KV 行列表（`ggml.h:2289-2300`）。它通过 `build_attn_mha(…, sel_rows)` 调用，我没有进入 `build_attn_mha` 内部核对。
- **非融合 mask 路径**：`fill`、`cumsum`、`scale_bias`、`cast`、`set_rows`、`pad`。
- **PLE**：
  - `abs`、`sgn`、`sqrt`、`clamp`
  - `conv_2d_dw_direct`（dilation 为 3），或 `im2col` 加 `mul_mat`

## 10. 未确定或需要注意的点

1. **HF 参考对齐**：我手上没有 HF 参考实现，无法核对 GDN 的 V head 顺序（平铺 `h % 16`）是不是转换器重排过的结果。如果 FlagMega 直接读 GGUF 权重，按平铺顺序实现即可。
2. **状态初值**：序列开始时 GDN 和 PLE 的卷积状态与递推状态是否为 0，我没有逐行核对 recurrent cache 的清零逻辑。按常理是 0，属于推断。
3. **长上下文的自我 attend**：长上下文中 `r % 4 == 3` 的 token 可能 attend 不到自己（见 5.2 末尾），我没有和参考实现核对。
4. **图像 token 的排序差异**（推断）：多个图像 token 共享同一个 M-RoPE 位置时，QSA 按 (pos, cell) 排序，而 dense mask 用 2D 规则打破平局，两者可能不一致（`llama-kv-cache.cpp:1842-1856`）。
5. **MTP 驱动**：MTP 输入里 token 和 h 的配对方式，以及它的加载开关（`nextn_flags`），我没有查驱动代码。
6. **YaRN**：`freq_scale` 和 YaRN 参数取 cparams 默认值；GGUF 里没有 rope scaling 相关的 key。