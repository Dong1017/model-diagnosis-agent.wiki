# PanguV2 torch_npu → MindSpore 迁移：测试验收 Checkbox

> 基于 `omni_npu_ms_hybrid_design_final.md` 混跑方案，聚焦 `PanguV2MoEForCausalLM` / `PanguV2MTP`，
> 按迁移后新架构 `ms-models/`（`ms_omni_models` / `ms_omni_npu` / `ms_vllm`）分仓组织。

---

## 前置环境清单

| # | 项目 | 当前值（torch_npu） | 目标值（MindSpore） |
|---|---|---|---|
| 0.1 | PTA 版本 | 2.9.0 | ❓ |
| 0.2 | CANN 版本 | 8.5.1 | ❓ |
| 0.3 | MindSpore 版本 | ❓ | ❓ |
| 0.4 | 验证机器型号 | ❓ | ❓ |
| 0.5 | 验证环境（容器/物理机） | ❓ | ❓ |
| 0.6 | 启动命令 | ❓ | ❓ |
| 0.7 | NPU 可用性检测 | `torch_npu.is_available()` | `mindspore.npu.is_available()` 或等价 |
| 0.8 | 环境跳过装饰器 | `@unittest.skipIf(not NPU_AVAILABLE)` | `@unittest.skipIf(not ASCEND_AVAILABLE)` |
| 0.9 | 测试环境清理 | `cleanup_dist_env_and_memory()` | 等价资源回收 |
| 0.10 | 参考基准（Reference） | PyTorch HfRunner | 可保留 PyTorch 参考 |
| 0.11 | 推理封装 | VllmRunner | 等价推理封装 |
| 0.12 | 数值断言 | `torch.allclose(a, b, rtol, atol)` | `mindspore.ops.allclose` 或等价 |

---

## 架构维度总览

将测试验收分为 **4 个核心维度**，对应到 **3 个目标代码仓**：

| 维度 | 定义 | 对应目标仓 | 项数 | 责任人 |
|---|---|---|---|---|
| **Pure Model** | 纯 MindSpore 模型 1:1 复刻 + 权重加载（ms.nn.Cell，不含桥接代码） | `ms_omni_models` | 26 | ❓ |
| **Bridge** | 桥接层（DLPack、MSBridgeWrapper、forward_context 代理、KV cache 适配、多流同步、内存管理） | `ms_omni_npu` | 28 | ❓ |
| **Distributed** | 分布式（HCCL 句柄复用、MS 通信组、all_reduce/gather/send_recv、EP/PP/CP） | `ms_omni_npu` | 17 | ❓ |
| **Engine** | vLLM 引擎层（Scheduler / KV Cache / Engine Core / API 入口） | `ms_vllm` | 18 | ❓ |
| **总计** | | | **89** | |

### 测试层级

测试应按以下 **3 层 + 2 集成** 逐级推进：

```
Test Level 1: ms_omni_models（纯 MS 模型 forward 数学正确性）
  ↓ 独立可测，仅需 MS 环境 + PT reference
Test Level 2: ms_omni_npu 组件（DLPack / Comm Group 等基础设施）
  ↓ 独立可测，验证桥接/通信原语
Test Level 3: ms_vllm 引擎（Scheduler / KV Cache / Engine Core）
  ↓ 有 vLLM 现成测试可参考
Integration 1: ms_omni_models → ms_omni_npu（模型+桥接集成 E2E forward）
  ↓ 走 PT 管线，验证 MSBridgeWrapper 完整编排
Integration 2: 全栈集成（LLM 推理链路端到端）
  ↓ 最终验收
```

---

## 第一部分：Pure Model（纯模型层）— `ms_omni_models`

> 纯 MindSpore 模型类 `ms.nn.Cell`，不包含任何 PT 适配代码。模型可以在纯 MS 环境下独立运行和测试。
> 共 **26** 项。

### 1.1 MLA Attention 模块（10 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 1.1.1 | 1:1 复刻：Q 投影路径 | q_a_proj → layernorm → q_b_proj 输出与 PT 参考一致 (cosine sim > 0.999) | ⬜ |
| 1.1.2 | 1:1 复刻：KV 压缩投影 | kv_a_proj_with_mqa 输出正确 | ⬜ |
| 1.1.3 | 1:1 复刻：KV LayerNorm | kv_a_layernorm 输出正确 | ⬜ |
| 1.1.4 | 1:1 复刻：kv_b_proj → nope/v 展开 | 展开逻辑正确 | ⬜ |
| 1.1.5 | 1:1 复刻：o_proj 输出投影 | 输出投影正确 | ⬜ |
| 1.1.6 | 1:1 复刻：Rotary Embedding | RoPE 应用正确 (cosine sim > 0.999) | ⬜ |
| 1.1.7 | Prefill 数学正确性 (batch=1, seq=16) | 纯 MS forward 输出 vs PT 参考 (atol=2e-2) | ⬜ |
| 1.1.8 | Prefill 数学正确性 (batch=8, seq=160) | 多序列 prefill 正确 | ⬜ |
| 1.1.9 | Decode 数学正确性 (batch=1, seq=16) | Decode 输出 vs PT 参考 | ⬜ |
| 1.1.10 | Decode 数学正确性 (batch=8, seq=160) | 多序列 decode 正确 | ⬜ |

### 1.2 Fused MoE 模块（6 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 1.2.1 | MoE gating top-k | `npu_moe_gating_top_k` MS 等价输出 topk_weights / topk_ids vs PT 参考 | ⬜ |
| 1.2.2 | Grouped matmul 专家计算 | gate_up_proj / down_proj 输出正确 | ⬜ |
| 1.2.3 | SwiGLU 激活 | 输出与参考 SiLU + gate 一致 | ⬜ |
| 1.2.4 | Shared expert + routed expert 合并 | 共享专家输出与路由专家输出合并正确 | ⬜ |
| 1.2.5 | e_score_correction_bias 门控 | gating 中 bias 生效正确 | ⬜ |
| 1.2.6 | 纯 MS MoE forward 端到端 | 纯 MS 环境 MoE 完整 forward vs PT 参考 | ⬜ |

### 1.3 MTP 模块（2 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 1.3.1 | PanguV2MultiTokenPredictorLayer forward | enorm/hnorm/eh_proj + mtp_block 输出正确 | ⬜ |
| 1.3.2 | PanguV2MTP 纯 MS forward | 多步投机解码 forward 正确 | ⬜ |

### 1.4 Embedding & LM Head（2 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 1.4.1 | VocabParallelEmbedding 纯 MS 复刻 | embed_input_ids 输出与 PT 参考一致 | ⬜ |
| 1.4.2 | ParallelLMHead / LogitsProcessor | compute_logits 输出正确 | ⬜ |

### 1.5 Weight Loading & Config（6 项）— `ms_omni_models` + `ms_omni_npu`

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 1.5.1 | stacked_params_mapping 拼接 | QKV/gate_up 等拼接参数加载 shape 和 dtype 正确（PT 切片后转 MS） | ⬜ |
| 1.5.2 | expert_params_mapping 专家权重 | MoE 专家权重正确分发到各 expert | ⬜ |
| 1.5.3 | kv_b_proj 分解为 W_UK/W_UV | `kv_b_proj.weight` 分解正确 | ⬜ |
| 1.5.4 | 对齐 PT AutoWeightsLoader | MS load_weights 结果与 PT 版各参数数值一致 (allclose) | ⬜ |
| 1.5.5 | 模型配置匹配 | HuggingFace config → PanguV2MoEForCausalLM 正确映射 | ⬜ |
| 1.5.6 | FRACTAL_NZ 格式处理 | FRACTAL_NZ 权重不走 DLPack，从磁盘以 ND 重新加载 | ⬜ |

---

## 第二部分：Bridge（桥接层）— `ms_omni_npu`

> 包含 DLPack 张量转换、forward_context 代理、KV cache 适配、MSBridgeWrapper 编排、多流同步与内存管理。
> 共 **28** 项。

### 2.1 DLPack Tensor 转换（8 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 2.1.1 | tensor_torch2ms 基础路径 | PT tensor → DLPack → MS tensor，共享同一块 NPU 物理内存 | ⬜ |
| 2.1.2 | tensor_ms2torch 基础路径 | MS tensor → DLPack → PT tensor | ⬜ |
| 2.1.3 | tensor_torch2ms_safe：非连续 tensor | strided tensor 先 .contiguous() 再转换 | ⬜ |
| 2.1.4 | 递归转换：dict 嵌套 | `{ "a": pt_tensor, "b": [pt_tensor1, pt_tensor2] }` 递归转换 | ⬜ |
| 2.1.5 | 递归转换：list/tuple 嵌套 | 混合类型列表递归转换 | ⬜ |
| 2.1.6 | None / int / bool 透传 | 非 tensor 类型不转换，原样返回 | ⬜ |
| 2.1.7 | NPU 物理内存共享验证 | PT tensor 修改后 MS tensor 立即可见（同一地址），反之亦然 | ⬜ |
| 2.1.8 | 空 tensor / 零维 tensor 边界 | 边界情况处理 | ⬜ |

### 2.2 forward_context 代理（5 项）

| # | 测试项 | 源文件 | 描述 | 状态 |
|---|---|---|---|---|
| 2.2.1 | _MsMetaProxy 惰性转换 | `attention/backends/test_mla.py` | 按需做 DLPack 转换，缓存 tensor 字段 | ⬜ |
| 2.2.2 | _AttnMetadataProxy 多层代理 | 同上 | __getitem__ 按 layer 创建 _MsMetaProxy | ⬜ |
| 2.2.3 | Block table / slot mapping 代理 | 同上 | paged KV-cache 索引代理，DLPack 转换 | ⬜ |
| 2.2.4 | Causal mask 管理 | 同上 | `SHARE_MASK_TRIL_SPARSE` 代理 | ⬜ |
| 2.2.5 | _swap_forward_context / _restore | 同上 | 替换和恢复机制 | ⬜ |

### 2.3 KV Cache 适配（5 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 2.3.1 | MSAttentionAdapter __setattr__ 拦截 | `kv_cache` 赋值拦截，PT tensor 存为 `_pt_kv_cache` | ⬜ |
| 2.3.2 | MSAttentionAdapter.kv_cache property | 根据需要将 PT tensor 转换为 MS tensor 视图 | ⬜ |
| 2.3.3 | invalidate_ms_views | sleep/wake 后清缓存，下次访问自动重建 | ⬜ |
| 2.3.4 | static_forward_context 替换 | post_load 中替换 MS attention 实例为 adapter | ⬜ |
| 2.3.5 | Chunked prefill 代理 | gather/merge 调用次数验证 | ⬜ |

### 2.4 MSBridgeWrapper 核心（4 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 2.4.1 | __call__ 完整编排 | tensor 转换 → forward_context swap → distributed swap → sync → forward → sync → restore | ⬜ |
| 2.4.2 | compute_logits 独立路径 | 无 forward_context 依赖，仅 tensor 转换 + sync | ⬜ |
| 2.4.3 | finally 恢复保证 | forward/异常后 forward_context/distributed 正确恢复 | ⬜ |
| 2.4.4 | Profile / dummy_run | MS 模型内存估算，从可用内存中扣除 | ⬜ |

### 2.5 多流同步与内存管理（6 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 2.5.1 | ACL Event: PT→MS 同步 | `before_ms_forward()` PT stream 完成后 MS stream 才开始 | ⬜ |
| 2.5.2 | ACL Event: MS→PT 同步 | `after_ms_forward()` MS stream 完成后 PT stream 才继续 | ⬜ |
| 2.5.3 | Event 生命周期管理 | 销毁时先 Query 完成再 Destroy，无内存泄漏 | ⬜ |
| 2.5.4 | 双端 empty_cache | `ms.runtime.empty_cache()` + `torch.npu.empty_cache()` | ⬜ |
| 2.5.5 | MS 模型 sleep/wake | MS 权重 CPU offload → load，wake 后 invalidate KV cache views | ⬜ |
| 2.5.6 | OOM / 异常后恢复 | forward 异常后 forward_context/distributed 正确恢复 | ⬜ |

---

## 第三部分：Distributed（分布式并行）— `ms_omni_npu`

> HCCL 句柄复用、MS 通信组创建、_MsGroupProxy 代理、swap 机制、TP/EP/PP/CP 分布式正确性。
> 共 **17** 项。

### 3.1 Comm Group 通信组（7 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 3.1.1 | 标准组创建 | world / tp / pp / dp / ep 从 PT ProcessGroup 创建 MS 通信组 | ⬜ |
| 3.1.2 | 扩展组创建 | local_world + layer_parallel_{idx}_{tag} 层级组创建 | ⬜ |
| 3.1.3 | _MsGroupProxy.all_reduce | 模拟 PT GroupCoordinator，底层走 ms.communication | ⬜ |
| 3.1.4 | _MsGroupProxy.all_gather | 多卡 all_gather shape 正确 | ⬜ |
| 3.1.5 | _MsGroupProxy.reduce_scatter | reduce_scatter 正确 | ⬜ |
| 3.1.6 | 分布式 swap 机制 | `_swap_ms_distributed()` 替换 vllm.distributed / parallel_state_ext | ⬜ |
| 3.1.7 | swap 恢复后框架代码不受影响 | 非模型代码继续走 PT HCCL | ⬜ |

### 3.2 分布式并行（10 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 3.2.1 | NPU 设备可用性 | MindSpore Ascend 设备检测 | ⬜ |
| 3.2.2 | Tensor 创建 | 在 NPU 上创建 tensor | ⬜ |
| 3.2.3 | HCCL all_reduce (sum) | 多卡 all_reduce 结果 = sum(rank values) | ⬜ |
| 3.2.4 | HCCL all_gather | 多卡 all_gather shape 正确 | ⬜ |
| 3.2.5 | 点对点 send/recv | 通信数值正确 | ⬜ |
| 3.2.6 | HCCL backend | MindSpore `hccl` backend 可用 | ⬜ |
| 3.2.7 | All-to-all EP 路径 | PanguV2MOE._forward_all2allv 多卡正确性 | ⬜ |
| 3.2.8 | Pipeline Parallel | PP 转发正确 | ⬜ |
| 3.2.9 | Context Parallel | CP 转发正确 | ⬜ |
| 3.2.10 | PanguV2MoEForCausalLM 分布式 E2E | TP>1 端到端推理正确 | ⬜ |

---

## 第四部分：Engine（引擎层）— `ms_vllm`

> vLLM 引擎调度和请求生命周期。这些是 ms_vllm 仓的通用测试。
> 共 **18** 项。

| # | 测试项 | 源文件 | 优先级 |
|---|---|---|---|
| 4.1 | MLA 后端正确性 | v1/attention/test_mla_backends.py | P0 |
| 4.2 | Sparse MLA | v1/attention/test_sparse_mla_backends.py | P1 |
| 4.3 | Scheduler 基本功能 | v1/core/test_scheduler.py | P0 |
| 4.4 | Prefix Caching | v1/core/test_prefix_caching.py | P0 |
| 4.5 | KV Cache 工具函数 | v1/core/test_kv_cache_utils.py | P0 |
| 4.6 | Async Scheduling E2E | v1/e2e/test_async_scheduling.py | P0 |
| 4.7 | Speculative Decode | v1/e2e/test_spec_decode.py | P0 |
| 4.8 | Context Length | v1/e2e/test_context_length.py | P0 |
| 4.9 | Engine Core | v1/engine/test_engine_core.py | P0 |
| 4.10 | LLM Engine | v1/engine/test_llm_engine.py | P0 |
| 4.11 | OpenAI API 兼容性 | v1/entrypoints/openai/ | P0 |
| 4.12 | LLM 入口点 | v1/entrypoints/llm/ | P0 |
| 4.13 | Async LLM | v1/engine/test_async_llm.py | P1 |
| 4.14 | Output Processor | v1/engine/test_output_processor.py | P1 |
| 4.15 | Parallel Sampling | v1/engine/test_parallel_sampling.py | P1 |
| 4.16 | Engine Args | v1/engine/test_engine_args.py | P1 |
| 4.17 | Async Scheduler | v1/core/test_async_scheduler.py | P1 |
| 4.18 | KV Sharing | v1/core/test_kv_sharing.py | P1 |

---

## 迁移优先级路线图

### Phase 1 — 核心计算 + 桥接 (P0，阻塞项)

| 层级 | 维度 | Checkbox | 描述 | 数量 |
|---|---|---|---|---|
| Level 1 | Pure Model | ⬜ 1.1.1 - 1.1.10 | MLA Attention 1:1 复刻 | 10 |
| Level 1 | Pure Model | ⬜ 1.2.1 - 1.2.6, 1.4.1 - 1.4.2 | MoE + Embedding 复刻 | 8 |
| Level 2 | Bridge | ⬜ 2.1.1 - 2.1.8 | DLPack Tensor 转换 | 8 |
| Level 2 | Bridge | ⬜ 2.2.1 - 2.2.5, 2.3.1 - 2.3.5 | forward_context 代理 + KV cache 适配 | 10 |
| Level 2 | Bridge | ⬜ 2.4.1 - 2.4.4 | MSBridgeWrapper 核心 | 4 |
| Level 1+2 | Pure Model + Bridge | ⬜ 1.5.1 - 1.5.6 | 权重加载桥接 | 6 |
| Integration 1 | Pure Model → Bridge | ⬜ — | 模型+桥接集成 E2E forward | 隐含在 2.4.1 |

### Phase 2 — 引擎 + 分布式基础 (P0)

| 层级 | 维度 | Checkbox | 描述 | 数量 |
|---|---|---|---|---|
| Level 2 | Distributed | ⬜ 3.1.1 - 3.1.7 | HCCL 复用 + MS 通信组 | 7 |
| Level 3 | Engine | ⬜ 4.1, 4.3 - 4.12 | 核心引擎 + API 入口 | 11 |
| Integration 2 | 全栈 | ⬜ — | 完整 LLM 推理链路 | 隐含在 4.6 |

### Phase 3 — 分布式并行 + 扩展 (P1)

| 层级 | 维度 | Checkbox | 描述 | 数量 |
|---|---|---|---|---|
| Level 2 | Distributed | ⬜ 3.2.1 - 3.2.10 | 分布式并行 | 10 |
| Level 3 | Engine | ⬜ 4.2, 4.13 - 4.18 | 扩展引擎功能 | 7 |
| Level 1 | Pure Model | ⬜ 1.3.1 - 1.3.2 | MTP 模块 | 2 |

---

## 进度统计

| 维度 | 总数 | 已通过 | 进度 |
|---|---|---|---|---|
| Pure Model | 26 | 0 | 0% |
| Bridge | 28 | 0 | 0% |
| Distributed | 17 | 0 | 0% |
| Engine | 18 | 0 | 0% |
| **总计** | **89** | **0** | **0%** |

> 注：前置环境清单 12 项不计入测试 checkbox 总数。

---

## 关键覆盖分析

### 测试层级与执行顺序

测试应按 **3 层 + 2 集成** 的结构逐级执行，每层可以独立推进，但下层通过后上层结果才可信：

```
 Level 1: ms_omni_models (纯 MS 模型)
   └── 验证模型 forward 数学正确性
   └── 纯 MS 环境，与 PT reference 对比 (cosine sim > 0.999)
   └── 不需要 Bridge / vLLM

 Level 2: ms_omni_npu 组件 (DLPack / Comm Group / HCCL)
   └── 验证桥接基础设施原语
   └── 独立单元测试

 Level 3: ms_vllm 引擎 (Scheduler / KV Cache / Engine Core)
   └── 验证引擎调度逻辑
   └── 有 vLLM 现成测试参考

 Integration 1: ms_omni_models → ms_omni_npu (模型 + 桥接集成)
   └── MSBridgeWrapper 加载模型
   └── forward_context 代理 + KV cache 注入
   └── 权重加载端到端
   └── 走 PT 管线 forward

 Integration 2: 全栈集成 (ms_omni_models → ms_omni_npu → ms_vllm)
   └── LLM("PanguV2") 完整推理链路
   └── 含多卡 TP/PP/EP
   └── 最终验收
```

### 覆盖充分 (现有 omni-npu 测试可复用)
- MLA Attention 数学正确性：基础算子组合验证
- 分布式通信：HCCL all_reduce/all_gather/send_recv
- vLLM 引擎：Scheduler / KV Cache / Engine Core（现成 vLLM 测试）

### 完全空白 (需要新增测试的重大缺口)

| 测试层级 | 缺口 | 项数 | 负责仓 |
|---|---|---|---|
| Level 1 | 纯 MS 模型 1:1 复刻验证（MLA/MoE/Embedding/Logits/MTP） | 26 | `ms_omni_models` |
| Level 2 | DLPack tensor 转换 | 8 | `ms_omni_npu` |
| Level 2 | HCCL 句柄复用 + MS 通信组 | 7 | `ms_omni_npu` |
| Level 2 | MSBridgeWrapper 编排 | 4 | `ms_omni_npu` |
| Level 2 | forward_context 代理 | 5 | `ms_omni_npu` |
| Level 2 | KV cache property 代理 | 5 | `ms_omni_npu` |
| Level 2 | 多流同步 (ACL Event) | 6 | `ms_omni_npu` |
| Level 2+3 | 分布式并行（EP/PP/CP + all-to-all） | 10 | `ms_omni_npu` + `ms_vllm` |
| Integration 1 | 权重加载桥接 | 6 | `ms_omni_models` + `ms_omni_npu` |
| Integration 1+2 | 端到端集成测试 | 隐含 | 全栈 |

### 建议执行策略

```
Phase 1 (P0): Level 1(复刻) → Level 2(Bridge) → Integration 1(模型+桥接)
Phase 2 (P0): Level 2(Distributed) → Level 3(Engine)
Phase 3 (P1): Level 2+3(分布式并行) → Integration 2(全栈)
```

---

## 使用说明

1. **每个 checkbox 对应一个具体的测试验收点**
2. **迁移方法**：找到原 test 或用混跑方案设计新测试 → 用 MindSpore API 重写 → 在 Ascend NPU 上运行通过 → `⬜` 改为 `✅`
3. **数学正确性基准**：保留 PyTorch reference，用 `ms.ops.allclose` 或 cosine sim 对比
4. **测试层级**：按 Level 1 → Level 2 → Level 3 → Integration 1 → Integration 2 逐级推进
5. **先 Phase 1 → Phase 2 → Phase 3**，按优先级逐步推进
6. **代码仓映射**：
   - Pure Model → `ms_omni_models`
   - Bridge + Distributed → `ms_omni_npu`
   - Engine → `ms_vllm`
