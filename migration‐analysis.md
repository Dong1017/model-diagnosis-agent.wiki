# PanguV2 torch_npu → MindSpore 迁移：测试验收 Checkbox v0.2

> 基于 `omni_npu_ms_hybrid_design_final.md` 混跑方案，聚焦 `PanguV2MoEForCausalLM` / `PanguV2MTP`，
> 按 **3 个责任 Owner** 组织：混跑方案(Owner 1) / MS API 平替(Owner 2) / 自定义算子包(Owner 3)。

---

## 怎么读这份文档

这份文档不是逐条搬运 `omni-npu` / `vllm` 的全部 pytest，而是把 PanguV2 从 torch_npu 迁到 MindSpore 时必须验收的风险面整理成 checklist。

先看这五块即可：

| 你想知道什么 | 先看哪里 | 结论 |
|---|---|---|
| 推理全流程是什么样的 | **Section 1 — 推理全流程概览** | vLLM 启动 → MSBridgeWrapper → execute_model 的完整数据流 |
| 我的负责范围有哪些 | **Section 2~4 — 按 Owner** | Owner 1 混跑 / Owner 2 MS API平替 / Owner 3 自定义算子包 |
| 各 Owner 之间如何配合 | **Section 5 — 用例总览** | 交叉引用矩阵、依赖关系、遗漏跟踪 |
| 现有测试怎么复用 | **附录 A — 测试引用** | EXISTING 测试文件映射、NEW 测试设计 |
| 首发必须守住哪些能力 | **附录 B — 迁移优先级路线图** | Phase 1/2 是 P0 release gate |

### Section 编号映射（新旧对照）

| 新 Section | 旧 Section | 包含内容 |
|---|---|---|
| Section 0: 前置信息 | —（更新） | 怎么读、环境清单、架构总览 |
| Section 1: 推理全流程概览 | —（新写） | 架构图、三层结构、DLPack/ACL Event |
| Section 2: Owner 1 混跑方案 | 2.x + 3.1~3.2.6 + 4.x + 5.x | Bridge + Comm Group + HCCL + Engine + Integration |
| Section 3: Owner 2 MS API平替 | 1.x + 3.2.7~3.2.10 | Pure Model + 分布式模型 |
| Section 4: Owner 3 自定义算子包 | 3.3.x | Custom Ops / Ascend Kernels |
| Section 5: 用例总览 | —（新写） | 交叉引用矩阵、依赖关系、遗漏跟踪、API 映射 |

---

## 前置环境清单

| # | 项目 | 混跑方案 | 纯MS方案 |
|---|---|---|---|
| 0.1 | PTA 版本 | 2.9.0 | — |
| 0.2 | CANN 版本 | 8.5.1 | 8.5.1 |
| 0.3 | MindSpore 版本 | 2.9.0 | 2.9.0 |
| 0.4 | 验证机器型号 | ❓ | ❓ |
| 0.5 | 验证环境 | ❓ | ❓ |
| 0.6 | 启动命令 | ❓ | ❓ |
| 0.7 | NPU 可用性检测 | `torch_npu.is_available()` | `mindspore.npu.is_available()` 或等价 |
| 0.8 | 环境跳过装饰器 | `@unittest.skipIf(not NPU_AVAILABLE)` | `@unittest.skipIf(not ASCEND_AVAILABLE)` |
| 0.9 | 测试环境清理 | `cleanup_dist_env_and_memory()` | 等价资源回收 |
| 0.10 | 参考基准（Reference） | ❓ | ❓ |
| 0.11 | 推理封装 | VllmRunner | 等价推理封装 |
| 0.12 | 数值断言 | `torch.allclose(a, b, rtol, atol)` | `mindspore.ops.allclose` 或等价 |
| 0.13 | MindSpore Ascend smoke | 无 | `ms.set_context(device_target="Ascend")` + 单卡 tensor/算子可执行 |
| 0.14 | HCCL smoke | `torch.distributed`/HCCL | `ms.communication.init("hccl")` + all_reduce/all_gather 可执行 |
| 0.15 | 失败记录 | pytest 日志 | 记录硬件、driver/CANN、commit、命令、pass/fail/skip/xfail、失败归因 |
| 0.16 | skip/xfail 口径 | ❓ | ❓ |

---

## 架构维度总览

将测试验收分为 **3 个责任 Owner**，对应到 **3 个目标代码仓**：

| Owner | 定义 | 对应目标仓 | 项数 | 对应测试层级 |
|---|---|---|---|---|
| **Owner 1 — 混跑方案** | omni-npu PT 复用 + ms_vllm 桥接/引擎（Bridge、Comm Group、HCCL、Engine、Integration） | `ms_vllm` + `omni-npu`(PT) | 67 | Level 2b/3 + Integration |
| **Owner 2 — MS API 平替** | ms_omni_models 纯 MS 模型复刻 + ms_omni_npu API 封装层（Attention/MoE/MTP/Embedding/权重加载） | `ms_omni_models` + `ms_omni_npu`(API层) | 30 | Level 1 + Level 2a(API层) |
| **Owner 3 — 自定义算子包** | aclnn 自定义算子（fuse 算子等）、ms_custom_ops 算子包、算子验证 | 独立算子包 + `ms_omni_npu`(验证) + MS Core | 9 | Level 2a |
| **总计** | | | **106** | |

### 架构边界规则

三个子仓的依赖关系：

```
ms_omni_npu ──> 不依赖其他 ms-models 子仓（最底层，MS 算子/通信组封装）
ms_omni_models ──> ms_omni_npu（使用 MS 算子封装）
ms_vllm ──> ms_omni_models + ms_omni_npu（桥接层编排模型和算子）
```

规则：

- **`ms_omni_models`**：只放纯 MindSpore 模型和权重映射。
  - **可以 import `ms_omni_npu`** — 使用 MS 侧算子封装（attention、MoE、linear 等）
  - **不得 import `ms_vllm`** — 不反向依赖桥接层
  - **不得 import `torch`、`torch_npu`、`vllm`、`omni_npu`** — 纯 MS 模型
  - 不承担 DLPack、stream sync、forward_context 或 distributed swap
  - 现有 `omni_models/models/pangu_v2/pangu_v2_moe.py` 是 PT 侧旧实现（混跑方案直接复用），可以 import torch/torch_npu/vllm/omni_npu — 这**不影响规则**，因为该文件不属于新仓。
- **`ms_omni_npu`**：提供 MindSpore Ascend/NPU 能力，包括 attention/MoE/linear/embedding 等算子封装、MS 通信组、HCCL group proxy、KV cache 的 MS 侧能力。不依赖其他 ms-models 子仓。
- **`ms_vllm`**：承载 vLLM/omni-npu 适配，包括 `MSBridgeWrapper`、DLPack 转换、`forward_context` proxy、distributed swap 作用域、插件注入、回退控制和 E2E/API 验收入口。可以 import `ms_omni_models` 和 `ms_omni_npu`，是编排层。
- 非模型代码（KV connector、worker PP send/recv、sampler、API、调度器）默认继续走 PT/vLLM 路径；只有 `MSBridgeWrapper.__call__` 的 try/finally 作用域内允许临时切到 MS 通信。

### 测试规模与承接口径

- `omni-npu/tests/integration`：6 个测试文件，21 个未展开 test 入口；attention 和 distributed 已显式映射，models/config loader 通过 Owner 2 权重加载显式承接。
- `vllm/tests`：沿用验收清单口径，715 个测试文件 / 3007 个未展开 test 入口。
- 本文按 PanguV2 MindSpore 迁移风险承接关键路径，不机械搬运全部 `vllm/tests`；未进入首发范围的 CUDA/ROCm、非目标模型族、多模态、LoRA、量化专项应作为 baseline、裁剪项或后续回归池记录。

### 测试层级

测试应按以下 **3 层 + 2 集成** 逐级推进：

```
Test Level 1: ms_omni_models（纯 MS 模型 forward 数学正确性）— Owner 2
  ↓ 独立可测，仅需 MS 环境 + PT reference
Test Level 2a: ms_omni_npu 组件 — Owner 2（API 封装）+ Owner 3（自定义算子验证）
  ├ MS Ascend 算子封装（attention/MoE/linear 等 API）— Owner 2
  └ 自定义算子验证（aclnn）— Owner 3
  ↓ 独立可测，验证 MS API 封装和算子正确性
Test Level 2b: ms_vllm Bridge（DLPack / MSBridgeWrapper / forward_context / KV adapter）— Owner 1（混跑）
  ↓ 独立可测，验证桥接原语和作用域恢复
Test Level 3: ms_vllm 引擎（Scheduler / KV Cache / Engine Core）— Owner 1（混跑）
  ↓ 有 vLLM 现成测试可参考
Integration 1: ms_omni_models → ms_vllm → ms_omni_npu（模型+桥接+组件集成 E2E forward）
  ↓ 走 PT 管线，验证 MSBridgeWrapper 完整编排 — Owner 1（混跑）主导
Integration 2: 全栈集成（LLM 推理链路端到端）
  ↓ 最终验收 — Owner 1（混跑）主导
```

---

## Section 1: 推理全流程概览

### 1.1 整体数据流

```
Scheduler → NPUWorker.load_model()
  → PT Model init（@load_model_decorator）
  → post_load() 构建 MS 模型、MSBridgeWrapper、MS 通信组

NPUModelRunner.execute_model(scheduler_output)
  │
  ├─ prepare_inputs() → InputBatch（attn_metadata, input_ids, positions...）
  │     ↑ Owner 1: 输入准备（PT 侧）
  │
  ├─ set_forward_context() [thread-local inject]
  │     ↑ Owner 1: forward_context 设置
  │
  ├─ MSBridgeWrapper.__call__() ← Owner 1: 桥接入口
  │    │
  │    ├─ Step 1: PT → MS DLPack tensor 转换
  │    │     ↑ Owner 1: DLPack 零拷贝
  │    │
  │    ├─ Step 2: forward_context proxy swap
  │    │     ↑ Owner 1: _AttnMetadataProxy 惰性转换
  │    │
  │    ├─ Step 3: distributed 模块 swap
  │    │     ↑ Owner 1: _swap_ms_distributed()
  │    │
  │    ├─ Step 4: BidirectionalSync.before_ms_forward()
  │    │     ↑ Owner 1: ACL Event PT→MS 同步
  │    │
  │    ├─ Step 5: MS model forward() ← Owner 2: ms_omni_models
  │    │    │
  │    │    ├─ MS Embedding                           Owner 2
  │    │    ├─ MS Attention                            Owner 2（使用 Owner 3 的自定义算子）
  │    │    │     └─ KV cache via DLPack view          Owner 1
  │    │    ├─ MS MoE / MLP                            Owner 2（使用 Owner 3 的自定义算子）
  │    │    └─ MS Comm: ops.AllReduce / AllGather     Owner 3（使用 Owner 1 复用的 HCCL 句柄）
  │    │
  │    ├─ Step 6: BidirectionalSync.after_ms_forward()
  │    │     ↑ Owner 1: ACL Event MS→PT 同步
  │    │
  │    ├─ Step 7: MS → PT DLPack tensor 转换
  │    │     ↑ Owner 1: hidden_states 转回 PT tensor
  │    │
  │    └─ Step 8: Restore forward_context / distributed
  │          ↑ Owner 1: finally 恢复保证
  │
  ├─ compute_logits() [MSBridgeWrapper 拦截]
  │     ↑ Owner 1: tensor 转换 + sync
  │
  └─ sample_tokens() [PT side]
        ↑ 采样、detokenizer 全走 PT
```

摘自 `omni_npu_ms_hybrid_design_final.md`

### 1.2 三层结构

设计文档将混跑方案分为三层，与 Owner 的对应关系：

```
+------------------------------------------------------------------+
| Layer 3: Model Implementation（MS 1:1 replica, pynative）        |
|   FlashCommLinear / NPU Attention / FusedMoE / ...               |
|   ← Owner 2: ms_omni_models                                      |
+------------------------------------------------------------------+
| Layer 2: Bridge Layer（MSBridgeWrapper）                          |
|   tensor convert / forward_context proxy / stream sync            |
|   KV cache view / weight loading                                  |
|   ← Owner 1: ms_vllm                                              |
+------------------------------------------------------------------+
| Layer 1: Infrastructure                                           |
|   DLPack / HCCL reuse + comm groups / memory / sleep-wake         |
|   ← Owner 1（DLPack/stream/sleep-wake）                          |
|   ← Owner 3（HCCL/自定义算子包）                                 |
+------------------------------------------------------------------+
```

### 1.3 核心概念

**DLPack 零拷贝**：PT tensor 和 MS tensor 共享同一块 NPU 物理内存，无数据拷贝。

```python
ms_tensor = ms.utils.dlpack.from_dlpack(torch.utils.dlpack.to_dlpack(pt_tensor))
```

**ACL Event 双向同步**：PT 和 MS 各自运行在独立 NPU stream 上，通过 ACL C API Event 精确同步，避免全设备屏障的性能损耗。

**MSBridgeWrapper 生命周期**：在 `post_load()` 中创建，包裹 MS 模型替换 `runner.model`，在 `__call__` 中完成 tensor 转换、context swap、分布式 swap、同步、forward、恢复的完整编排。

**数据流一句话**：PT tensor → DLPack → MS tensor → MS forward → ACL Event 同步 → MS result → DLPack → PT tensor。

---

## Section 2: Owner 1 — 混跑方案

> **范围**：omni-npu PT 复用 + ms_vllm 桥接/引擎。包含 Bridge（DLPack、forward_context、KV cache、MSBridgeWrapper、多流同步）、Comm Group、HCCL 基础、引擎层、集成与门禁。
> 共 **67** 项。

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

### 2.6 Comm Group 通信组（8 项）

HCCL 句柄提取与复用：从 PT ProcessGroup/backend 提取 HCCL 通信名称（`get_hccl_comm_name`），MS 通信组和算子共享 PT 已有的 HCCL 句柄而非新建。对应源码 `pangu_v2_moe.py:203-207`。

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 2.6.1 | HCCL 句柄提取 | 从 PT ProcessGroup/backend 提取 HCCL 通信名称，验证句柄有效性 | ⬜ |
| 2.6.2 | 标准组创建 | world / tp / pp / dp / ep 从 PT ProcessGroup 创建 MS 通信组，使用提取的 HCCL 句柄 | ⬜ |
| 2.6.3 | 扩展组创建 | local_world + layer_parallel_{idx}_{tag} 层级组创建 | ⬜ |
| 2.6.4 | _MsGroupProxy.all_reduce | 模拟 PT GroupCoordinator，底层走 ms.communication（复用 PT HCCL 句柄） | ⬜ |
| 2.6.5 | _MsGroupProxy.all_gather | 多卡 all_gather shape 正确（复用 PT HCCL 句柄） | ⬜ |
| 2.6.6 | _MsGroupProxy.reduce_scatter | reduce_scatter 正确（复用 PT HCCL 句柄） | ⬜ |
| 2.6.7 | 分布式 swap 机制 | `_swap_ms_distributed()` 替换 vllm.distributed / parallel_state_ext | ⬜ |
| 2.6.8 | swap 恢复后框架代码不受影响 | 非模型代码继续走 PT HCCL | ⬜ |

### 2.7 HCCL 基础（6 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 2.7.1 | NPU 设备可用性 | MindSpore Ascend 设备检测 | ⬜ |
| 2.7.2 | Tensor 创建 | 在 NPU 上创建 tensor | ⬜ |
| 2.7.3 | HCCL all_reduce (sum) | 多卡 all_reduce 结果 = sum(rank values) | ⬜ |
| 2.7.4 | HCCL all_gather | 多卡 all_gather shape 正确 | ⬜ |
| 2.7.5 | 点对点 send/recv | 通信数值正确 | ⬜ |
| 2.7.6 | HCCL backend | MindSpore `hccl` backend 可用 | ⬜ |

### 2.8 引擎层（18 项）

| # | 测试项 | 源文件 | 优先级 | 状态 |
|---|---|---|---|---|
| 2.8.1 | MLA 后端正确性 | v1/attention/test_mla_backends.py | P0 | ⬜ |
| 2.8.2 | Sparse MLA | v1/attention/test_sparse_mla_backends.py | P1 | ⬜ |
| 2.8.3 | Scheduler 基本功能 | v1/core/test_scheduler.py | P0 | ⬜ |
| 2.8.4 | Prefix Caching | v1/core/test_prefix_caching.py | P0 | ⬜ |
| 2.8.5 | KV Cache 工具函数 | v1/core/test_kv_cache_utils.py | P0 | ⬜ |
| 2.8.6 | Async Scheduling E2E | v1/e2e/test_async_scheduling.py | P0 | ⬜ |
| 2.8.7 | Speculative Decode | v1/e2e/test_spec_decode.py | P0 | ⬜ |
| 2.8.8 | Context Length | v1/e2e/test_context_length.py | P0 | ⬜ |
| 2.8.9 | Engine Core | v1/engine/test_engine_core.py | P0 | ⬜ |
| 2.8.10 | LLM Engine | v1/engine/test_llm_engine.py | P0 | ⬜ |
| 2.8.11 | OpenAI API 兼容性 | v1/entrypoints/openai/ | P0 | ⬜ |
| 2.8.12 | LLM 入口点 | v1/entrypoints/llm/ | P0 | ⬜ |
| 2.8.13 | Async LLM | v1/engine/test_async_llm.py | P1 | ⬜ |
| 2.8.14 | Output Processor | v1/engine/test_output_processor.py | P1 | ⬜ |
| 2.8.15 | Parallel Sampling | v1/engine/test_parallel_sampling.py | P1 | ⬜ |
| 2.8.16 | Engine Args | v1/engine/test_engine_args.py | P1 | ⬜ |
| 2.8.17 | Async Scheduler | v1/core/test_async_scheduler.py | P1 | ⬜ |
| 2.8.18 | KV Sharing | v1/core/test_kv_sharing.py | P1 | ⬜ |

### 2.9 集成与门禁（8 项）

| # | 测试项 | 描述 | 优先级 | 状态 |
|---|---|---|---|---|
| 2.9.1 | 单卡 bridge E2E prefill+decode | `ms_hybrid_models=<PanguV2>` 启用后，走 PT 管线 + MS 模型完成一次 prefill 和至少 1 步 decode；输出 hidden_states/logits 与 PT baseline 对齐 | P0 | ⬜ |
| 2.9.2 | `compute_logits` + sampler E2E | MS `compute_logits` 返回 PT tensor，后续 sampler/logprobs/detokenizer 不需要感知 MS | P0 | ⬜ |
| 2.9.3 | 禁用 bridge 回退 PT | 不传 `ms_hybrid_models`（不启用混跑）时，PanguV2 完全走原 PT 路径，行为与迁移前一致 | P0 | ⬜ |
| 2.9.4 | bridge 初始化失败回退 | MS 模型、MS 通信组或权重加载失败时不污染 PT runtime；后续 PT 请求可继续执行或明确 fail-fast | P0 | ⬜ |
| 2.9.5 | OpenAI API smoke | `/health`、`/v1/models`、`/v1/chat/completions` 非流式和流式请求可完成，错误码/响应 schema 与 PT baseline 兼容 | P0 | ⬜ |
| 2.9.6 | TP>1 全栈 E2E | TP>1 时 HCCL/MS group/bridge/sampler 共同工作，输出与单卡或 PT golden 在约定容差内对齐 | P0 | ⬜ |
| 2.9.7 | PD 分离 smoke | 1P1D 下 prefill/decode worker、RDMA KV transfer、ZMQ ACK 和 MS KV cache view 共同工作；`free_blocks` 后不读旧 view | P1 | ⬜ |
| 2.9.8 | 安全分析与 unsupported 能力清单 | 记录 DLPack 生命周期、stream event、swap 泄漏、scheduler 清理、FRACTAL_NZ、自定义 dtype、LoRA、量化、MHC/MOME、`all_to_all_single`、PP/ms.jit 状态和 skip/xfail 理由 | P0 | ⬜ |

---

## Section 3: Owner 2 — MS API 平替

> **范围**：ms_omni_models 纯 MS 模型复刻 + ms_omni_npu API 封装层。包含 MLA Attention（通过 `NPUPanguSparseAttention`）、Fused MoE（通过 `NPUSharedFusedMoE`）、MTP、Embedding/LM Head、权重加载 & Config、分布式并行。
>
> **源码验证**（`pangu_v2_moe.py`）：
> - Attention 使用 `omni_npu.v1.layers.attention.npu_pangu.NPUPanguSparseAttention`（omni-npu 自定义 attention，非 vLLM 内置 MLA backend）
> - MoE 使用 `omni_npu.layers.fused_moe.layer.NPUSharedFusedMoE`（omni-npu 自定义 fused MoE，非 vLLM 的 `SharedFusedMoE`）
> - MoE gating 使用 `torch_npu.npu_moe_gating_top_k`（非 `torch.ops._moe_C.topk_softmax`）
> - MoE 支持 4 种 forward 路径，由 `all2all_backend` 和硬件型号决定：`_forward_fused_moe`（本地计算）、`_forward_allgather`（AllGather+ReduceScatter）、`_forward_dispatch_combine`（dispatch/combine 融合算子，Ascend 950 默认路径）、`_forward_all2allv`（All-to-All + re_routing）
> - EPLB 通过 `parallel_config.enable_eplb` 配置，传入 `NPUSharedFusedMoE`
>
> 共 **30** 项。

### 3.1 MLA Attention 模块（10 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 3.1.1 | 1:1 复刻：Q 投影路径 | q_a_proj → layernorm → q_b_proj 输出与 PT 参考一致 (cosine sim > 0.999) | ⬜ |
| 3.1.2 | 1:1 复刻：KV 压缩投影 | kv_a_proj_with_mqa 输出正确 | ⬜ |
| 3.1.3 | 1:1 复刻：KV LayerNorm | kv_a_layernorm 输出正确 | ⬜ |
| 3.1.4 | 1:1 复刻：kv_b_proj → nope/v 展开 | 展开逻辑正确 | ⬜ |
| 3.1.5 | 1:1 复刻：o_proj 输出投影 | 输出投影正确 | ⬜ |
| 3.1.6 | 1:1 复刻：Rotary Embedding | RoPE 应用正确 (cosine sim > 0.999) | ⬜ |
| 3.1.7 | Prefill 数学正确性 (batch=1, seq=16) | 纯 MS forward 输出 vs PT 参考 (atol=2e-2) | ⬜ |
| 3.1.8 | Prefill 数学正确性 (batch=8, seq=160) | 多序列 prefill 正确 | ⬜ |
| 3.1.9 | Decode 数学正确性 (batch=1, seq=16) | Decode 输出 vs PT 参考 | ⬜ |
| 3.1.10 | Decode 数学正确性 (batch=8, seq=160) | 多序列 decode 正确 | ⬜ |

### 3.2 Fused MoE 模块（6 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 3.2.1 | MoE gating top-k | 对齐 `pangu_v2_moe.py` 中 `npu_moe_gating_top_k`，topk_weights/topk_ids 和 `e_score_correction_bias` 生效结果 vs PT 参考 | ⬜ |
| 3.2.2 | MoE routing init/finalize | 对齐 `npu_moe_init_routing_v2`、`npu_moe_finalize_routing`，expanded_x/expanded_row_idx/expert_tokens 和最终还原顺序正确 | ⬜ |
| 3.2.3 | Grouped matmul 专家计算 | 对齐 `npu_grouped_matmul` 两段专家计算，gate_up_proj/down_proj 输出正确 | ⬜ |
| 3.2.4 | SwiGLU 激活 | 对齐 `npu_swiglu`，输出与参考 SiLU + gate 一致 | ⬜ |
| 3.2.5 | Shared expert + routed expert 合并 | 对齐 `NPUSharedFusedMoE` / shared expert 路径，共享专家输出与路由专家输出合并正确 | ⬜ |
| 3.2.6 | 纯 MS MoE forward 端到端 | 纯 MS 环境 MoE 完整 forward vs PT 参考；首轮覆盖 bf16 非量化路径，量化路径默认 xfail | ⬜ |

### 3.3 MTP 模块（2 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 3.3.1 | PanguV2MultiTokenPredictorLayer forward | enorm/hnorm/eh_proj + mtp_block 输出正确 | ⬜ |
| 3.3.2 | PanguV2MTP 纯 MS forward | 多步投机解码 forward 正确 | ⬜ |

### 3.4 Embedding & LM Head（2 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 3.4.1 | VocabParallelEmbedding 纯 MS 复刻 | embed_input_ids 输出与 PT 参考一致 | ⬜ |
| 3.4.2 | ParallelLMHead / LogitsProcessor | compute_logits 输出正确 | ⬜ |

### 3.5 Weight Loading & Config（6 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 3.5.1 | stacked_params_mapping 拼接 | QKV/gate_up 等拼接参数加载 shape 和 dtype 正确（PT 切片后通过 bridge 转 MS） | ⬜ |
| 3.5.2 | expert_params_mapping 专家权重 | MoE 专家权重正确分发到各 expert | ⬜ |
| 3.5.3 | kv_b_proj 分解为 W_UK/W_UV | `kv_b_proj.weight` 分解正确 | ⬜ |
| 3.5.4 | 对齐 PT AutoWeightsLoader | MS load_weights 结果与 PT 版各参数数值一致 (allclose) | ⬜ |
| 3.5.5 | 模型配置匹配 | HuggingFace config → PanguV2MoEForCausalLM 正确映射 | ⬜ |
| 3.5.6 | FRACTAL_NZ 格式处理 | FRACTAL_NZ 权重不走 DLPack，从磁盘以 ND 重新加载 | ⬜ |

### 3.6 分布式并行（4 项）

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 3.6.1 | All-to-all EP 路径 | PanguV2MOE._forward_all2allv 多卡正确性；包含 `dist.all_to_all_single` + `npu_moe_re_routing` + `npu_moe_finalize_routing` 的全链路 | ⬜ |
| 3.6.2 | Pipeline Parallel | PP 转发正确 | ⬜ |
| 3.6.3 | DCP/PCP Context Parallel | DCP/PCP/context parallel 转发正确；若未纳入首发验收，记录能力限制和 xfail/unsupported 依据 | ⬜ |
| 3.6.4 | PanguV2MoEForCausalLM 分布式 E2E | TP>1 端到端推理正确 | ⬜ |

---

## Section 4: Owner 3 — 自定义算子包

> **范围**：aclnn 自定义算子（fuse 算子等）、ms_custom_ops 算子包、算子验证。对应 `omni-apis-analysis.md` 中 79 个 Custom/Fused NPU Op 的分析结果：49 个需加入自定义算子包，8 个已加入 v1.5.0，7 个已加入 master。
> 本节覆盖 PanguV2 实际调用的 torch_npu / torch.ops.custom 算子。先证明单算子数值正确，再进入模型和全栈。
> 共 **9** 项。

| # | 测试项 | 描述 | 优先级 | 状态 |
|---|---|---|---|---|
| 4.1 | Attention fused/sink Tier1 | 覆盖设计文档 Tier1 的 `npu_fused_infer_attention_score`、`npu_fused_infer_attention_sink`；Pangu attention 中 `_npu_attention_pioneer`/sink 路径 prefill/decode 输出与 PT/reference 对齐 | P0 | ⬜ |
| 4.2 | KV cache scatter/update Tier1 | 覆盖 `npu_scatter_pa_kv_cache`、`npu_scatter_nd_update_`、`npu_ai_infra_scatter_block_update_`；slot_mapping/block_table 写入、边界 index、重复 index、空更新行为正确 | P0 | ⬜ |
| 4.3 | KV RMSNorm + RoPE cache Tier1 | 覆盖 `npu_kv_rmsnorm_rope_cache_v2` / `npu_ai_infra_kv_rmsnorm_rope_cache_v2`；对齐 `npu_pangu.py` 的 k_nope/k_pe cache 写入，bf16 非量化路径优先 | P0 | ⬜ |
| 4.4 | Pangu lightning / sparse attention | 覆盖 `npu_lightning_indexer_enhance`、Pangu sparse/pioneer attention 相关路径；按配置启用时输出和 metadata 边界与 PT/reference 对齐 | P0 | ⬜ |
| 4.5 | Tier2 norm / RoPE / SwiGLU 组合 | 覆盖 `npu_rms_norm`、`npu_add_rms_norm`、`npu_rotary_mul`、`npu_swiglu` 的 MS 内置或标准算子组合等价；作为模型层 RMSNorm/RoPE/MLP/MoE 的基础验证 | P0 | ⬜ |
| 4.6 | MoE local routing + expert compute | 覆盖 PanguV2 代码实际调用的 `npu_moe_gating_top_k`、`npu_moe_init_routing_v2`、`npu_grouped_matmul`、`npu_moe_finalize_routing`、`npu_grouped_matmul_finalize_routing`；首轮覆盖 bf16 非量化 | P0 | ⬜ |
| 4.7 | MoE distribute dispatch/combine | 覆盖 `npu_moe_distribute_dispatch_v2`、`npu_moe_distribute_combine_v2`；当 `all2all_backend=deepep_*` 或等价路径启用时，token dispatch/combine 和顺序还原正确 | P1 | ⬜ |
| 4.8 | all_to_all_single / re-routing | 覆盖 PanguV2 all-to-all 路径中的 `dist.all_to_all_single`、`npu_moe_re_routing`；MS 暂无等价时必须明确 xfail，并记录对 EP/MoE 的影响 | P1 | ⬜ |
| 4.9 | Quant / custom dtype / MHC-MOME 占位 | 覆盖 `npu_dynamic_quant`、`npu_dequant_swiglu_quant`、`npu_quant_matmul`、hifloat8/float8、MHC/MOME 相关 custom ops；当前默认 unsupported/xfail，不计入首轮 bf16 release gate | P2 | ⬜ |

---

## Section 5: 用例总览

> 本节是横向交叉引用，展示各推理阶段如何涉及三个 Owner，以及各 API 条目在 omni-apis.xlsx 中的归属。

### 5.1 推理阶段 — Owner 交叉引用矩阵

| 推理阶段 | Owner 1（混跑方案） | Owner 2（MS API平替） | Owner 3（自定义算子包） |
|---|---|---|---|
| **Prefill (batch=1, seq=16)** | 2.4 bridge wrapper, 2.1 DLPack, 2.2 forward_context, 2.5 sync | 3.1 MLA attention prefill, 3.4 LM Head | 4.1 attn fused, 4.2 KV scatter, 4.3 KV RMSNorm+RoPE |
| **Prefill (batch=8, seq=160)** | 2.4 bridge wrapper, 2.5 sync | 3.1.8 multi-seq prefill | 4.1 attn sink |
| **Decode (batch=1)** | 2.4 bridge wrapper, 2.5 sync | 3.1.9 decode | 4.1 attn decode |
| **Decode (batch=8)** | 2.4 bridge wrapper, 2.5 sync | 3.1.10 multi-seq decode | 4.1 attn decode |
| **MoE Forward** | 2.6 all_reduce proxy, 2.7 HCCL | 3.2 MoE gating/routing/matmul | 4.6 MoE routing, 4.7 dispatch |
| **Chunked Prefill** | 2.3.5 gather/merge, 2.5 sync | — | — |
| **TP>1 Inference** | 2.7 HCCL all_reduce, 2.9.6 TP E2E | 3.6.4 distributed E2E | 4.8 all_to_all |
| **PD 分离** | 2.9.7 PD smoke, 2.3 KV adapter | — | — |
| **Engine Scheduler** | 2.8.3, 2.8.4, 2.8.5 | — | — |
| **OpenAI API** | 2.9.5 API smoke | — | — |

### 5.2 跨 Owner 依赖关系

| 依赖方向 | Owner A 提供 | Owner B 消费 | 涉及的 checkbox |
|---|---|---|---|
| Owner 3 → Owner 2 | aclnn 自定义算子（fused attention、scatter、norm 等） | MS 模型 forward 中调用 | 4.1~4.8 → 3.1/3.2 |
| Owner 3 → Owner 1 | HCCL 通信组创建 | MSBridgeWrapper 中 swap 分布式上下文 | 2.6 → 2.4 |
| Owner 1 → Owner 2 | DLPack tensor 转换 | MS 模型权重加载 | 2.1 → 3.5 |
| Owner 1 → Owner 2 | MSBridgeWrapper | MS 模型在混跑管线中运行 | 2.4 → 3.1/3.2 |
| Owner 2 → Owner 1 | ms_omni_models 纯 MS 模型 | MSBridgeWrapper 包裹的模型对象 | 3.x → 2.4.1 |
| Owner 3 → Owner 1 | MS 通信组（_MsGroupProxy） | forward 中 all_reduce 等通信 | 2.6.3~2.6.5 |

### 5.3 遗漏跟踪

以下 omni_npu Python 模块在当前 checkbox 中未被显式跟踪。它们属于 PT 侧 omni_npu 组件，在混跑方案（Owner 1）下直接复用。

| 模块 | 路径 | 性质 | 当前状态 |
|---|---|---|---|
| **MOME**（Mamba+MoE hybrid） | `omni_npu/layers/mome/`（mome.py, npu_mome.py, mome_rl.py） | PT 侧 omni_npu 组件，混跑方案直接复用 | 未跟踪，归 Owner 1 |
| **NPU MLA Wrapper** | `omni_npu/layers/attention/npu_mla_wrapper.py` | PT 侧 attention 封装层 | 未跟踪，归 Owner 2 |
| **Causal Conv1d / FLA ops** | `omni_npu/layers/ops/causal_conv1d.py`, `fla_ops.py` | PT 侧 Python 算子实现 | 未跟踪，归 Owner 1 |
| **DeepSeek Scaling RoPE** | `omni_npu/layers/rotary_embedding/deepseek_scaling_rope.py` | PT 侧 position encoding | 未跟踪，归 Owner 1 |
| **NPU Prefetch** | `omni_npu/v1/layers/prefetch.py` | PT 侧调度/预取 | 未跟踪，归 Owner 1 |

**建议**：这些模块的正确性通过混跑 E2E（2.9.1 / 2.9.6）覆盖，暂不新增独立 checkbox 条目。

### 5.4 omni-apis.xlsx API 条目映射

基于 `omni-apis-analysis.md` 的 476 条 API 分析：

| API 分类 | 数量 | 主要归属 Owner | 说明 |
|---|---|---|---|
| **DIRECT_CANDIDATE** | 234 | Owner 2 | MS 有直接等价 API，ms_omni_npu API 封装层覆盖 |
| **NEEDS_ADAPTATION** | 94 | Owner 1 + Owner 3 | 需要适配：Runtime/Bridge 类归 Owner 1，算子类归 Owner 3 |
| **NO_REPLACEMENT** | 121 | Owner 3 | MS 无等价物，主要是自定义 NPU 算子 |
| DEPRECATED_OR_LEGACY | 4 | — | 已废弃 |
| EXTERNAL_OR_NON_MS | 2 | — | 非 MS 范畴 |
| INTERNAL_OR_PRIVATE | 2 | — | 内部/私有 API |

**同事已分析（80 条，I 列非空）**：
- 79 条为 Custom/Fused NPU Op，100% 覆盖 → 归 Owner 3
- 49 条确认为"需要加入自定义算子包" → 对应 4.1~4.8
- 10 条为"vllm python实现，无需新增aclnn" → 混跑方案直接复用，归 Owner 1

### 5.5 模型注册

`PanguV2MoEForCausalLM` 通过 `omni_models/models/__init__.py` 注册到 vLLM ModelRegistry：

```python
# 注册模型类
ModelRegistry.register_model(
    "PanguV2MoEForCausalLM",
    "omni_models.models.pangu_v2.pangu_v2_moe:PanguV2MoEForCausalLM")

# 注册 HuggingFace Config
class PanguV2MoEConfig(PretrainedConfig):
    model_type = "pangu_v2_moe"
AutoConfig.register("pangu_v2_moe", PanguV2MoEConfig)
```

这个注册是三个 Owner 的交汇点：
- **Owner 1**：MSBridgePlugin 在 `post_load()` 中通过 MSBridgeWrapper 包裹注册的模型
- **Owner 2**：构建 `pangu_v2_moe.py` 中的 `PanguV2MoEForCausalLM` 类
- **Owner 3**：提供该类 forward 中调用的自定义算子

同时注册的还有：
- `PanguUltraMoEForCausalLM`（Pangu Ultra）
- `PanguEmbeddedForCausalLM`
- `PanguProMoEV2ForCausalLM`
- `OpenPanguVLForConditionalGeneration`（多模态）
- `OpenPanguVLMTPModel`（多模态 MTP）
- `OpenPanguOmniForConditionalGeneration`（全模态）
- `PanguV2MTPModel`（Pangu V2 投机解码）

---

## 附录 A: 测试引用与新增设计索引

本节把 checkbox 绑定到可执行测试来源。`EXISTING` 表示现有代码仓中已有可参考或可迁移测试；`NEW` 表示当前仓库未发现直接覆盖，需要在目标仓新增抽象测试。

### 现有测试引用

| Checkbox | 引用类型 | 现有测试文件/目录 | 复用方式 |
|---|---|---|---|
| 3.1.7 - 3.1.10 | EXISTING | `omni-npu/tests/integration/attention/test_npu_mla_math.py::test_npu_mla_prefill_matches_reference`、`::test_npu_mla_decode_matches_reference` | 作为 MLA prefill/decode 数学正确性参考，迁移为纯 MS attention/model 对齐测试。 |
| 3.1.7 - 3.1.8, 2.3.5 | EXISTING | `omni-npu/tests/integration/attention/test_mla_chunked_prefill.py::test_mla_chunked_prefill_matches_full_attention` | 作为 chunked prefill、cache metadata、gather/merge 行为参考。 |
| 3.1, 2.2, 2.8.1 | EXISTING | `omni-npu/tests/unit/attention/backends/test_mla.py::TestNPUAttentionBackendMLAUtilsFunc::*`、`::TestNPUAttentionBackendMLANpuMlaImpl::test_forward_prefill`、`::test_forward_decode` | 作为 MLA backend unit、KV cache reshape、prefill/decode metadata 参考。 |
| 3.1, 2.2, 2.8.1 | EXISTING | `omni-npu/tests/integration/attention/backends/test_mla.py`；`vllm/tests/v1/attention/test_mla_backends.py::test_backend_correctness` | 作为 attention backend metadata/proxy 和 MLA backend 兼容参考。 |
| 3.1, 2.2 | EXISTING | `omni-npu/tests/unit/attention/backends/test_attention.py::TestNPUAttentionBackendDefault*`；`omni-npu/tests/integration/attention/backends/test_attention.py::TestNPUAttentionBackendDefaultImplIntegration::test_forward_decode_path_calls_npu_fused_infer_attention_score` | 作为 decode backend、metadata、KV cache reshape 和融合 attention 路径 smoke 参考。 |
| 3.1, 2.9.7 | EXISTING | `omni-npu/tests/unit/attention/backends/test_pangu_hybrid.py::TestPanguKVCacheSpecs::*`、`::TestMomeManager::*`、`::TestNPUPanguBackends::*`、`::TestPanguPatches::*` | 作为 Pangu hybrid attention/cache patch、KV specs 和 Mome/Pangu backend 行为参考。 |
| 4.1 - 4.6 | EXISTING-REFERENCE | `omni-npu/tests/integration/attention/`、`omni-npu/tests/unit/attention/`、`omni-npu/tests/unit/layers/`、`omni-npu/tests/unit/attention/backends/test_pangu_hybrid.py` | 作为 torch_npu attention/MoE/Tier2 layer 行为参考；MS 等价算子需要新增专项测试。 |
| 4.7 - 4.8 | EXISTING-REFERENCE | `omni-npu/tests/unit/distributed/test_layer_parallel_extensions.py::TestCommunicationOpExtensions::*`；`omni-npu/src/omni_npu/layers/fused_moe/prepare_permute_unpermute_finalize.py` | 作为 MoE distribute/all_to_all/layer parallel 通信参考；MS all_to_all/all_to_allv 等价仍需新增专项。 |
| 2.7.1 - 2.7.6 | EXISTING | `omni-npu/tests/integration/distributed/test_communicator.py::TestNPUCommunicatorIntegration::*`、`::TestNPUCommunicatorMultiDevice::*` | 作为 Ascend/HCCL 设备、tensor、all_reduce/all_gather/send_recv smoke 参考。 |
| 2.6, 2.7 | EXISTING | `omni-npu/tests/unit/distributed/test_communicator.py::TestNPUCommunicatorUnit::*`；`omni-npu/tests/unit/distributed/test_layer_parallel_extensions.py::TestCommunicationOpExtensions::*`、`::TestParallelStateExtensions::*` | 作为 PT/HCCL communicator、layer parallel、pad/slice、local group 参考；MS group 复用仍需新增专项。 |
| 2.9.7 | EXISTING | `omni-npu/tests/unit/connector/test_llmdatadist_connector_v1.py::TestLLMDataDistConnectorV1LifeCycle::*`、`::TestPrefillConnectorScheduler::*`、`::TestDecodeConnectorScheduler::*`、`::TestDecodeConnectorWorker::*` | 作为 PD connector lifecycle、prefill/decode worker 和 async pull 行为参考。 |
| 2.9.7 | EXISTING | `omni-npu/tests/unit/connector/test_llmdatadist_manager_v1.py::TestLLMDataDistManager::*`、`::TestUnregisterLink::*`、`::TestUnregisterMemory::*`、`::TestFinalizeAndReinitLLMDataDist::*` | 作为 datadist link/register/pull/unregister/finalize/reinit 参考。 |
| 2.9.7 | EXISTING | `omni-npu/tests/unit/connector/test_utils.py::TestTPConvertor::*`、`::TestGetPStartRank::*`；`omni-npu/tests/unit/connector/test_register.py::TestSafeRegister::*` | 作为 P/D rank mapping、TP KV 重排、connector 注册参考。 |

### 新增测试设计索引

| 索引 | 对应 checkbox | 目标仓 | 建议测试文件 | 设计说明 |
|---|---|---|---|---|
| NEW-PM-IMPORT | 3.x | `ms_omni_models` | `tests/models/pangu_v2/test_import_boundary.py` | 静态检查纯模型目录不 import `torch`、`torch_npu`、`vllm`、`omni_npu`；允许 `mindspore` 和 `ms_omni_*`。 |
| NEW-PM-WEIGHT-LOAD | 3.5.1 - 3.5.6 | `ms_omni_models` + `ms_vllm` | `tests/models/pangu_v2/test_weight_loading.py` | 构造最小 PanguV2Config，依次验证 stacked/expert/kv_b_proj 映射、AutoWeightsLoader 对齐和 config 映射。 |
| NEW-PM-MOE-UNIT | 3.2.1 - 3.2.6 | `ms_omni_models` + `ms_omni_npu` | `tests/models/pangu_v2/test_moe_components.py` | 固定 gate logits/expert weights，分别验证 gating、grouped matmul、SwiGLU、shared+routed 合并和 MoE forward。 |
| NEW-PANGU-ATTN | 3.1, 2.3 | `ms_omni_npu` | `tests/layers/attention/test_pangu_sparse_attention.py` | 直接覆盖 Pangu-specific attention layer，验证 MLA/DSA/Mome 后端选择、KV cache 接口和 metadata 字段。 |
| NEW-CUSTOM-OPS | 4.1 - 4.9 | `ms_omni_npu` | `tests/custom_ops/test_pangu_v2_ops.py` | 按本地 source 明确算子组建立 MS/reference 对齐：attention fused/sink、KV scatter/update、KV RMSNorm+RoPE cache、Pangu lightning/sparse attention、Tier2 norm/RoPE/SwiGLU、MoE routing/grouped matmul/finalize、MoE dispatch/combine、all_to_all/re-routing、quant/MHC/MOME xfail。 |
| NEW-BR-DLPACK | 2.1.1 - 2.1.8 | `ms_vllm` | `tests/bridge/test_dlpack.py` | 验证 DLPack tensor 转换、非连续 tensor、递归转换、None/int/bool 透传、内存共享、空 tensor 边界。 |
| NEW-BR-FORWARD-CTX | 2.2.1 - 2.2.5 | `ms_vllm` | `tests/bridge/test_forward_context.py` | 验证 _MsMetaProxy 惰性转换、_AttnMetadataProxy 多层代理、block table/slot mapping 代理、causal mask 管理、swap/restore 机制。 |
| NEW-BR-KV | 2.3, 2.9.7 | `ms_vllm` + `ms_omni_npu` | `tests/bridge/test_kv_cache_adapter.py` | 验证 MSAttentionAdapter 拦截、MS view 缓存/失效、RDMA pull 后 view 可见、`free_blocks`/sleep/wake 后不读旧 view。 |
| NEW-BR-WRAPPER | 2.4.1 - 2.4.4, 2.5.1 - 2.5.6 | `ms_vllm` | `tests/bridge/test_ms_bridge_wrapper.py` | 验证 MSBridgeWrapper.__call__ 完整编排、compute_logits 独立路径、finally 恢复保证、BidirectionalSync 双向同步、sleep/wake 和 OOM 恢复。 |
| NEW-DIST-GROUP | 2.6 | `ms_omni_npu` + `ms_vllm` | `tests/distributed/test_ms_comm_groups.py` | 从 PT ProcessGroup 创建 MS group，验证 world/tp/pp/dp/ep/local/layer group rank list、rank/world_size、proxy all_reduce/gather/scatter。 |
| NEW-E2E-BRIDGE | 2.9.1 - 2.9.4 | `ms_vllm` | `tests/e2e/test_pangu_v2_bridge_e2e.py` | 单卡/禁用 bridge 回退/初始化失败回退 E2E。 |
| NEW-E2E-PD-KV-MS | 2.9.7 | `ms_vllm` | `tests/e2e/test_pangu_v2_pd_kv_ms.py` | PD 分离下 MS KV cache view 生命周期。 |
| NEW-SAFETY-GATE | 2.9.8 | 全栈 | `tests/e2e/test_unsupported_list.py` | 采集 unsupported/skip/xfail 清单，证据模板。 |
| NEW-ENGINE-MS-REGRESSION | 2.8.1 - 2.8.18 | `ms_vllm` | `tests/engine/test_engine_regression.py` | 引擎层 ms_vllm 回归入口，不逐个搬运 vllm/tests 全量。 |

### 新增测试设计抽象

```python
"""
usage: 读取 tests/models/pangu_v2/test_weight_loading.py

构造最小 PanguV2Config，依次验证 stacked/expert/kv_b_proj 映射和 load_weights 对齐。
"""
def test_stacked_params_mapping(self):
    ...
def test_expert_params_mapping(self):
    ...
def test_kv_b_proj_decomposition(self):
    ...
def test_weights_aligned_with_pt(self):
    ...
def test_config_mapping(self):
    ...
def test_fractal_nz_fallback(self):
    ...

---
usage: 读取 tests/custom_ops/test_pangu_v2_ops.py

按 3.3.1 - 3.3.8 分组，每组一个测试类；不依赖模型，只构造算子级输入。
"""
class TestAttentionFusedSink:
    def test_prefill_output_aligned(self):
        """3.3.1: fused/sink/pioneer attention；校验 prefill/decode 输出和 metadata。"""
    def test_decode_output_aligned(self):
        ...

class TestKVCacheScatterUpdate:
    def test_slot_mapping_write(self):
        """3.3.2: PA KV cache scatter/update；校验 slot/block 写入、重复 index、空更新。"""

class TestKvRmsnormRopeCache:
    def test_k_nope_k_pe_cache_write(self):
        """3.3.3: KV RMSNorm + RoPE + cache 写入；优先 bf16 非量化路径。"""

class TestLightningSparseAttention:
    def test_output_aligned_when_enabled(self):
        """3.3.4: lightning/sparse attention；未启用配置时记录 skip 原因。"""

class TestTier2NormRopeSwiGLU:
    def test_rms_norm(self):
        """3.3.5: RMSNorm/add RMSNorm/RoPE/SwiGLU 基础组件数值对齐。"""
    def test_swiglu(self):
        ...

class TestMoELocalRouting:
    def test_gating_top_k(self):
        """3.3.6: gating/init routing/grouped matmul/finalize routing 顺序和数值。"""
    def test_init_routing(self):
        ...
    def test_grouped_matmul(self):
        ...

class TestMoEDistribute:
    def test_dispatch_combine(self):
        """3.3.7: distribute dispatch/combine；单卡用 fake group，多卡用 HCCL 实机。"""

class TestAllToAllReRouting:
    def test_all_to_all_single(self):
        """3.3.8: all_to_all_single/re-routing；MS 等价缺失时 xfail 并记录 EP/MoE 影响。"""

@pytest.mark.xfail(reason="quant/custom dtype/MHC/MOME not in bf16 release gate")
class TestQuantMhcMome:
    def test_placeholder(self):
        """3.3.9: 量化、自定义 dtype、MHC/MOME 只做状态和替代路径记录。"""
```

---

## 附录 B: 迁移优先级路线图

### 阶段目标

| 阶段 | 内容 | 预计周期 | 验收标准 | 回退条件 |
|---|---|---|---|---|
| P0 | 基础设施 + 桥接 + 核心 Attention 算子 + PanguV2 pynative | 8-10 周 | 单卡 cosine sim > 0.999 | 不传 `ms_hybrid_models` 配置即回退 PT |
| P1 | FlashCommLinear + TP > 1 | 3-4 周 | 分布式正确性，与单卡 PT golden 对齐 | TP 降为 1 |
| P2 | MoE 支持 | 4-5 周 | PanguV2MoE 端到端推理正确 | 关掉 MS 模型走 PT |
| P3 | MLA/DSA 简化版 + PD 分离 | 5-6 周 | PanguV2 可推理，延迟不高于 PT 1.2x | MLA/DSA 降级 |
| P4 | 图编译 ms.jit() | 待定 | throughput 达 PT 80%+ | 回退 pynative |

### 各阶段 Owner 投入

| 阶段 | Owner 1（混跑方案） | Owner 2（MS API平替） | Owner 3（自定义算子包） |
|---|---|---|---|
| P0 | Bridge 基础设施 + Engine 回归 | PanguV2 模型复刻 | 核心算子（4.1~4.3） |
| P1 | 分布式 swap + Comm Group | — | 通信组创建 |
| P2 | all_reduce proxy | MoE 模块 | MoE 算子（4.6~4.8） |
| P3 | PD 分离 bridge | MLA 优化 | — |
| P4 | 图编译适配 | jit 适配 | 算子 jit 支持 |

### 并行度说明

三条 workstream 可以并行：

- **Workstream A（基础设施+桥接）— Owner 1**：不依赖自定义算子，第一时间启动。DLPack 和 BidirectionalSync 可以并行（2d + 3d），HCCL 复用依赖 MS 分布式调度器就绪。
- **Workstream B（自定义算子）— Owner 3**：`npu_fused_infer_attention_score` 是最长杆，和 A 同时启动。
- **Workstream C（模型复刻）— Owner 2**：依赖 B 的产出，但 Embedding/LM Head 可以在核心算子完成后立即开始。

**关键路径**：核心 Attention 算子（P0）→ 模型复刻（P0）→ Bridge E2E（P0）。

**瓶颈**：
- `all_to_all_single` MS 等价缺——MoE 被卡住，需要提前和 MS 团队沟通
- HCCL 句柄复用需要实机验证
- ACL C API Event 双 runtime 行为不确定

---

## 附录 C: 进度统计与覆盖分析

### 按 Owner 统计

| Owner | 总数 | 已通过 | 进度 |
|---|---|---|---|
| Owner 1 — 混跑方案 | 67 | 0 | 0% |
| Owner 2 — MS API平替 | 30 | 0 | 0% |
| Owner 3 — 自定义算子包 | 9 | 0 | 0% |
| **总计** | **106** | **0** | **0%** |

### 按测试层级统计

| 层级 | 维度 | Checkbox | 描述 | 数量 |
|---|---|---|---|---|
| Level 1 | MS 模型 | ⬜ 3.1.x - 3.4.x | PanguV2 纯 MS 模型复刻 + Embedding/LM Head | 20 |
| Level 1+2 | MS 模型 + Bridge | ⬜ 3.5.x | 权重加载桥接 | 6 |
| Level 2a | Custom Ops | ⬜ 4.1 - 4.6 | P0 自定义算子 / Ascend kernel 等价 | 6 |
| Level 2a | Custom Ops | ⬜ 4.7 - 4.8 | MoE dispatch/combine + all_to_all/re-routing | 2 |
| Level 2a | Custom Ops | ⬜ 4.9 | 量化算子占位，默认 unsupported/xfail | 1 |
| Level 2b | Bridge | ⬜ 2.1 - 2.5 | DLPack / forward_context / KV adapter / MSBridgeWrapper / sync | 28 |
| Level 2 | Comm Group | ⬜ 2.6 | HCCL 句柄复用 + MS 通信组 | 8 |
| Level 2b | KV cache property 代理 | ⬜ 2.3 | MSAttentionAdapter + view + sleep/wake | 5 |
| Level 2+3 | 分布式并行 | ⬜ 3.6.x + 2.7.x | TP>1/EP/PP + HCCL + all-to-all | 10 |
| Level 3 | Engine | ⬜ 2.8.x | Scheduler / KV Cache / Engine Core / API | 18 |
| Integration 1 | 模型+桥接 E2E | ⬜ 2.9.1 - 2.9.4 | 单卡 bridge E2E、回退 | 4 |
| Integration 2 | 全栈 E2E | ⬜ 2.9.5 - 2.9.8 | TP>1/PD/API/安全 | 4 |

### 测试层级说明

```
Level 1: ms_omni_models（纯 MS 模型 forward 数学正确性）— Owner 2
  ↓ 独立可测，仅需 MS 环境 + PT reference
Level 2a: ms_omni_npu 组件 — Owner 2（API 封装）+ Owner 3（自定义算子验证）
  ↓ 独立可测，验证 MS API 封装和算子正确性
Level 2b: ms_vllm Bridge（DLPack / MSBridgeWrapper / forward_context / KV adapter）— Owner 1（混跑）
  ↓ 独立可测，验证桥接原语和作用域恢复
Level 3: ms_vllm 引擎（Scheduler / KV Cache / Engine Core）— Owner 1（混跑）
  ↓ 有 vLLM 现成测试可参考
Integration 1: ms_omni_models → ms_vllm → ms_omni_npu（模型+桥接+组件集成 E2E forward）
  ↓ 走 PT 管线，验证 MSBridgeWrapper 完整编排 — Owner 1（混跑）主导
Integration 2: 全栈集成（LLM 推理链路端到端）
  ↓ 最终验收 — Owner 1（混跑）主导
```

---

## 附录 D: 验收证据与失败记录模板

### 失败记录模板

每次测试运行时记录以下信息：

```yaml
测试时间: YYYY-MM-DD HH:mm
硬件信息:
  机器型号: <型号>
  NPU 数量: <数量>
  CANN 版本: <版本>
软件信息:
  ms_custom_ops commit: <git hash>
  ms_omni_models commit: <git hash>
  ms_omni_npu commit: <git hash>
  ms_vllm commit: <git hash>
  MindSpore 版本: <版本>
  启动命令: <完整命令>
运行结果:
  pass: <计数>
  fail: <计数>
  skip: <计数>
  xfail: <计数>
失败归因:
  - #<checkbox>: <失败原因> (<责任人>)
```

### 验收标准

| 维度 | 方法 | 验收 |
|---|---|---|
| 数值正确性 | 同输入 PT/MS 逐 token 对比 | cosine sim > 0.999, max abs diff < 1e-3 |
| 分布式 | TP>1 allreduce 对齐 | 与单卡 PT golden 对比 |
| 长序列 | KV cache 跨 block | 2048/4096/8192 token |
| 稳定性 | 1000+ step | 无内存泄漏、无精度漂移 |
| PD 分离 | prefill→decode 全流程 | RDMA 后 decode 输出与 PT 一致 |
| 性能 | throughput/latency 对比 | pynative 不低于 PT 60% |

---

## 附录 E: 使用说明

### 谁该读这份文档

- **Owner 1（混跑方案）**：看 Section 2（Bridge、Comm Group、HCCL、Engine、Integration）和 Section 5 交叉引用。
- **Owner 2（MS API平替）**：看 Section 3（模型复刻、API 封装）和 Section 5 交叉引用。
- **Owner 3（自定义算子包）**：看 Section 4（自定义算子验证）和 Section 5 交叉引用。

### 谁写这些测试

- **Level 1（ms_omni_models）**：Owner 2 在纯 MS 环境下写，只依赖 MS + PT reference。
- **Level 2a（ms_omni_npu）**：Owner 3 写，依赖 MS Ascend 环境。
- **Level 2b（ms_vllm Bridge）**：Owner 1 写，依赖 PT + MS 双框架环境。
- **Level 3（ms_vllm Engine）**：Owner 1 写，依赖 vLLM 全栈。
- **Integration（全栈）**：Owner 1 主导，Owner 2 和 Owner 3 配合。

### 新版 checkbox 编号映射（原编号 → 新编号）

| 原编号 | 新编号 | 所属 Owner |
|---|---|---|
| 1.1.1 - 1.1.10 | 3.1.1 - 3.1.10 | Owner 2 |
| 1.2.1 - 1.2.6 | 3.2.1 - 3.2.6 | Owner 2 |
| 1.3.1 - 1.3.2 | 3.3.1 - 3.3.2 | Owner 2 |
| 1.4.1 - 1.4.2 | 3.4.1 - 3.4.2 | Owner 2 |
| 1.5.1 - 1.5.6 | 3.5.1 - 3.5.6 | Owner 2 |
| 2.1.1 - 2.1.8 | 2.1.1 - 2.1.8 | Owner 1 |
| 2.2.1 - 2.2.5 | 2.2.1 - 2.2.5 | Owner 1 |
| 2.3.1 - 2.3.5 | 2.3.1 - 2.3.5 | Owner 1 |
| 2.4.1 - 2.4.4 | 2.4.1 - 2.4.4 | Owner 1 |
| 2.5.1 - 2.5.6 | 2.5.1 - 2.5.6 | Owner 1 |
| 3.1.1 - 3.1.7 | 2.6.1 - 2.6.7 | Owner 1 |
| 3.2.1 - 3.2.6 | 2.7.1 - 2.7.6 | Owner 1 |
| 3.2.7 - 3.2.10 | 3.6.1 - 3.6.4 | Owner 2 |
| 3.3.1 - 3.3.9 | 4.1 - 4.9 | Owner 3 |
| 4.1 - 4.18 | 2.8.1 - 2.8.18 | Owner 1 |
| 5.1 - 5.8 | 2.9.1 - 2.9.8 | Owner 1 |
