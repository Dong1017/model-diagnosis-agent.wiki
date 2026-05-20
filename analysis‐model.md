# openPangu v2 MoE 505B 推理分析

## 配置情况

配置一（低时延版本）：
omni_models/models/pangu_v2/start_server/pd_disaggregation/omni_infer_server_template_performance1P1D.yml
  workspace/omniinfer/tools/scripts/pd_run_pangu_ultra_moe.sh
  export VLLM_PLUGINS="omni-npu,omni_pangu_models,omni_npu_patches"
  export OMNI_NPU_PATCHES_DIR="pangu_v2_hybrid, pangu_v2_moe"
  export OMNI_NPU_VLLM_PATCHES="ALL"
  export VLLM_ALL2ALL_BACKEND="naive"
  ...

<!-- 
配置二（RL版本，基于v1模型）：
tools/scripts/openpangu_v2/openpangu_v2_505B/openpangu_v2_505B_a3_server_template_xp1d.yml, 
  workspace/omniinfer/tools/scripts/pd_run_pangu_ultra_moe.sh
  export VLLM_PLUGINS="omni-npu,omni_npu_patches,omni_custom_models"
  export OMNI_NPU_PATCHES_DIR="pangu_v2_hybrid"
  export OMNI_NPU_VLLM_PATCHES="ALL"
  ...

配置三（极低时延版本）：
  还没确定是否开源，代码未取得
-->

---

## 505B 模型分析 (基于配置一)

1. 依赖库：
   - vllm
   - omni-infer   (服务化调度)
   - omni-npu     (作为plugin patch接入vllm，推理机制重写 以及 模型层定义，plugin分为多层registry: vllm_patches/v1.models等)
   - omni-models  (模型定义)
2. 最近同步的配置策略，配置一（低时延版本）：
  omni_models/models/pangu_v2/start_server/pd_disaggregation/omni_infer_server_template_performance1P1D.yml
    workspace/omniinfer/tools/scripts/pd_run_pangu_ultra_moe.sh
    export VLLM_PLUGINS="omni-npu,omni_pangu_models,omni_npu_patches"   -> 加载omni-npu、omni-models、omni-npu/vllm_patch;
    export OMNI_NPU_PATCHES_DIR="pangu_v2_hybrid, pangu_v2_moe"         -> 补充加载 omni_npu\vllm_patches\patches\models\pangu_v2_hybrid, omni_npu\vllm_patches\patches\models\pangu_v2_moe
    export OMNI_NPU_VLLM_PATCHES="ALL"                                  -> 补充加载 omni_npu\vllm_patches\patches\common
    export VLLM_ALL2ALL_BACKEND="naive"
3. 并行
   - **TP 使用 vllm tp layers实现**
     - MergedColumnParallelLinear
     - ColumnParallelLinear
     - ReplicatedLinear
     - RowParallelLinear
   - **EP 使用 vllm SharedFusedMoE/FuseMoE 实现，重写use_overlapped条件，并行逻辑也定义在这**
     - dispatch/combine -> all_gatherv/reduce_scatterv     -> `torch.distributed.[all_reduce, all_gather_into_tensor, reduce_scatter_tensor, broadcast, gather, all_to_all, send, recv]`
     - overlap
   - **EPLB 负载均衡，当前看是基于vllm eplb实现，当前配置未发现 omni-eplb 库的注册逻辑**
     - rebalace: `torch.distributed.[P2POp, ProcessGroup, all_gather, batch_isend_irecv, isend, irecv, barrier, broadcast_object_list]`
   - **PP/PCP/SP (配置中未见使用)**
4. Attention
   - OpenPanguMLAAttention
   - AggregateConv (MOME)
   - StaticSinkMultiHeadLatentAttentionWrapper -> StaticSinkMLAAttention
     - create_static_sink_attention_backend
     - torch_npu.npu_scatter_nd_update_
     - MLAAttention -> torch.ops.vllm.unified_mla_attention,
                       torch.ops.vllm.unified_mla_attention_with_output,
                       torch.ops.vllm.maybe_calc_kv_scales
     - NPUDSA -> torch.ops.custom.npu_sparse_flash_attention_enhance
     - NPUMLA -> torch_npu.npu_fused_infer_attention_score, 
                 torch.ops.npu.npu_fused_infer_attention_score,
                 torch.ops.custom.npu_fused_infer_attention_sink,
                 torch_npu.npu_attention_update,
                 torch_npu.npu_scatter_nd_update_ (for store_kv),
      - KVCache: SinkMLAAttentionSpec, ShareKVSlidingWindowSpec, DSAAttentionSpec
   - OpenPanguSinkAttention/OpenPanguEmbeddedAttention (当前配置看起来没用到)
   - KVCache: Indexer -> DeepseekV32IndexerCache -> torch.ops.vllm.sparse_attn_indexer
5. MoE
   - SharedFusedMoE -> FusedMoE
     - routing          -> torch.ops._moe_C.topk_softmax
     - compute          -> torch.ops.vllm.moe_forward, torch.ops.vllm.moe_forward_shared -> 
     - dispatch/combine -> do_naive_dispatch_combine
     - overlap          -> use_shared_experts_stream
     - eplb             -> eplb_map_to_physical_and_record, eplb_status, rebalace, policy -> torch.distributed.[P2POp, ProcessGroup, all_gather, batch_isend_irecv, isend, irecv, barrier, broadcast_object_list]
   - ipex (intel_extension_for_pytorch)
     - ipex.llm.functional.silu_and_mul
6. serving流程 (vllm)
  ```text
                +----------+      +------------+
  entrypoints   |    LLM   |      | API Server |
                +----------+      +------------+
                      |                  |
                      v                  v
                +-----------+      +------------------+
  engine        | LLM Engine| <--  | Async LLM Engine |
                +-----------+      +------------------+
                      |
                      |——————————————————|——————————————————|——————————————————|
                      v                  v                  v                  v
                +-----------+      +------------+      +------------+      +------------+
                | Model     |      | Scheduling |      | Input      |      | Output     |
                | Execution |      |            |      | Porcessing |      | Porcessing |
                +-----------+      +------------+      +------------+      +------------+
                      |
                      v
                +-----------+
  runner        | Executor  |
                +-----------+
                      |——————————————————|——————— ... ———————|
                      v                  v                   v
                +-----------+      +------------+      +----------+
                | Worker    |      | Worker     |      | Worker   |         -> omni-npu 中重写 `NPUWorker`
                | (rank0)   |      | (rank1)    |      | (rankN)  |
                +-----------+      +------------+      +----------+
                      |                  |                   |
                      v                  v                   v
                +-----------+      +------------+      +----------+
                | Model     |      | Model      |      | Model    |         -> omni-npu 中重写 `NPUModelRunner`
                | Runner    |      | Runner     |      | Runner   |
                +-----------+      +------------+      +----------+
                      |
                      v
                +-----------+
                | Model     |       ...
                +-----------+
                      |
                +-------------+
                | ModelLoader |
                +-------------+
  ```
