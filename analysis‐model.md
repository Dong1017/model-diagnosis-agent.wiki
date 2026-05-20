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

===

# TEMU (CombinationTest) 复用分析

> 用途：评估 TEMU 的三个核心能力在 PanguV2 迁移测试中的复用价值

---

## 1. 插桩采集 — 自动收集算子输入输出

### 核心机制

入口是一个 `dispatch()` 工厂函数，根据配置选择 `ApiDispatcher` 或 `ModuleDispatch`：

```python
_dispatch_mapping = {
    InstrumentType.MODULE: ModuleDispatch,
    InstrumentType.API: ApiDispatcher
}
_d = _dispatch_mapping.get(run_config.type)()
_d.dispatch()
```

**ApiDispatcher** 的工作流程：
1. 从 YAML 配置文件读取目标 API 列表（如 `torch.nn.functional.linear`）
2. 通过 `get_module(api_name)` 获取原始函数对象
3. 用装饰器模式替换原始函数，使其在执行前后自动采集输入输出

核心装饰逻辑（`Simulate.decorate_function`）：

```python
def decorate_function(self, func):
    self.case_type = CaseType.FUNC
    @wraps(func)
    def temu_wrapper(*args, **kwargs):
        try:
            middle_forward = self.pre_handler(args, kwargs)
        except ValueError:
            output = func(*args, **kwargs)
        else:
            output = func(*args, **kwargs)
            self.handler_output(output, middle_forward, CaseType.FUNC.value)
        return output
    if not callable(func):
        return func
    return temu_wrapper
```

**`pre_handler`** 负责序列化参数：

```python
def pre_handler(self, func_args, func_kwargs):
    if not self.check(*func_args, **func_kwargs):
        raise ValueError("No collection is required.")
    _forward_param = self.persistence.build_param_data(func_args, func_kwargs)
    _args_need, _kwargs_need = get_requires_grad(*func_args, **func_kwargs)
    res = MiddleForwardData(
        call_param=_forward_param,
        needs_input_grad=FuncParamData(args=_args_need, kwargs=_kwargs_need)
    )
    return res
```

序列化通过 `ParamHandler.dump` 完成，支持 `torch.Tensor`、tuple、dict、list 等复杂类型的递归序列化。

**`handler_output`** 负责序列化输出并写入 pickle 文件：

```python
def handler_output(self, output, middle_forward, instance_id=""):
    target = SimulateHook.get_grad_fn(output)
    _simulate_data = SimulateApiData(name=self.api_name, object_type=self.case_type.value)
    if target is not None and run_config.instrument_backward:
        _middle_forward_hash = InstrumentData.save_forward_param(instance_id, middle_forward)
        _persistence = self.persistence(self.api_name, instance_id, _middle_forward_hash, _simulate_data)
        SimulateHook.grad_fn_register_hook(target, _persistence)
    else:
        _simulate_data.call_param = middle_forward.call_param
        _simulate_data.init_param = InstrumentData.get_init_param(instance_id, FuncParamData())
        self.persistence(self.api_name).dump(_simulate_data)
```

如果是训练模式（`instrument_backward=True`），还会通过 `register_hook` 注册 backward hook 采集梯度信息：

```python
@staticmethod
def grad_fn_register_hook(grad_fn, persistence=None):
    grad_fn.register_hook(partial(SimulateHook.node_backward_hook, persistence=persistence))

@staticmethod
def node_backward_hook(_, grad_outputs, persistence=None):
    if not persistence:
        return
    persistence.handler_backward(grad_outputs)
```

**Persistence 类** 负责将采集的数据写入文件：

```python
class Persistence:
    serialize_param = ParamHandler.dump

    def __init__(self, name, module_id="", middle_forward_hash="",
                 simulate_data=None, output=None, counter=None):
        self.api_name = name
        self.simulate_data = simulate_data if simulate_data else SimulateApiData()
        self.output = output
        self.counter = counter

    @classmethod
    def build_param_data(cls, func_args, func_kwargs):
        return FuncParamData(args=cls.serialize_param(func_args),
                             kwargs=cls.serialize_param(func_kwargs))

    def dump(self, api_data):
        api_count[self.api_name] += 1
        write_fn(self.api_name, asdict(api_data), None, None)
```

数据输出路径格式：

```
{output_dir}/{step}/{api_name}/{counter % file_num}_{pid}.p
```

每个 pickle 文件包含 `SimulateApiData` 的 `asdict()` 结果，结构如下所示（`SimulateApiData` 的定义）：

```python
@dataclass
class SimulateApiData:
    name: str
    object_type: str
    call_param: FuncParamData       # 输入参数
    init_param: FuncParamData       # 初始化参数（class 类型时）
    grads: GradParamsData           # 梯度信息（backward 时）
```

**ModuleDispatch**（Module 级别）通过 `__init_subclass__` 自动为所有 `nn.Module` 子类注册 hook，采集 `__init__` 参数和 `forward` 输入输出：

```python
class ModuleSimulate:
    init_handler = (ModuleInit, ConfigInit, ModelLinkPatchInit, InstrumentCopy)

    @classmethod
    def register_hook(cls):
        if cls.sub_class_flag:
            for _d in cls.init_handler:
                try:
                    _d().run()
                except Exception as e:
                    logger.error("decorate failed. error: {}", e)
            cls.sub_class_flag = False
        InstrumentData.instrument_enable = True
```

**Step 采样控制**：支持按 step 粒度控制插桩开关（通过 `sample_step` 和 `sample_interval_step` 配置），避免每个 iteration 都采集。**黑名单机制**：通过 YAML 配置文件支持按 API 名过滤，避免采集不需要的算子。

### 对你的迁移场景的复用价值

| 场景 | 是否可行 | 说明 |
|---|---|---|
| 在 PT 基线模型上采集每层输入输出 | **完全可行** | Monkey patch 机制直接工作，配置目标 API YAML 即可 |
| 采集 custom NPU op 的输入输出 | **可行** | 只要 API 名正确，可以 patch `torch_npu.npu_fusion_attention` 等 |
| 采集 bridge/engine 层的调用数据 | **部分可行** | 需要 patch `torch.cuda.Stream`、`dist.all_reduce` 等，但 stream 对象序列化可能有问题 |
| 用于 MS 模型精度比对 | **需改造** | 工具目前只支持 torch API，MS 的 `ms.mint.*` 无法 patch |

**关键限制**：
- 工具面向 PyTorch 生态，只 patch torch API。MS 模型调用的是 `ms.mint.nn.functional.*`，不在 patch 范围内
- `ParamHandler.dump` 的序列化能力有限，某些自定义类型（如 `torch.npu.Stream`）可能无法序列化
- 文件系统输出格式固定（`{step}/{api_name}/{counter}.p`），调整需要改 `write_fn`

### 复用建议

直接复用**插桩核心**（`Simulate` / `Persistence` / `write_fn` 等）用于 PT 基线模型数据采集场景：
1. 在 PT 模型推理时插桩 → dump 每层 tensor 输入输出 → 作为 MS 算子精度比对的 golden 数据
2. 不需要整个 TEMU 框架，只抽取关键的装饰器和序列化逻辑即可

---

## 2. 自动生成测试用例

### 核心机制

**数据转换**：将 pickle 原始采集数据转为结构化格式：

```python
class ConvertData:
    def __init__(self, api_name, api_type, file_path, file_data):
        self.api_name = api_name
        self.api_type = api_type
        self.file_path = file_path
        self.file_data = file_data

    def api_convert(self):
        if not self.file_data or not isinstance(self.file_data, dict):
            raise ValueError("Unexpected data format")
        transform_data: TransformData = TransformData(self.file_data, self.file_path)
        return LoadApiResult(*transform_data.transform())
```

**SignatureHandle** 对 API 参数进行"签名"（哈希），识别相同的参数组合模式。**StatisticalAnalysis** 对每个 API 在不同参数组合下的调用频次、输入输出维度分布进行统计。输出 CSV 和 Excel 摘要文件。

**GPU Server** 提供基于 FastAPI 的 RESTful 在线服务，接收上传的数据文件，在 GPU 上运行 API 并比对：

```python
@app.post(f"/api_run_compare")
async def run_api_compare(...):
    ...

@app.post(f"/api_result")
async def api_result(...):
    ...

@app.post(f"/module_layers")
async def module_layers(...):
    ...

@app.post(f"/case_run_fuzz")
async def run_case_fuzz(...):
    ...
```

GPU Server 内部调用 `load_and_run_api` 完成"加载数据 → 在 GPU 执行 → 比对"的完整链路：

```python
def load_and_run_api(api_name, input_file, npu_file, test_mode):
    data = utils.load_file(input_file)           # 加载 pickle 输入数据
    npu_output = utils.load_file(npu_file)        # 加载 NPU 输出数据
    rc = run_case(api_name, data, run_config.device)
    res = rc.run_on_device()                      # 在 GPU 上运行 API
    compare_data = CompareData(npu_output, res)    # 构造比对数据
    sc = SingleCompare(get_precision_standard_cls(api_name))
    compare_res = sc.compare_tensor_seq(compare_data)
    result["result"] = "pass" if compare_res else "failed"
    return result
```

### 对你的迁移场景的复用价值

| 场景 | 是否可行 | 说明 |
|---|---|---|
| 基于插桩数据自动生成单 API 测试 | **可行** | 已有完整链路：pickle → 分析 → CSV → 测试用例 |
| 自动生成 MS API 测试用例 | **不可直接复用** | 生成的测试用例是 torch API 粒度的，不是 MS API |
| 子图逐层比对 | **不可直接复用** | `module_layers` 端点也是 torch 模型专用 |

### 复用建议

**暂时不推荐复用**，原因：
1. 测试用例生成链路绑定 torch API，生成的用例是针对 `torch.nn.functional.linear` 等 torch 算子
2. 你的场景需要的是 MS 算子测试（`ms.mint.nn.functional.linear`），参数映射关系不匹配
3. GPU Server 依赖 FastAPI + GPU 环境，引入额外运维成本

替代方案：自行编写测试代码，使用第 1 部分采集的 PT golden 数据，手动调用 MS 对应 API 做比对。

---

## 3. 精度比对 — NPU vs GPU vs CPU

### 核心机制

比对体系采用策略模式 + 工厂模式：

```python
PRECISION_STANDARDS_CLS = {
    "SINGLE_BENCHMARK_PRECISION_COMPARE": SingleBenchmark,
    "DOUBLE_BENCHMARK_PRECISION_COMPARE": DoubleBenchmark,
    "ABSOLUTE_THRESH_PRECISION_COMPARE": AbsoluteThresh,
    "MODULE_SINGLE_BENCHMARK_PRECISION_COMPARE": ModuleBenchmark,
}

def get_precision_standard_cls(api_name=None):
    standard_name = run_config.precision_standard.value
    for k, v in APIS_STAND.items():
        if api_name and api_name in v:
            standard_name = k
            break
    compare_cls = get_precision_comparator(standard_name)
    return compare_cls or PRECISION_STANDARDS_CLS.get(standard_name, SingleBenchmark)
```

**SingleBenchmark**（单标杆比对 — 最核心的类）的工作流程：

```python
class SingleBenchmark(BaseCompare):
    def compare_tensor(self) -> bool:
        self.golden = self.golden.cpu().to(torch.float64)
        self.actual = self.actual.cpu().to(torch.float64)
        golden_finite_mask = torch.isfinite(self.golden)
        actual_finite_mask = torch.isfinite(self.actual)
        self.all_finite_mask = torch.logical_and(golden_finite_mask, actual_finite_mask)
        self.inf_or_nan_mask = torch.logical_not(self.all_finite_mask)
        self._cal_compare_metrics()

        max_absolute_error = torch.max(self.absolute_error)
        if max_absolute_error > self.precision_thd.small_value_atol:
            self.display_error_info(...)
            return False
        max_relative_error = torch.max(self.relative_error)
        if max_relative_error > self.precision_thd.rtol:
            self.display_error_info(...)
            return False
        if self.eb > self.precision_thd.eb:
            return False
        return True
```

误差计算的核心算法：

```python
def _cal_compare_metrics(self):
    ae = torch.subtract(self.actual, self.golden)
    abs_ae = torch.abs(ae)
    abs_golden = torch.abs(self.golden)

    # 小值（golden 接近 0）使用绝对误差
    small_value_mask = torch.less(abs_golden, self.precision_thd.small_value)
    small_finite_mask = torch.logical_and(small_value_mask, self.all_finite_mask)
    self.absolute_error = torch.where(small_finite_mask, abs_ae, torch.zeros_like(self.actual))

    # 正常值使用相对误差
    abs_golden_with_eps = abs_golden + torch.finfo(self.golden.dtype).eps
    re = torch.div(abs_ae, abs_golden_with_eps)
    normal_finite_mask = torch.logical_or(small_value_mask, self.inf_or_nan_mask)
    self.relative_error = torch.where(normal_finite_mask, torch.zeros_like(self.actual), re)

    # EB（Error Balance）：误差均衡性
    self.eb = self.stat_eb_info(self.actual[self.all_finite_mask], self.golden[self.all_finite_mask])
```

**Precision V2** 提供更细致的二元比对：

```python
class BinaryComparator(BaseComparator):
    def comparator_handle(self) -> PrecisionResult:
        golden_data = self.golden_data
        npu_data = self.npu_data
        result = self.precision_result

        # 检查 inf/nan
        finite_mask, err_msg = self.check_inf_nan()
        if result.inf_nan_err_cnt != 0:
            result.err_msg += f"{err_msg}\n"

        # 逐元素检查 finite value 误差
        finite_err_mask = (npu_data != golden_data) & finite_mask
        finite_err_cnt = torch.sum(finite_err_mask)
        if finite_err_cnt != 0:
            err_detail = get_err_detail(finite_err_mask, npu_data, golden_data)
            result.err_msg += f"finite value error, err_cnt: {finite_err_cnt}\n{err_detail}\n"

        result.total_err_cnt = finite_err_cnt + result.inf_nan_err_cnt
        result.pass_ratio = cal_ratio(result.total_cnt - result.total_err_cnt, result.total_cnt)
        return result
```

比对策略支持三种类型：

- **SingleCompare** — 单标杆比对，递归处理 dict、list、float、other 等不同类型：

```python
class SingleCompare(BaseCompareUtil):
    def compare_tensor_seq(self, compare_data):
        if isinstance(compare_data.golden, Tensor):
            return self.data_compare_tensor(compare_data)
        if isinstance(compare_data.golden, dict):
            return self.compare_dict_seq(compare_data)
        if isinstance(compare_data.golden, (tuple, list)):
            return self.compare_list_seq(compare_data)
        if isinstance(compare_data.golden, float):
            return self.compare_float_seq(compare_data)  # math.isclose
        return self.compare_other_seq(compare_data)       # __dict__ 递归
```

- **DoubleCompare** — 双标杆比对（NPU vs GPU vs CPU），三路同时比较
- **ModuleCompare** — Module 级别比对，支持逐层 threshold

误差可视化工具：

```python
def distribution_decorator(func):
    @wraps(func)
    def wrapper(self, compare_data):
        dtype = compare_data.actual.dtype
        result = func(self, compare_data)
        if not (run_config.cal_error_feature or run_config.draw_histogram):
            return result
        if isinstance(compare_data.actual, torch.Tensor) and torch.is_floating_point(compare_data.actual):
            ErrorDistribution(dtype).handle(compare_data, result)
        return result
    return wrapper
```

`ErrorDistribution` 支持：计算误差分布特征、绘制误差直方图、计算误差统计特征（均值、方差、最大值等）。

### 对你的迁移场景的复用价值

| 场景 | 是否可行 | 说明 |
|---|---|---|
| PT tensor vs MS tensor 逐元素比对 | **完全可行** | `SingleBenchmark` 只需传入两个 tensor，不依赖 torch API 名称 |
| NPU vs GPU 跨平台精度比对 | **完全可行** | `DoubleCompare` 支持三标杆 |
| 自定义 threshold 配置 | **完全可行** | 支持按 dtype 配置 atol/rtol/eb 阈值 |
| 误差分布分析 | **完全可行** | `ErrorDistribution` 独立于 torch 生态，可直接复用 |
| 子图逐层比对（Module 级别） | **部分可行** | `ModuleBenchmark` 逻辑可参考，但 module 结构不同 |

### 复用建议

**强烈推荐复用精度比对模块**，这是三个能力中复用价值最高的：

1. **`SingleBenchmark`** 可以直接用于 PT golden vs MS actual 的精度比对
   - 各算子的输出 tensor 可以在 PT 和 MS 之间做逐元素对比
   - 支持按 dtype 设置不同阈值（fp16/bf16/fp32 精度要求不同）

2. **`BinaryComparator`**（precision_v2）提供更细致的错误统计
   - 区分 inf/nan 错误和 finite value 误差
   - 输出 pass_ratio 和错误明细

3. **`ErrorDistribution`** 可用于量化精度差距
   - 绘制误差分布直方图
   - 计算误差统计特征，帮助判断是否需要调整阈值

4. **依赖极少**：核心代码只依赖 `torch`，不依赖 TEMU 的其他模块（插桩、分析、GPU Server 等），可以直接抽取核心比对类（`SingleBenchmark`、`BinaryComparator`、`ErrorDistribution`）到你的项目中使用。

---

## 总结

| 能力 | 复用价值 | 推荐程度 | 备注 |
|---|---|---|---|
| 1. 插桩采集 | 中 — PT 基线数据采集 | ⭐⭐⭐ | 装饰器模式代码可直接复用，MS 模型需改造 |
| 2. 自动生成测试用例 | 低 — 绑定 torch 生态 | ⭐ | 不建议直接复用，参考设计理念即可 |
| 3. 精度比对 | 高 — MS vs PT 精度验证 | ⭐⭐⭐⭐⭐ | 核心代码可独立抽取，依赖最小，价值最大 |

