# 代码库遍历与意图分析

## 1. 仓库核心意图

该仓库当前更像是一个**Ascend 生态诊断知识库 + 文档同步工具仓库**，而不是传统可执行应用。

主要目标：

1. 聚合 CANN / ACL / ACLNN 的错误码与算子 API 文档，形成可检索本地知识库。
2. 通过 Skill 规范，沉淀面向故障定位的诊断流程（当前最完整的是 PTA 失败分析）。
3. 为后续构建多 Agent（协调、性能、精度、故障）诊断系统预留目录结构。

## 2. 关键组成与职责

### 2.1 文档抓取与索引工具（`tools/fetch_cann_docs/`）

- `fetch_cann_docs.py`：总入口，按顺序调用两个子工具抓取文档。 
- `get_acl_error_doc.py`：从 `runtime` 仓库拉取 `aclError.md`，写入 `docs/cann/`，并附加来源元数据（仓库、分支、commit、日期）。
- `get_aclnn_api_docs.py`：从多个 `ops-*` 仓库抓取 `aclnn*.md`，同步到 `docs/cann/aclnn_api_docs/`，并生成 `aclnn_api_index.md` 索引。

### 2.2 诊断知识资产（`docs/cann/`）

- `aclnn_api_index.md`：已经形成规模化索引（当前统计 995 个 API、886 个文档）。
- `aclError.md`：ACL 错误码、问题描述、排查建议。
- `aclnnApiError.md`：ACLNN 返回码说明。
- `aclnn_api_docs/`：大量按算子拆分的 API 文档。

### 2.3 Skill / Agent 结构（`skills/`、`agents/`）

- `skills/pta-failure-analyze/SKILL.md`：定义了较完整的 3 阶段故障分析流程（找相似问题 → 分层定位 → 经验沉淀），并给出命令和环境变量建议。
- 其他 skill 文件（ms/pta 的性能与精度方向）以及 `agents/*.md` 当前为空，说明整体框架已设计但内容尚未补齐。

## 3. 当前成熟度判断

### 已成熟

- CANN 文档抓取链路完整（拉取、增量更新、索引生成、清理临时目录）。
- ACL/ACLNN 参考文档体量充足，可作为诊断语料底座。
- 已有一套可执行的 PTA 故障分析方法论。

### 未成熟 / 空白

- 多个 skill 尚未落地（性能、精度、MindSpore 方向）。
- `agents/` 协作规则、路由策略、输入输出协议未定义。
- 缺少统一入口（CLI/API）把“文档 + skill + agent”串起来。
- 缺少自动化校验（例如索引一致性、死链检查、skill 结构校验）。

## 4. 建议的后续任务议题（按优先级）

### P0：把“资料仓”升级为“可运行诊断系统”

1. **定义统一诊断入口**：新增 CLI（如 `diagnose --framework pta --type failure --error ...`）。
2. **定义 Agent 协议**：coordinator 输入输出 schema、子 agent 调度策略、失败回退机制。
3. **把 `pta-failure-analyze` 结构化**：将 stage/step 规则转为可程序执行的规则模板。

### P1：补全能力短板

1. 填充 `pta-performance-analyze`、`pta-accuracy-analyze`。
2. 填充 `ms-failure/performance/accuracy` 三套 skill。
3. 建立“跨框架统一诊断词汇表”（错误类型、证据类型、修复建议模板）。

### P1：工程化与质量保障

1. 增加文档同步 CI：定时拉取 + 变更摘要 + 失败告警。
2. 增加索引质量检查：重复 API、缺失文档、链接有效性、来源仓一致性。
3. 增加技能质量检查：`SKILL.md` 必填字段、阶段完整性、引用文件存在性。

### P2：知识闭环与经验沉淀

1. 将真实案例回写到 `failure-showcase.md`（当前流程已定义，尚需制度化执行）。
2. 建立“问题—根因—修复”结构化数据，支持后续检索/统计。
3. 引入版本对比：不同 CANN 版本下错误码、算子行为差异的变化报告。

## 5. 未来演进：Skill 完善后如何抽取公共流程

当 `pta/ms × failure/performance/accuracy` 六类 skill 都完善后，建议从“每个 skill 自带流程”演进到“**公共工作流引擎 + 领域差异插件**”模式。

### 5.1 建议抽取的公共主流程

可沉淀一条统一主链路：

1. **问题归一化**：将用户输入标准化为统一字段（框架、任务类型、错误码、环境、日志）。
2. **证据收集**：按统一证据模型采集（平台信息、脚本配置、框架调用、底层 CANN/ACL 日志）。
3. **分层定位**：统一执行“平台 → 脚本 → 框架 → CANN”或其变体。
4. **修复生成**：输出固定模板（分析结论、根因、修复步骤、验证方法）。
5. **结果验证**：记录“是否解决、剩余现象、下一跳动作”。
6. **经验回写**：将有效案例写入案例库，形成闭环。

> 这样每个 skill 不再重复写流程控制，只需描述“本域特有规则”。

### 5.2 建议保留为插件差异的部分

- **规则插件**：错误码映射、算子约束、框架特定诊断规则。
- **证据插件**：不同框架/任务类型的额外采样项（如分布式、精度比对指标、性能 profiling 指标）。
- **建议插件**：针对 failure/performance/accuracy 的修复动作与优先级策略。

### 5.3 推荐目录演进（示意）

- `workflow/engine/`：状态机与阶段编排器。
- `workflow/schema/`：统一输入、证据、结论、案例的数据模型。
- `workflow/templates/`：统一输出模板（分析报告、修复建议、复盘卡片）。
- `plugins/pta/*`、`plugins/ms/*`：框架差异插件。
- `plugins/failure|perf|accuracy/*`：任务类型差异插件。

### 5.4 里程碑建议

1. **M1（统一 schema）**：先统一输入/输出和证据结构，不改 skill 内容。
2. **M2（流程抽象）**：将 3~6 个重复步骤抽到 engine，skill 改为配置化。
3. **M3（插件化）**：把框架差异和任务差异拆成插件，coordinator 负责组装。
4. **M4（可观测性）**：为每个阶段增加日志、耗时、命中规则统计，支持持续优化。

### 5.5 这样做的收益

- 减少重复维护：流程变更只改一处。
- 保证输出一致性：不同 skill 的报告风格、证据结构和验证闭环统一。
- 更利于规模化：后续新增框架/任务只需补插件，不必重写整套流程。

## 6. 风险与注意事项

1. 外部仓库依赖强：`gitcode` 可用性直接影响抓取成功率。
2. 文档规模大：长期维护需要增量策略、去重和性能优化。
3. 如果后续接入自动诊断，需要避免只做关键词匹配，应保留分层定位（平台→脚本→框架→CANN）的推理链。

## 7. 结论

该仓库已经具备“诊断知识底座 + 基础采集工具 + 单一方向方法论（PTA 故障）”，下一阶段最关键的是**产品化与编排层落地**：把空的 skills/agents 填实，并尽快抽取公共流程引擎，让 skill 以插件化方式演进，形成端到端诊断闭环。


### Per-Sample Gradient Threshold Issue
- failure_info: "per_sample_grad, batch_size threshold, aclnnIm2col, gradient accuracy, expanded_weights,(Conv1d|GroupNorm|LayerNorm)"
- observed_at: "call_for_per_sample_grads with batch_size>=32"
- failure_type: "cann"
- root_cause: "PyTorch's per-sample gradient computation (torch.nn.utils.call_for_per_sample_grads) uses THRESHOLD=32 in conv_utils.py to switch between group-based algorithm and unfold-based algorithm. When batch_size >= 32, unfold path triggers CANN's aclnnIm2col optimization which changes floating-point operation order compared to group-based algorithm, causing numerical differences between per-sample gradients and cumulative individual backward passes"
- solution: "Workaround: use batch_size < 32 for per-sample gradient tests on NPU, or increase tolerance (atol=1e-2, rtol=1e-3). Long-term: address CANN aclnnIm2col numerical precision in optimization path, or use group-based algorithm unconditionally for per-sample gradients"
- last_seen: "2026-03-11"
- occurrences: 1

### Test Framework CUDA Dependency
- failure_info: "TypeError: '>=' not supported between 'NoneType' and 'tuple', SM53OrLater, torch.cuda.get_device_capability"
- observed_at: "test_linalg.py:5731 (class TestLinalg test definition)"
- failure_type: "scripts"
- root_cause: "Test imports torch.testing._internal.common_cuda which contains CUDA-specific lazy evaluation (SM53OrLater = LazyVal(lambda: torch.cuda.is_available() and torch.cuda.get_device_capability() >= (5, 3))) that fails when running on NPU because get_device_capability() returns None"
- solution: "Skip common_cuda import for NPU tests, or add None check: torch.cuda.is_available() and torch.cuda.get_device_capability() is not None and ..."
- last_seen: "2026-03-12"
- occurrences: 1

### _convert_weight_to_int4pack Not Implemented for NPU
- failure_info: "Could not run 'aten::_convert_weight_to_int4pack' with arguments from 'CPU' backend, PrivateUse1 dispatcher not registered, int4 quantization, weight packing"
- observed_at: "test_linalg.py test__int4_mm, test_mps.py test__int4_mm"
- failure_type: "framework|cann"
- root_cause: "Two issues: (1) Framework: torch_npu doesn't register aten::_convert_weight_to_int4pack dispatcher entry, only provides torch_npu.npu_convert_weight_to_int4pack in separate namespace. (2) CANN: No ACLNN kernel for weight packing equivalent to CUDA's matrix_to_m16n8k16_Bint4_layout; packing is done on CPU via npu_convert_weight_to_int4pack. Also: Input format differs (CUDA: uint8[N,K] with pre-packed int4; NPU: int32[K,N] unpacked), value range differs (CUDA: unsigned [0,15]; NPU: signed [-8,7])"
- solution: "Short-term: Modify test to use NPU-specific flow with torch_npu.npu_convert_weight_to_int4pack and signed int4 quantization. Long-term: Add NPU dispatcher entry in native_functions.yaml and implement _convert_weight_to_int4pack_npu with format conversion"
- last_seen: "2026-03-12"
- occurrences: 1

### AMP Custom Fwd Deprecation Warning Not Implemented on NPU
- failure_info: "IndexError, list index out of range, custom_fwd deprecation warning, torch.cuda.amp.custom_fwd is deprecated"
- observed_at: "test_cuda.py:test_autocast_custom_deprecated_warning"
- failure_type: "scripts"
- root_cause: "Test checks for CUDA-specific deprecation warning from torch.cuda.amp.custom_fwd. When adapted to NPU via adapt_testcases_to_npu.py (which converts torch.cuda.amp → torch.npu.amp), the test uses torch_npu.npu.amp.custom_fwd which does NOT emit a deprecation warning, causing the warning list to be empty and w[0] to raise IndexError"
- solution: "Add test_cuda.py::TestCudaAutocast::test_autocast_custom_deprecated_warning to disabled tests list (.pytorch-disabled-tests.json) as it tests CUDA-specific behavior not applicable to NPU's amp implementation. NPU's custom_fwd in torch_npu/npu/amp/autocast_mode.py doesn't have deprecation mechanism for backward compatibility reasons"
- last_seen: "2026-03-12"
- occurrences: 1

### CUDA Low-Level Test Framework APIs Missing on NPU
- failure_info: "AttributeError, module 'torch._C' has no attribute '(_cuda_setStream|_cuda_setDevice|_cuda_sleep|_cuda_attach_out_of_memory_observer)', CudaNonDefaultStream, device_sleep, OOM observer"
- observed_at: "test_cuda.py::TestCudaMallocAsync::test_notifies_oom, test_cuda.py::TestCuda (various tests)"
- failure_type: "scripts|framework"
- root_cause: "PyTorch test framework uses torch._C._cuda_* low-level APIs (_cuda_setStream, _cuda_setDevice, _cuda_sleep, _cuda_attach_out_of_memory_observer, etc.) which don't exist on NPU. These are CUDA C++ extension APIs. NPU has equivalents (_npu_setStream, _npu_setDevice, _npu_attach_out_of_memory_observer) but _cuda_sleep has no CANN equivalent (no device-side sleep kernel like CUDA's cudaSleep). Tests using CudaNonDefaultStream, device_sleep() or OOM observer attach trigger these missing APIs."
- solution: "For script code: Change torch._C._cuda_attach_out_of_memory_observer(cb) to torch_npu._C._npu_attach_out_of_memory_observer(cb). For the case that the call chains of torch_npu and cuda are compatible and kernel is ready, the torch_npu framework may need revise. Otherwise, ask CANN team for kernel implementation help."
- note: "CANN lacks device-side sleep kernel equivalent to CUDA's cudaSleep(). This is a feature gap, not a CANN error/bug. The no-op is sufficient since _sleep is only used for RPC/profiling timing delays."
- last_seen: "2026-03-16"
- occurrences: 2

### functionalize_rng_ops CUDARngStateHelper Missing NPU Support
- failure_info: "IndexError, tuple index out of range, functionalize_rng_ops, CUDARngStateHelper, default_generators"
- observed_at: "test_functionalization_of_rng_ops.py::NegativeTest::test_on_cpu"
- failure_type: "framework"
- root_cause: "PyTorch's functorch/aot_autograd uses CUDARngStateHelper.get_torch_state_as_tuple() for RNG functionalization, which calls torch.cuda._get_rng_state_offset() that accesses torch.cuda.default_generators[idx]. On NPU (which uses CPU-only PyTorch build), the default_generators tuple is empty, causing IndexError."
- solution: "Added patch_cuda_rng_state_helper() to torch_npu/utils/_inductor.py that overwrites CUDARngStateHelper.get_torch_state_as_tuple() to use torch_npu.npu.initial_seed() and torch_npu.npu._get_rng_state_offset() instead of CUDA equivalents when NPU is available. Both torch._prims_common.CUDARngStateHelper and torch._prims.rng_prims.CUDARngStateHelper instances are patched."
- last_seen: "2026-03-17"
- occurrences: 1

## Searchable Keywords

- Memory: OOM, EL0004, 200000, 207018, memory exhausted, OOM observer, OutOfMemoryError, RuntimeError
- Hardware: 107010, FORCE STOP, device task abort, ECC, link error
- Distributed: HCCL, timeout, broadcast, all_reduce, 107020
- Framework: 107002, context empty, stream not in context, dispatcher not registered, PrivateUse1, low-level API, CUDA API, _cuda_*, _npu_*, functionalize_rng_ops, default_generators
- Test: device detection, device mismatch, index_fill, bfloat16, CUDA dependency, deprecation warning, CudaNonDefaultStream, device_sleep, OOM notifies_oom
- Operator: custom ops, not supported, fallback, expanded_weights, aclnnIm2col, GroupNorm, int4pack, weight quantization
- Environment: libhccl.so, libascendcl.so, ASCEND_OPP_PATH, CANN
- Accuracy: per_sample_grad, batch_threshold, numerical bias, gradient accuracy

## Adding New Failures

When analyzing a new failure:

1. Extract key information: error code, keywords, context
2. Identify failure type (platform/scripts/framework/cann)
3. Determine root cause through orientation analysis
4. Document solution (verified or proposed)
5. Update this file with YAML format above
6. Include approximate timestamp and occurrence count

### failure_info Guidelines

**Include:** error codes, error keywords, operators, operation patterns
**Exclude:** test/function names, file names, variable names, specific parameters