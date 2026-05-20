# omni-apis.xlsx 完整清单

> 总共 **458** 条 API 条目

---

## 需要适配 (NEEDS_ADAPTATION) (95 条)

| Row | Type | Torch API | Col I (自定义算子接入) | MindSpore API | MS API2 | 备注 |
|---|---|---|---|---|---|---|
| 2 | AMP/Mixed Precision | `torch.autocast` |  | - | mindspore.amp.auto_mixed_precision; | 非上下文管理器，按网络/训练流程做混合精度，语义不同 |
| 4 | Autograd/Grad Mode | `torch.inference_mode` |  | - | mindspore._no_grad | 近似禁用梯度；与 PyTorch inference_mode 语义不同 |
| 51 | Custom/Fused NPU Op | `torch_npu.npu_dtype_cast` | mindspore有 | - | mindspore.Tensor.to; mindspore.ops.cast | dtype 转换替代 |
| 100 | Data/Vision Transform | `torchvision.transforms.Normalize` |  | - | mindspore.dataset.vision.Normalize | 类式 dataset transform；参数范围、布局和执行设备配置需核对 |
| 101 | Data/Vision Transform | `torchvision.transforms.v2.functional.normalize` |  | - | mindspore.dataset.vision.Normalize | 类式 dataset transform，非 v2 functional；... |
| 102 | Data/Vision Transform | `torchvision.transforms.v2.functional.resize` |  | - | mindspore.dataset.vision.Resize | 类式 dataset transform，非 v2 functional；... |
| 110 | Distributed Communication | `torch.distributed.broadcast` |  | mindspore.mint.distributed.broadcast | - | ms缺参数 |
| 112 | Distributed Communication | `torch.distributed.gather` |  | mindspore.mint.distributed.gather | - | ms缺参数 |
| 116 | Distributed Communication | `torch.distributed.group.WORLD` |  | - | mindspore.communication.GlobalComm.WORLD_COMM_G... | 通信组常量替代 |
| 117 | Distributed Communication | `torch.distributed.init_process_group` |  | mindspore.mint.distributed.init_process_group | - | ms缺参数 |
| 119 | Distributed Communication | `torch.distributed.new_group` |  | mindspore.mint.distributed.new_group | - | ms缺参数 |
| 122 | Distributed Communication | `torch.distributed.ReduceOp.MAX` |  | - | mindspore.ops.ReduceOp.MAX | - |
| 123 | Distributed Communication | `torch.distributed.ReduceOp.SUM` |  | - | mindspore.ops.ReduceOp.SUM | - |
| 125 | DType/Tensor Creation | `torch.as_tensor` |  | - | mindspore.Tensor | 构造张量接口；PyTorch as_tensor 的共享内存/拷贝语义需按... |
| 128 | DType/Tensor Creation | `torch.device` |  | - | mindspore.set_device | 替代运行设备设置，不是 torch.device 对象 |
| 130 | DType/Tensor Creation | `torch.empty` |  | mindspore.mint.empty | - | ms缺参数 |
| 131 | DType/Tensor Creation | `torch.empty_like` |  | mindspore.mint.empty_like | - | ms缺参数 |
| 132 | DType/Tensor Creation | `torch.eye` |  | mindspore.mint.eye | - | ms缺参数 |
| 138 | DType/Tensor Creation | `torch.full` |  | mindspore.mint.full | - | ms缺参数 |
| 139 | DType/Tensor Creation | `torch.full_like` |  | mindspore.mint.full_like | - | ms缺参数 |
| 140 | DType/Tensor Creation | `torch.half` |  | - | mindspore.float16 | 接口名不同，作为替代方案 |
| 144 | DType/Tensor Creation | `torch.linspace` |  | mindspore.mint.linspace | - | ms缺参数 |
| 148 | DType/Tensor Creation | `torch.ones_like` |  | mindspore.mint.ones_like | - | ms缺参数 |
| 149 | DType/Tensor Creation | `torch.rand` |  | mindspore.mint.rand | - | ms缺参数 |
| 150 | DType/Tensor Creation | `torch.rand_like` |  | mindspore.mint.rand_like | - | ms缺参数 |
| 151 | DType/Tensor Creation | `torch.randint` |  | mindspore.mint.randint | - | ms缺参数 |
| 152 | DType/Tensor Creation | `torch.randn` |  | mindspore.mint.randn | - | ms缺参数 |
| 153 | DType/Tensor Creation | `torch.Size` |  | - | mindspore.Tensor.shape | MindSpore shape 通常返回 tuple，不是 torch.S... |
| 155 | DType/Tensor Creation | `torch.torch.empty_like` |  | mindspore.mint.empty_like | mindspore.ops.empty_like; mindspore.numpy.empty... | Torch API 名疑似多余 torch. 前缀；按 torch.emp... |
| 158 | DType/Tensor Creation | `torch.zeros` |  | mindspore.mint.zeros | - | ms缺参数 |
| 159 | DType/Tensor Creation | `torch.zeros_like` |  | mindspore.mint.zeros_like | - | ms缺参数 |
| 173 | NN Module/Parameter | `torch.nn.CrossEntropyLoss` |  | mindspore.mint.nn.CrossEntropyLoss | - | 1、ms缺参数。 |
| 177 | NN Module/Parameter | `torch.nn.init.kaiming_uniform_` |  | - | mindspore.common.initializer.HeUniform | 初始化器替代，非 inplace 函数 |
| 178 | NN Module/Parameter | `torch.nn.init.normal_` |  | - | mindspore.common.initializer.Normal | 写法建议： |
| 182 | NN Module/Parameter | `torch.nn.init.ones_` |  | - | mindspore.common.initializer.One | 初始化方式不同，通常用于 Parameter 初始化而非原地写入 |
| 185 | NN Module/Parameter | `torch.nn.Linear` |  | mindspore.mint.nn.Linear | - | ms缺参数 |
| 191 | NN Module/Parameter | `torch.nn.parameter.Parameter` |  | - | mindspore.Parameter | 参数对象等价接口 |
| 211 | Profiler | `torch_npu.profiler.AiCMetrics.PipeUtilization` |  | - | mindspore.profiler | Profiler 枚举/参数不同，需人工适配 |
| 213 | Profiler | `torch_npu.profiler.ProfilerActivity.CPU` |  | - | mindspore.profiler | Profiler 枚举/参数不同，需人工适配 |
| 214 | Profiler | `torch_npu.profiler.ProfilerActivity.NPU` |  | - | mindspore.profiler | Profiler 枚举/参数不同，需人工适配 |
| 215 | Profiler | `torch_npu.profiler.ProfilerLevel.Level1` |  | - | mindspore.profiler | Profiler 枚举/参数不同，需人工适配 |
| 219 | Runtime Device/Memory/... | `torch.cuda` |  | - | mindspore.runtime; mindspore.device_context; mi... | 设备运行时模块替代，非一对一等价 |
| 220 | Runtime Device/Memory/... | `torch.cuda.stream` |  | - | mindspore.runtime.StreamCtx | - |
| 221 | Runtime Device/Memory/... | `torch.Event` |  | mindspore.runtime.Event | - | - |
| 222 | Runtime Device/Memory/... | `torch.npu` |  | - | mindspore.runtime; mindspore.device_context; mi... | NPU 运行时模块替代，非一对一等价 |
| 224 | Runtime Device/Memory/... | `torch.npu.config` |  | - | - | - |
| 225 | Runtime Device/Memory/... | `torch.npu.config.allow_internal_format` |  | - | - | - |
| 230 | Runtime Device/Memory/... | `torch.npu.ExternalEvent` |  | - | mindspore.runtime.Event; mindspore.runtime.Stream | NPU graph/event 运行时语义不同，需人工改写 |
| 235 | Runtime Device/Memory/... | `torch.npu.graph` |  | - | mindspore.runtime.Event; mindspore.runtime.Stream | NPU graph/event 运行时语义不同，需人工改写 |
| 236 | Runtime Device/Memory/... | `torch.npu.graph_task_group_begin` |  | - | mindspore.runtime.Event; mindspore.runtime.Stream | NPU graph/event 运行时语义不同，需人工改写 |
| 237 | Runtime Device/Memory/... | `torch.npu.graph_task_group_end` |  | - | mindspore.runtime.Event; mindspore.runtime.Stream | NPU graph/event 运行时语义不同，需人工改写 |
| 238 | Runtime Device/Memory/... | `torch.npu.graph_task_update_begin` |  | - | mindspore.runtime.Event; mindspore.runtime.Stream | NPU graph/event 运行时语义不同，需人工改写 |
| 239 | Runtime Device/Memory/... | `torch.npu.graph_task_update_end` |  | - | mindspore.runtime.Event; mindspore.runtime.Stream | NPU graph/event 运行时语义不同，需人工改写 |
| 243 | Runtime Device/Memory/... | `torch.npu.memory` |  | - | mindspore.runtime | 运行时内存模块替代，非一对一等价 |
| 244 | Runtime Device/Memory/... | `torch.npu.memory.MemPool` |  | mindspore.runtime.MemPool | - | - |
| 245 | Runtime Device/Memory/... | `torch.npu.memory.NPUPluggableAllocator` |  | mindspore.runtime.PluggableAllocator | - | - |
| 246 | Runtime Device/Memory/... | `torch.npu.memory.use_mem_pool` |  | mindspore.runtime.use_mem_pool | - | - |
| 248 | Runtime Device/Memory/... | `torch.npu.NPUGraph` |  | - | mindspore.runtime.Event; mindspore.runtime.Stream | NPU graph/event 运行时语义不同，需人工改写 |
| 250 | Runtime Device/Memory/... | `torch.npu.set_compile_mode` |  | - | - | - |
| 257 | Runtime Device/Memory/... | `torch_npu.npu.config.allow_internal_format` |  | - | - | - |
| 263 | Runtime Device/Memory/... | `torch_npu.npu.stream` |  | mindspore.runtime.StreamCtx | - | - |
| 275 | Tensor Method | `torch.Tensor.clamp_max_` |  | - | mindspore.Tensor.clamp; mindspore.ops.clamp | 无 inplace 对等接口，需重新赋值 |
| 276 | Tensor Method | `torch.Tensor.clamp_min_` |  | - | mindspore.Tensor.clamp; mindspore.ops.clamp | 无 inplace 对等接口，需重新赋值 |
| 281 | Tensor Method | `torch.Tensor.cpu` |  | - | mindspore.Tensor.to("CPU") | - |
| 284 | Tensor Method | `torch.Tensor.data` |  | - | mindspore.ops.stop_gradient | torch已不再对外Tensor.data属性，改推荐用torch.Ten... |
| 288 | Tensor Method | `torch.Tensor.data_ptr` |  | - | mindspore.Tensor.data_ptr | 代码已有，未对外 |
| 289 | Tensor Method | `torch.Tensor.detach` |  | - | mindspore.ops.stop_gradient | 改写建议：先克隆Tensor再停止更新梯度。 |
| 299 | Tensor Method | `torch.Tensor.element_size` |  | - | mindspore.Tensor.itemsize | PyTorch element_size() 可用 itemsize 属性替代 |
| 304 | Tensor Method | `torch.Tensor.expand` |  | mindspore.Tensor.expand | - | 参数不一致 |
| 323 | Tensor Method | `torch.Tensor.log_softmax` |  | - | mindspore.mint.nn.functional.log_softmax; minds... | 函数式替代，无 Tensor.log_softmax 公开方法 |
| 348 | Tensor Method | `torch.Tensor.put` |  | - | mindspore.Tensor.put_ | - |
| 352 | Tensor Method | `torch.Tensor.requires_grad` |  | - | mindspore.Parameter.requires_grad | - |
| 353 | Tensor Method | `torch.Tensor.requires_grad_` |  | - | mindspore.Parameter.requires_grad | 需改写为设置Parameter属性 |
| 357 | Tensor Method | `torch.Tensor.resize_` |  | - | mindspore.Tensor.resize | - |
| 370 | Tensor Method | `torch.Tensor.squeeze` |  | mindspore.Tensor.squeeze | - | 参数名不同 |
| 376 | Tensor Method | `torch.Tensor.t_` |  | - | mindspore.Tensor.t; mindspore.Tensor.transpose | 无 inplace 对等接口，需重新赋值 |
| 385 | Tensor Method | `torch.Tensor.unflatten` |  | - | mindspore.nn.Unflatten | 无 Tensor.unflatten 公开方法；可用 Cell 形式替代，... |
| 388 | Tensor Method | `torch.Tensor.unsqueeze_` |  | - | mindspore.Tensor.unsqueeze | - |
| 389 | Tensor Method | `torch.Tensor.untyped_storage` |  | - | mindspore.Tensor.storage | MindSpore有 storage，无 untyped_storage ... |
| 401 | Tensor/Math Op | `torch.arange` |  | mindspore.mint.arange | - | ms缺参数 |
| 409 | Tensor/Math Op | `torch.compile` |  | - | mindspore.jit | 编译入口不同，非一对一等价 |
| 420 | Tensor/Math Op | `torch.finfo` |  | - | numpy.finfo | MindSpore 未找到对等公开接口；当前建议使用 numpy.finfo |
| 422 | Tensor/Math Op | `torch.fp8` |  | - | mindspore.float8_e4m3fn; mindspore.float8_e5m2;... | - |
| 425 | Tensor/Math Op | `torch.gather` |  | mindspore.mint.gather | - | ms缺参数 |
| 426 | Tensor/Math Op | `torch.get_default_device` |  | - | mindspore.get_context("device_target") | 只能获取 device_target，不是 torch device 对象 |
| 428 | Tensor/Math Op | `torch.iinfo` |  | - | numpy.iinfo | MindSpore 未找到对等公开接口；当前建议使用 numpy.iinfo |
| 443 | Tensor/Math Op | `torch.meshgrid` |  | mindspore.mint.meshgrid | - | ms缺参数 |
| 445 | Tensor/Math Op | `torch.multiprocessing.get_context` |  | - | multiprocessing.get_context | 使用 Python 标准库替代，非 MindSpore API |
| 446 | Tensor/Math Op | `torch.multiprocessing.Queue` |  | - | multiprocessing.Queue | 使用 Python 标准库替代，非 MindSpore API |
| 457 | Tensor/Math Op | `torch.set_default_device` |  | mindspore.set_device | - | MindSpore 按 device_target/device_id 设... |
| 462 | Tensor/Math Op | `torch.split` |  | mindspore.mint.split | - | ms缺参数 |
| 463 | Tensor/Math Op | `torch.split_with_sizes_copy` |  | - | mindspore.ops.split; mindspore.mint.split | 无 copy 语义对等接口，需按 split_sizes 封装 |
| 464 | Tensor/Math Op | `torch.squeeze` |  | mindspore.mint.squeeze | - | 参数名不同 |
| 473 | Tensor/Math Op | `torch.types.Device` |  | - | str | MindSpore device 通常用字符串/上下文表示 |
| 475 | Tensor/Math Op | `torch.unravel_index` |  | - | mindspore.numpy.unravel_index | numpy 子模块替代 |

---

## 直接候选 (DIRECT_CANDIDATE) (234 条)

| Row | Type | Torch API | Col I (自定义算子接入) | MindSpore API | MS API2 | 备注 |
|---|---|---|---|---|---|---|
| 5 | Autograd/Grad Mode | `torch.no_grad` |  | mindspore._no_grad | - | 参考：https://www.hiascend.com/forum/thr... |
| 8 | Compiler/JIT/Internal | `torch.jit.is_tracing` |  | mindspore.jit | - | 找编译组确认，是否功能支持 |
| 99 | Custom/Fused NPU Op | `torchair.ops.npu_fused_infer_attention_score_v2` | torch_npu有，待确认torchair差异 | mindspore.ops.fused_infer_attention_score | mindspore.ops.speed_fusion_attention | torchair 编译后端接口，迁移时改用 MindSpore 原生接口 |
| 103 | Distributed Communication | `torch.distributed` |  | mindspore.mint.distributed | - | - |
| 104 | Distributed Communication | `torch.distributed.all_gather` |  | mindspore.mint.distributed.all_gather | - | - |
| 105 | Distributed Communication | `torch.distributed.all_gather_into_tensor` |  | mindspore.mint.distributed.all_gather_into_tensor | - | - |
| 106 | Distributed Communication | `torch.distributed.all_reduce` |  | mindspore.mint.distributed.all_reduce | - | - |
| 107 | Distributed Communication | `torch.distributed.all_to_all` |  | mindspore.mint.distributed.all_to_all | - | - |
| 108 | Distributed Communication | `torch.distributed.all_to_all_single` |  | mindspore.mint.distributed.all_to_all_single | mindspore.ops.communication.all_to_all_single | - |
| 109 | Distributed Communication | `torch.distributed.barrier` |  | mindspore.mint.distributed.barrier | - | - |
| 111 | Distributed Communication | `torch.distributed.destroy_process_group` |  | mindspore.mint.distributed.destroy_process_group | - | - |
| 113 | Distributed Communication | `torch.distributed.get_backend` |  | mindspore.mint.distributed.get_backend | mindspore.ops.communication.get_backend | - |
| 114 | Distributed Communication | `torch.distributed.get_rank` |  | mindspore.mint.distributed.get_rank | - | - |
| 115 | Distributed Communication | `torch.distributed.get_world_size` |  | mindspore.mint.distributed.get_world_size | mindspore.ops.communication.get_world_size | - |
| 118 | Distributed Communication | `torch.distributed.is_initialized` |  | mindspore.mint.distributed.is_initialized | - | - |
| 120 | Distributed Communication | `torch.distributed.reduce_scatter` |  | mindspore.mint.distributed.reduce_scatter | - | - |
| 121 | Distributed Communication | `torch.distributed.reduce_scatter_tensor` |  | mindspore.mint.distributed.reduce_scatter_tensor | - | - |
| 126 | DType/Tensor Creation | `torch.bfloat16` |  | mindspore.bfloat16 | - | - |
| 127 | DType/Tensor Creation | `torch.bool` |  | mindspore.bool | - | - |
| 129 | DType/Tensor Creation | `torch.dtype` |  | mindspore.dtype | - | - |
| 133 | DType/Tensor Creation | `torch.float` |  | mindspore.float32 | - | - |
| 134 | DType/Tensor Creation | `torch.float16` |  | mindspore.float16 | - | - |
| 135 | DType/Tensor Creation | `torch.float32` |  | mindspore.float32 | - | - |
| 136 | DType/Tensor Creation | `torch.FloatTensor` |  | mindspore.Tensor | - | - |
| 137 | DType/Tensor Creation | `torch.from_numpy` |  | mindspore.from_numpy | mindspore.Tensor.from_numpy | - |
| 141 | DType/Tensor Creation | `torch.int32` |  | mindspore.int32 | - | - |
| 142 | DType/Tensor Creation | `torch.int64` |  | mindspore.int64 | - | - |
| 143 | DType/Tensor Creation | `torch.int8` |  | mindspore.int8 | - | - |
| 145 | DType/Tensor Creation | `torch.long` |  | mindspore.long | - | - |
| 146 | DType/Tensor Creation | `torch.LongTensor` |  | mindspore.Tensor | - | 建议封装或用int64代替 |
| 147 | DType/Tensor Creation | `torch.ones` |  | mindspore.mint.ones | - | - |
| 154 | DType/Tensor Creation | `torch.Tensor` |  | mindspore.Tensor | - | - |
| 156 | DType/Tensor Creation | `torch.uint16` |  | mindspore.uint16 | - | - |
| 157 | DType/Tensor Creation | `torch.uint8` |  | mindspore.uint8 | - | - |
| 160 | NN Functional | `torch.nn.functional.conv1d` |  | mindspore.mint.nn.functional.conv1d | mindspore.ops.conv1d | - |
| 161 | NN Functional | `torch.nn.functional.dropout` |  | mindspore.mint.nn.functional.dropout | - | - |
| 162 | NN Functional | `torch.nn.functional.embedding` |  | mindspore.mint.nn.functional.embedding | - | - |
| 163 | NN Functional | `torch.nn.functional.interpolate` |  | mindspore.mint.nn.functional.interpolate | - | mode=bilinear不支持scale_factor，规避写法详见：h... |
| 164 | NN Functional | `torch.nn.functional.linear` |  | mindspore.mint.nn.functional.linear | - | - |
| 165 | NN Functional | `torch.nn.functional.normalize` |  | mindspore.mint.nn.functional.normalize | - | - |
| 166 | NN Functional | `torch.nn.functional.one_hot` |  | mindspore.mint.nn.functional.one_hot | - | - |
| 167 | NN Functional | `torch.nn.functional.pad` |  | mindspore.mint.nn.functional.pad | - | - |
| 168 | NN Functional | `torch.nn.functional.sigmoid` |  | mindspore.mint.nn.functional.sigmoid | - | - |
| 169 | NN Functional | `torch.nn.functional.silu` |  | mindspore.mint.nn.functional.silu | - | - |
| 170 | NN Functional | `torch.nn.functional.softmax` |  | mindspore.mint.nn.functional.softmax | - | - |
| 171 | NN Module/Parameter | `torch.nn.Conv1d` |  | mindspore.nn.Conv1d | - | - |
| 172 | NN Module/Parameter | `torch.nn.Conv3d` |  | mindspore.mint.nn.Conv3d | - | - |
| 175 | NN Module/Parameter | `torch.nn.Embedding` |  | mindspore.mint.nn.Embedding | - | - |
| 176 | NN Module/Parameter | `torch.nn.GELU` |  | mindspore.mint.nn.GELU | - | - |
| 184 | NN Module/Parameter | `torch.nn.LayerNorm` |  | mindspore.mint.nn.LayerNorm | - | - |
| 186 | NN Module/Parameter | `torch.nn.Module` |  | mindspore.nn.Cell | - | - |
| 188 | NN Module/Parameter | `torch.nn.ModuleDict` |  | mindspore.nn.CellDict | - | - |
| 189 | NN Module/Parameter | `torch.nn.ModuleList` |  | mindspore.nn.CellList | - | - |
| 190 | NN Module/Parameter | `torch.nn.Parameter` |  | mindspore.Parameter | - | - |
| 192 | NN Module/Parameter | `torch.nn.Sequential` |  | mindspore.nn.SequentialCell | - | - |
| 193 | NN Module/Parameter | `torch.nn.SiLU` |  | mindspore.mint.nn.SiLU | - | - |
| 200 | Other | `torch_npu.hifloat8` |  | mindspore.hifloat8 | - | - |
| 212 | Profiler | `torch_npu.profiler.profile` |  | mindspore.profiler.profile | - | - |
| 216 | Profiler | `torch_npu.profiler.tensorboard_trace_handler` |  | mindspore.profiler.tensorboard_trace_handler | - | - |
| 217 | Random/RNG | `torch.Generator` |  | mindspore.Generator | - | - |
| 218 | Random/RNG | `torch.manual_seed` |  | mindspore.manual_seed | - | - |
| 226 | Runtime Device/Memory/... | `torch.npu.current_stream` |  | mindspore.runtime.current_stream | - | - |
| 227 | Runtime Device/Memory/... | `torch.npu.default_stream` |  | mindspore.runtime.default_stream | - | - |
| 228 | Runtime Device/Memory/... | `torch.npu.device_count` |  | mindspore.device_context.ascend.device_count | - | - |
| 229 | Runtime Device/Memory/... | `torch.npu.empty_cache` |  | mindspore.runtime.empty_cache | - | - |
| 240 | Runtime Device/Memory/... | `torch.npu.is_available` |  | mindspore.device_context.ascend.is_available | - | - |
| 241 | Runtime Device/Memory/... | `torch.npu.max_memory_allocated` |  | mindspore.runtime.max_memory_allocated | - | - |
| 247 | Runtime Device/Memory/... | `torch.npu.memory_allocated` |  | mindspore.runtime.memory_allocated | - | - |
| 249 | Runtime Device/Memory/... | `torch.npu.reset_peak_memory_stats` |  | mindspore.runtime.reset_peak_memory_stats | - | - |
| 251 | Runtime Device/Memory/... | `torch.npu.set_device` |  | mindspore.set_device | - | - |
| 252 | Runtime Device/Memory/... | `torch.npu.Stream` |  | mindspore.runtime.Stream | - | - |
| 253 | Runtime Device/Memory/... | `torch.npu.synchronize` |  | mindspore.runtime.synchronize | - | - |
| 258 | Runtime Device/Memory/... | `torch_npu.npu.current_stream` |  | mindspore.runtime.current_stream | - | - |
| 260 | Runtime Device/Memory/... | `torch_npu.npu.is_available` |  | - | - | - |
| 264 | Tensor Method | `torch.Tensor.abs` |  | mindspore.Tensor.abs | - | - |
| 265 | Tensor Method | `torch.Tensor.add` |  | mindspore.Tensor.add | - | - |
| 266 | Tensor Method | `torch.Tensor.add_` |  | mindspore.Tensor.add_ | - | - |
| 267 | Tensor Method | `torch.Tensor.all` |  | mindspore.Tensor.all | - | - |
| 268 | Tensor Method | `torch.Tensor.any` |  | mindspore.Tensor.any | - | - |
| 269 | Tensor Method | `torch.Tensor.argmax` |  | mindspore.Tensor.argmax | - | - |
| 270 | Tensor Method | `torch.Tensor.argmin` |  | mindspore.Tensor.argmin | - | - |
| 271 | Tensor Method | `torch.Tensor.argsort` |  | mindspore.Tensor.argsort | - | - |
| 273 | Tensor Method | `torch.Tensor.bool` |  | mindspore.Tensor.bool | - | - |
| 274 | Tensor Method | `torch.Tensor.chunk` |  | mindspore.Tensor.chunk | - | - |
| 277 | Tensor Method | `torch.Tensor.clone` |  | mindspore.Tensor.clone | - | - |
| 278 | Tensor Method | `torch.Tensor.contiguous` |  | mindspore.Tensor.contiguous | - | - |
| 279 | Tensor Method | `torch.Tensor.copy_` |  | mindspore.Tensor.copy_ | - | - |
| 280 | Tensor Method | `torch.Tensor.cos` |  | mindspore.Tensor.cos | - | - |
| 282 | Tensor Method | `torch.Tensor.cumprod` |  | mindspore.Tensor.cumprod | - | - |
| 283 | Tensor Method | `torch.Tensor.cumsum` |  | mindspore.Tensor.cumsum | - | - |
| 292 | Tensor Method | `torch.Tensor.device` |  | mindspore.Tensor.device | - | 已经支持，2.7迭代4，返回字符串 |
| 293 | Tensor Method | `torch.Tensor.diff` |  | mindspore.Tensor.diff | - | - |
| 294 | Tensor Method | `torch.Tensor.dim` |  | mindspore.Tensor.dim | - | - |
| 295 | Tensor Method | `torch.Tensor.div` |  | mindspore.Tensor.div | - | - |
| 296 | Tensor Method | `torch.Tensor.div_` |  | mindspore.Tensor.div_ | - | - |
| 297 | Tensor Method | `torch.Tensor.divide` |  | mindspore.Tensor.divide | - | - |
| 298 | Tensor Method | `torch.Tensor.dtype` |  | mindspore.Tensor.dtype | - | - |
| 301 | Tensor Method | `torch.Tensor.eq` |  | mindspore.Tensor.eq | - | - |
| 302 | Tensor Method | `torch.Tensor.equal` |  | mindspore.Tensor.equal | mindspore.ops.equal; mindspore.mint.equal | - |
| 303 | Tensor Method | `torch.Tensor.exp` |  | mindspore.Tensor.exp | - | - |
| 305 | Tensor Method | `torch.Tensor.expand_as` |  | mindspore.Tensor.expand_as | - | - |
| 306 | Tensor Method | `torch.Tensor.exponential_` |  | mindspore.Tensor.exponential_ | - | - |
| 307 | Tensor Method | `torch.Tensor.fill_` |  | mindspore.Tensor.fill_ | - | - |
| 308 | Tensor Method | `torch.Tensor.flatten` |  | mindspore.Tensor.flatten | - | - |
| 309 | Tensor Method | `torch.Tensor.float` |  | mindspore.Tensor.float | - | - |
| 310 | Tensor Method | `torch.Tensor.gather` |  | mindspore.Tensor.gather | - | - |
| 311 | Tensor Method | `torch.Tensor.half` |  | mindspore.Tensor.half | - | - |
| 312 | Tensor Method | `torch.Tensor.index_add_` |  | mindspore.Tensor.index_add_ | - | - |
| 313 | Tensor Method | `torch.Tensor.index_copy_` |  | mindspore.Tensor.index_copy_ | - | - |
| 314 | Tensor Method | `torch.Tensor.index_put_` |  | mindspore.Tensor.index_put_ | mindspore.Tensor.index_put | - |
| 315 | Tensor Method | `torch.Tensor.index_select` |  | mindspore.Tensor.index_select | - | - |
| 317 | Tensor Method | `torch.Tensor.int` |  | mindspore.Tensor.int | - | - |
| 318 | Tensor Method | `torch.Tensor.is_contiguous` |  | mindspore.Tensor.is_contiguous | - | - |
| 319 | Tensor Method | `torch.Tensor.isnan` |  | mindspore.Tensor.isnan | - | - |
| 320 | Tensor Method | `torch.Tensor.item` |  | mindspore.Tensor.item | - | - |
| 321 | Tensor Method | `torch.Tensor.itemsize` |  | mindspore.Tensor.itemsize | - | - |
| 322 | Tensor Method | `torch.Tensor.log` |  | mindspore.Tensor.log | - | - |
| 324 | Tensor Method | `torch.Tensor.long` |  | mindspore.Tensor.long | - | - |
| 325 | Tensor Method | `torch.Tensor.masked_fill` |  | mindspore.Tensor.masked_fill | - | - |
| 326 | Tensor Method | `torch.Tensor.masked_fill_` |  | mindspore.Tensor.masked_fill_ | - | - |
| 327 | Tensor Method | `torch.Tensor.masked_scatter` |  | mindspore.Tensor.masked_scatter | mindspore.Tensor.masked_scatter_ | - |
| 328 | Tensor Method | `torch.Tensor.matmul` |  | mindspore.Tensor.matmul | - | - |
| 329 | Tensor Method | `torch.Tensor.max` |  | mindspore.Tensor.max | - | - |
| 330 | Tensor Method | `torch.Tensor.mean` |  | mindspore.Tensor.mean | - | - |
| 331 | Tensor Method | `torch.Tensor.min` |  | mindspore.Tensor.min | - | - |
| 332 | Tensor Method | `torch.Tensor.movedim` |  | mindspore.Tensor.movedim | mindspore.ops.movedim | - |
| 333 | Tensor Method | `torch.Tensor.mul` |  | mindspore.Tensor.mul | - | - |
| 334 | Tensor Method | `torch.Tensor.mul_` |  | mindspore.Tensor.mul_ | - | - |
| 335 | Tensor Method | `torch.Tensor.nan_to_num` |  | mindspore.Tensor.nan_to_num | - | - |
| 336 | Tensor Method | `torch.Tensor.narrow` |  | mindspore.Tensor.narrow | - | - |
| 337 | Tensor Method | `torch.Tensor.ndim` |  | mindspore.Tensor.ndim | - | - |
| 338 | Tensor Method | `torch.Tensor.new_empty` |  | mindspore.Tensor.new_empty | - | - |
| 339 | Tensor Method | `torch.Tensor.new_zeros` |  | mindspore.Tensor.new_zeros | - | - |
| 340 | Tensor Method | `torch.Tensor.nonzero` |  | mindspore.Tensor.nonzero | - | - |
| 341 | Tensor Method | `torch.Tensor.norm` |  | mindspore.Tensor.norm | - | - |
| 342 | Tensor Method | `torch.Tensor.normal_` |  | mindspore.Tensor.normal_ | - | - |
| 343 | Tensor Method | `torch.Tensor.numel` |  | mindspore.Tensor.numel | - | - |
| 344 | Tensor Method | `torch.Tensor.numpy` |  | mindspore.Tensor.numpy | 别名mindspore.Tensor.asnumpy | - |
| 345 | Tensor Method | `torch.Tensor.permute` |  | mindspore.Tensor.permute | - | - |
| 346 | Tensor Method | `torch.Tensor.pow` |  | mindspore.Tensor.pow | - | - |
| 347 | Tensor Method | `torch.Tensor.prod` |  | mindspore.Tensor.prod | - | - |
| 349 | Tensor Method | `torch.Tensor.ravel` |  | mindspore.Tensor.ravel | - | - |
| 350 | Tensor Method | `torch.Tensor.repeat` |  | mindspore.Tensor.repeat | - | - |
| 351 | Tensor Method | `torch.Tensor.repeat_interleave` |  | mindspore.Tensor.repeat_interleave | - | - |
| 355 | Tensor Method | `torch.Tensor.reshape` |  | mindspore.Tensor.reshape | - | - |
| 356 | Tensor Method | `torch.Tensor.resize` |  | mindspore.Tensor.resize | - | - |
| 358 | Tensor Method | `torch.Tensor.round` |  | mindspore.Tensor.round | - | - |
| 359 | Tensor Method | `torch.Tensor.scatter_` |  | mindspore.Tensor.scatter_add | - | - |
| 360 | Tensor Method | `torch.Tensor.select` |  | mindspore.Tensor.select | mindspore.mint.select; mindspore.ops.select | - |
| 361 | Tensor Method | `torch.Tensor.set_` |  | mindspore.Tensor.set_ | - | - |
| 362 | Tensor Method | `torch.Tensor.shape` |  | mindspore.Tensor.shape | - | - |
| 363 | Tensor Method | `torch.Tensor.sigmoid` |  | mindspore.Tensor.sigmoid | - | - |
| 364 | Tensor Method | `torch.Tensor.sin` |  | mindspore.Tensor.sin | - | - |
| 365 | Tensor Method | `torch.Tensor.size` |  | mindspore.Tensor.shape | - | - |
| 366 | Tensor Method | `torch.Tensor.softmax` |  | mindspore.Tensor.softmax | - | - |
| 367 | Tensor Method | `torch.Tensor.sort` |  | mindspore.Tensor.sort | - | - |
| 368 | Tensor Method | `torch.Tensor.split` |  | mindspore.Tensor.split | - | - |
| 369 | Tensor Method | `torch.Tensor.square` |  | mindspore.Tensor.square | - | - |
| 371 | Tensor Method | `torch.Tensor.stride` |  | mindspore.Tensor.stride | - | - |
| 372 | Tensor Method | `torch.Tensor.sub` |  | mindspore.Tensor.sub | - | - |
| 373 | Tensor Method | `torch.Tensor.sub_` |  | mindspore.Tensor.sub_ | - | - |
| 374 | Tensor Method | `torch.Tensor.sum` |  | mindspore.Tensor.sum | - | - |
| 375 | Tensor Method | `torch.Tensor.t` |  | mindspore.Tensor.t | - | - |
| 377 | Tensor Method | `torch.Tensor.to` |  | mindspore.Tensor.to | - | ms暂时仅支持Tensor.to(dtype) |
| 378 | Tensor Method | `torch.Tensor.tolist` |  | mindspore.Tensor.tolist | - | - |
| 379 | Tensor Method | `torch.Tensor.topk` |  | mindspore.Tensor.topk | - | - |
| 380 | Tensor Method | `torch.Tensor.transpose` |  | mindspore.Tensor.transpose | - | - |
| 381 | Tensor Method | `torch.Tensor.tril` |  | mindspore.Tensor.tril | - | - |
| 382 | Tensor Method | `torch.Tensor.type` |  | mindspore.Tensor.type | - | - |
| 383 | Tensor Method | `torch.Tensor.type_as` |  | mindspore.Tensor.type_as | - | - |
| 384 | Tensor Method | `torch.Tensor.unbind` |  | mindspore.Tensor.unbind | - | - |
| 386 | Tensor Method | `torch.Tensor.uniform_` |  | mindspore.Tensor.uniform_ | - | - |
| 387 | Tensor Method | `torch.Tensor.unsqueeze` |  | mindspore.Tensor.unsqueeze | - | - |
| 391 | Tensor Method | `torch.Tensor.view` |  | mindspore.Tensor.view | - | - |
| 392 | Tensor Method | `torch.Tensor.view_as` |  | mindspore.Tensor.view_as | - | - |
| 393 | Tensor Method | `torch.Tensor.zero_` |  | mindspore.Tensor.zero_ | - | - |
| 394 | Tensor/Math Op | `torch.__file__` |  | mindspore.__file__ | - | - |
| 395 | Tensor/Math Op | `torch.abs` |  | mindspore.mint.abs | - | - |
| 396 | Tensor/Math Op | `torch.add` |  | mindspore.mint.add | - | - |
| 397 | Tensor/Math Op | `torch.addmm` |  | mindspore.mint.addmm | mindspore.ops.addmm; mindspore.Tensor.addmm | - |
| 398 | Tensor/Math Op | `torch.all` |  | mindspore.mint.all | - | - |
| 399 | Tensor/Math Op | `torch.allclose` |  | mindspore.mint.allclose | - | - |
| 400 | Tensor/Math Op | `torch.any` |  | mindspore.mint.any | - | - |
| 402 | Tensor/Math Op | `torch.argmax` |  | mindspore.mint.argmax | - | - |
| 403 | Tensor/Math Op | `torch.argsort` |  | mindspore.mint.argsort | - | - |
| 405 | Tensor/Math Op | `torch.bmm` |  | mindspore.mint.bmm | - | - |
| 406 | Tensor/Math Op | `torch.cat` |  | mindspore.mint.cat | - | - |
| 407 | Tensor/Math Op | `torch.chunk` |  | mindspore.mint.chunk | - | - |
| 408 | Tensor/Math Op | `torch.clamp` |  | mindspore.mint.clamp | - | - |
| 410 | Tensor/Math Op | `torch.concat` |  | mindspore.mint.concat | - | - |
| 412 | Tensor/Math Op | `torch.cos` |  | mindspore.mint.cos | - | - |
| 413 | Tensor/Math Op | `torch.cumsum` |  | mindspore.mint.cumsum | - | - |
| 414 | Tensor/Math Op | `torch.diagonal` |  | mindspore.ops.diagonal | mindspore.Tensor.diagonal; mindspore.numpy.diag... | - |
| 415 | Tensor/Math Op | `torch.diff` |  | mindspore.mint.diff | - | - |
| 416 | Tensor/Math Op | `torch.div` |  | mindspore.mint.div | - | - |
| 417 | Tensor/Math Op | `torch.einsum` |  | mindspore.mint.einsum | - | - |
| 418 | Tensor/Math Op | `torch.equal` |  | mindspore.mint.equal | - | - |
| 419 | Tensor/Math Op | `torch.exp` |  | mindspore.mint.exp | - | - |
| 421 | Tensor/Math Op | `torch.floor` |  | mindspore.mint.floor | - | - |
| 429 | Tensor/Math Op | `torch.index_select` |  | mindspore.mint.index_select | - | - |
| 430 | Tensor/Math Op | `torch.isfinite` |  | mindspore.mint.isfinite | - | - |
| 431 | Tensor/Math Op | `torch.isinf` |  | mindspore.mint.isinf | - | - |
| 432 | Tensor/Math Op | `torch.isnan` |  | mindspore.mint.isnan | mindspore.ops.isnan | mint 代码有，未对外 |
| 434 | Tensor/Math Op | `torch.linalg.norm` |  | mindspore.mint.linalg.norm | mindspore.ops.norm; mindspore.Tensor.norm | - |
| 435 | Tensor/Math Op | `torch.log` |  | mindspore.mint.log | - | - |
| 436 | Tensor/Math Op | `torch.log_softmax` |  | mindspore.mint.special.log_softmax | - | - |
| 438 | Tensor/Math Op | `torch.logsumexp` |  | mindspore.mint.logsumexp | - | - |
| 439 | Tensor/Math Op | `torch.masked_fill` |  | mindspore.ops.masked_fill | mindspore.Tensor.masked_fill | - |
| 440 | Tensor/Math Op | `torch.matmul` |  | mindspore.mint.matmul | - | - |
| 441 | Tensor/Math Op | `torch.maximum` |  | mindspore.mint.maximum | - | - |
| 442 | Tensor/Math Op | `torch.mean` |  | mindspore.mint.mean | - | - |
| 444 | Tensor/Math Op | `torch.mul` |  | mindspore.mint.mul | - | - |
| 447 | Tensor/Math Op | `torch.nan_to_num` |  | mindspore.mint.nan_to_num | - | - |
| 448 | Tensor/Math Op | `torch.narrow` |  | mindspore.mint.narrow | mindspore.ops.narrow; mindspore.Tensor.narrow | - |
| 449 | Tensor/Math Op | `torch.nonzero` |  | mindspore.mint.nonzero | - | - |
| 451 | Tensor/Math Op | `torch.outer` |  | mindspore.mint.outer | - | - |
| 452 | Tensor/Math Op | `torch.prod` |  | mindspore.mint.prod | - | - |
| 453 | Tensor/Math Op | `torch.repeat_interleave` |  | mindspore.mint.repeat_interleave | - | - |
| 454 | Tensor/Math Op | `torch.roll` |  | mindspore.mint.roll | - | - |
| 455 | Tensor/Math Op | `torch.round` |  | mindspore.mint.round | - | - |
| 456 | Tensor/Math Op | `torch.rsqrt` |  | mindspore.mint.rsqrt | - | - |
| 458 | Tensor/Math Op | `torch.sigmoid` |  | mindspore.mint.sigmoid | - | - |
| 459 | Tensor/Math Op | `torch.sin` |  | mindspore.mint.sin | - | - |
| 460 | Tensor/Math Op | `torch.softmax` |  | mindspore.mint.softmax | - | - |
| 461 | Tensor/Math Op | `torch.sort` |  | mindspore.mint.sort | - | - |
| 465 | Tensor/Math Op | `torch.stack` |  | mindspore.mint.stack | - | - |
| 466 | Tensor/Math Op | `torch.sum` |  | mindspore.mint.sum | - | - |
| 468 | Tensor/Math Op | `torch.tensor_split` |  | mindspore.ops.tensor_split | - | - |
| 469 | Tensor/Math Op | `torch.topk` |  | mindspore.mint.topk | - | - |
| 470 | Tensor/Math Op | `torch.transpose` |  | mindspore.mint.transpose | mindspore.mint.swapaxes | - |
| 471 | Tensor/Math Op | `torch.tril` |  | mindspore.mint.tril | - | - |
| 472 | Tensor/Math Op | `torch.triu` |  | mindspore.mint.triu | - | - |
| 474 | Tensor/Math Op | `torch.unique_consecutive` |  | mindspore.mint.unique_consecutive | - | - |
| 476 | Tensor/Math Op | `torch.where` |  | mindspore.mint.where | - | - |

---

## 无替代 (NO_REPLACEMENT) (121 条)

| Row | Type | Torch API | Col I (自定义算子接入) | MindSpore API | MS API2 | 备注 |
|---|---|---|---|---|---|---|
| 6 | Compiler/JIT/Internal | `torch._dynamo.config.inline_inbuilt_nn_modules` |  | - | - | - |
| 7 | Compiler/JIT/Internal | `torch._inductor.compile_fx.graph_returns_tuple` |  | - | - | - |
| 9 | Compiler/JIT/Internal | `torch.library.infer_schema` |  | - | - | - |
| 10 | Custom/Fused NPU Op | `torch.ops._C` | 框架代码 | - | - | - |
| 11 | Custom/Fused NPU Op | `torch.ops._C_ascend` | 框架代码 | - | - | - |
| 12 | Custom/Fused NPU Op | `torch.ops._C_ascend.weak_ref_tensor` | 框架代码 | - | - | - |
| 13 | Custom/Fused NPU Op | `torch.ops.custom._npu_fused_infer_attention_sin...` | 是，omni-ops-v1.5.0 | - | - | - |
| 14 | Custom/Fused NPU Op | `torch.ops.custom.npu_aggregate_hidden` | 是，omni-ops-v1.5.0 | - | - | - |
| 15 | Custom/Fused NPU Op | `torch.ops.custom.npu_ai_infra_fused_causal_conv1d` | 是，omni-ops-master | - | - | - |
| 16 | Custom/Fused NPU Op | `torch.ops.custom.npu_ai_infra_kv_quant_sparse_f...` | 是，omni-ops-master | - | mindspore.ops.sparse_flash_attention | 自定义接口，KV quant 参数需人工核对 |
| 17 | Custom/Fused NPU Op | `torch.ops.custom.npu_ai_infra_kv_rmsnorm_rope_c...` | 是，omni-ops-master | - | - | - |
| 18 | Custom/Fused NPU Op | `torch.ops.custom.npu_ai_infra_manifold_constrai...` | 是，omni-ops-v1.5.0 | - | - | - |
| 19 | Custom/Fused NPU Op | `torch.ops.custom.npu_ai_infra_scatter_block_upd...` | 是，omni-ops-master | - | - | - |
| 20 | Custom/Fused NPU Op | `torch.ops.custom.npu_ai_infra_sparse_flash_atte...` | 是，omni-ops-master | - | mindspore.ops.sparse_flash_attention | 自定义接口，参数需人工核对 |
| 21 | Custom/Fused NPU Op | `torch.ops.custom.npu_fused_infer_attention_sink` | 是，omni-ops-v1.5.0 | - | mindspore.ops.fused_infer_attention_score | 自定义 sink 接口，需按推理注意力语义改写 |
| 22 | Custom/Fused NPU Op | `torch.ops.custom.npu_fused_infer_attention_sink...` | 是，omni-ops-master | - | mindspore.ops.fused_infer_attention_score | out 变体需改写为普通返回值 |
| 23 | Custom/Fused NPU Op | `torch.ops.custom.npu_lightning_indexer_enhance` | 是，omni-ops-v1.5.0 | - | mindspore.ops.lightning_indexer | - |
| 24 | Custom/Fused NPU Op | `torch.ops.custom.npu_manifold_constrained_hyper...` | 是，omni-ops-v1.5.0 | - | - | - |
| 25 | Custom/Fused NPU Op | `torch.ops.custom.npu_sinkhorn` | 是，omni-ops-v1.5.0 | - | - | - |
| 26 | Custom/Fused NPU Op | `torch.ops.custom.npu_sparse_flash_attention_enh...` | 是，omni-ops-v1.5.0 | - | mindspore.ops.sparse_flash_attention | - |
| 27 | Custom/Fused NPU Op | `torch.ops.npu.npu_fused_infer_attention_score` | 是 | mindspore.ops.fused_infer_attention_score | mindspore.ops.speed_fusion_attention | 参数和 layout 需核对 |
| 28 | Custom/Fused NPU Op | `torch.ops.vllm.maybe_calc_kv_scales` | vllm python实现，无需aclnn | - | - | - |
| 29 | Custom/Fused NPU Op | `torch.ops.vllm.maybe_populate_sink` | vllm python实现，无需新增aclnn | - | - | - |
| 30 | Custom/Fused NPU Op | `torch.ops.vllm.maybe_populate_sink_npu` | vllm python实现，调用的是maybe_populate_sink函数，无需新增aclnn | - | - | - |
| 31 | Custom/Fused NPU Op | `torch.ops.vllm.npu_dsa_forward` | vllm python实现，无需新增aclnn | - | - | - |
| 32 | Custom/Fused NPU Op | `torch.ops.vllm.npu_mla_forward` | vllm python实现，无需新增aclnn | - | mindspore.ops.fused_infer_attention_score | vLLM 自定义 MLA 接口，需按模型语义改写 |
| 33 | Custom/Fused NPU Op | `torch.ops.vllm.npu_moe_forward` | vllm python实现，无需新增aclnn | - | mindspore.ops.moe_distribute_dispatch; mindspor... | vLLM 自定义 MoE 接口，需拆分改写 |
| 34 | Custom/Fused NPU Op | `torch.ops.vllm.npu_moe_forward_shared` | vllm python实现，无需新增aclnn | - | mindspore.ops.moe_distribute_dispatch; mindspor... | vLLM 自定义 MoE 接口，需拆分改写 |
| 35 | Custom/Fused NPU Op | `torch.ops.vllm.npu_pangu_forward` | vllm python实现，无需新增aclnn | - | - | - |
| 36 | Custom/Fused NPU Op | `torch.ops.vllm.unified_attention` | vllm python实现，无需新增aclnn | - | mindspore.ops.fused_infer_attention_score; mind... | vLLM 自定义接口，需按注意力场景改写 |
| 37 | Custom/Fused NPU Op | `torch.ops.vllm.unified_attention_with_output` | vllm python实现，无需新增aclnn | - | mindspore.ops.fused_infer_attention_score; mind... | vLLM 自定义接口，需按注意力场景改写 |
| 38 | Custom/Fused NPU Op | `torch_npu._npu_attention_pioneer` | 是 | - | - | - |
| 39 | Custom/Fused NPU Op | `torch_npu._npu_attention_pioneer.out` | 是 | - | - | - |
| 40 | Custom/Fused NPU Op | `torch_npu._npu_attention_pioneer_get_max_workspace` | 是 | - | - | - |
| 41 | Custom/Fused NPU Op | `torch_npu._npu_fused_infer_attention_score_get_...` | 是 | - | mindspore.ops.fused_infer_attention_score | - |
| 42 | Custom/Fused NPU Op | `torch_npu._npu_fused_infer_attention_score_v2_g...` | 是 | - | mindspore.ops.fused_infer_attention_score | - |
| 43 | Custom/Fused NPU Op | `torch_npu._npu_fused_infer_attention_score_v2_i...` | 是 | - | mindspore.ops.fused_infer_attention_score | - |
| 44 | Custom/Fused NPU Op | `torch_npu._npu_kv_quant_sparse_flash_attention_...` | 是 | - | - | - |
| 45 | Custom/Fused NPU Op | `torch_npu.npu_add_rms_norm` | 是 | mindspore.ops.add_rms_norm | - | - |
| 46 | Custom/Fused NPU Op | `torch_npu.npu_apply_rotary_pos_emb` | 是 | - | mindspore.ops.rotary_position_embedding | 代码已有，未对外；参数语义需人工核对 |
| 47 |  | `` |  |  |  | 使用公开MindSpore API替代，参数语义需人工核对。 |
| 48 | Custom/Fused NPU Op | `torch_npu.npu_attention_update` | 是 | - | mindspore.ops.fused_infer_attention_score; mind... | - |
| 49 | Custom/Fused NPU Op | `torch_npu.npu_dequant_swiglu_quant` | 是 | mindspore.ops.dequant_swiglu_quant | - | 代码已有，未对外；Ascend 融合算子，参数不同 |
| 50 |  | `` |  |  |  | 已移除mindspore.ops.auto_generate内部符号；未找... |
| 52 | Custom/Fused NPU Op | `torch_npu.npu_dynamic_quant` | 是 | - | mindspore.ops.dynamic_quant_ext | 代码已有，未对外；参数不同 |
| 53 |  | `` |  |  |  | 已移除mindspore.ops.auto_generate内部符号；未找... |
| 54 | Custom/Fused NPU Op | `torch_npu.npu_format_cast` | 依赖mindspore原生format转换能力 | - | - | - |
| 55 | Custom/Fused NPU Op | `torch_npu.npu_fused_causal_conv1d` | 是 | - | - | - |
| 56 | Custom/Fused NPU Op | `torch_npu.npu_fused_infer_attention_score` | 是 | mindspore.ops.fused_infer_attention_score | mindspore.ops.speed_fusion_attention | 推理融合注意力公开接口，参数和 layout 需核对 |
| 57 | Custom/Fused NPU Op | `torch_npu.npu_fused_infer_attention_score.out` | 是 | mindspore.ops.fused_infer_attention_score | mindspore.ops.speed_fusion_attention | out 变体需改写为普通返回值 |
| 58 | Custom/Fused NPU Op | `torch_npu.npu_fused_infer_attention_score_v2` | 是 | mindspore.ops.fused_infer_attention_score | mindspore.ops.speed_fusion_attention | v2 参数和 layout 需核对 |
| 59 | Custom/Fused NPU Op | `torch_npu.npu_fused_infer_attention_score_v2.out` | 是 | mindspore.ops.fused_infer_attention_score | mindspore.ops.speed_fusion_attention | out/v2 变体需改写为普通返回值 |
| 60 | Custom/Fused NPU Op | `torch_npu.npu_fusion_attention` | 是 | - | mindspore.ops.flash_attention_score | 参数和 layout 有差异 |
| 61 | Custom/Fused NPU Op | `torch_npu.npu_grouped_matmul` | 是 | mindspore.ops.grouped_matmul | - | 代码已有，未对外；Ascend 融合算子，参数不同 |
| 62 |  | `` |  |  |  | 已移除mindspore.ops.auto_generate内部符号；未找... |
| 63 | Custom/Fused NPU Op | `torch_npu.npu_grouped_matmul_finalize_routing` | 是 | - | - | 代码已有，未对外；未找到单一对等接口，可拆分替代 |
| 64 |  | `` |  |  |  | 已移除mindspore.ops.auto_generate内部符号；未找... |
| 65 | Custom/Fused NPU Op | `torch_npu.npu_interleave_rope` | 是 | - | mindspore.ops.rotary_position_embedding | rotary/rope 类替代，参数不同 |
| 66 | Custom/Fused NPU Op | `torch_npu.npu_kv_rmsnorm_rope_cache` | 是 | - | mindspore.ops.reshape_and_cache; mindspore.ops.... | - |
| 67 | Custom/Fused NPU Op | `torch_npu.npu_lightning_indexer` | 是 | mindspore.ops.lightning_indexer | - | - |
| 68 | Custom/Fused NPU Op | `torch_npu.npu_mhc_post` | 是 | - | - | - |
| 69 | Custom/Fused NPU Op | `torch_npu.npu_mhc_pre` | 是 | - | - | - |
| 70 | Custom/Fused NPU Op | `torch_npu.npu_mhc_sinkhorn` | 是 | - | - | - |
| 71 | Custom/Fused NPU Op | `torch_npu.npu_mla_prolog_v3` | 是 | - | mindspore.ops.mla; mindspore.ops.mla_preprocess | - |
| 72 | Custom/Fused NPU Op | `torch_npu.npu_moe_compute_expert_tokens` | 是 | mindspore.ops.moe_compute_expert_tokens | - | 代码已有，未对外；参数不同 |
| 73 |  | `` |  |  |  | 已移除mindspore.ops.auto_generate内部符号；未找... |
| 74 | Custom/Fused NPU Op | `torch_npu.npu_moe_distribute_combine_v2` | 是 | - | mindspore.ops.moe_distribute_combine | 代码已有，未对外；v2/参数可能不同 |
| 75 | Custom/Fused NPU Op | `torch_npu.npu_moe_distribute_dispatch_v2` | 是 | - | mindspore.ops.moe_distribute_dispatch | 代码已有，未对外；v2/参数可能不同 |
| 76 | Custom/Fused NPU Op | `torch_npu.npu_moe_finalize_routing` | 是 | mindspore.ops.moe_finalize_routing | - | 代码已有，未对外；参数不同 |
| 77 |  | `` |  |  |  | 已移除mindspore.ops.auto_generate内部符号；未找... |
| 78 | Custom/Fused NPU Op | `torch_npu.npu_moe_gating_top_k` | 是 | - | mindspore.ops.topkrouter | 代码已有，未对外；包含 softmax/top-k 语义，参数不同 |
| 79 |  | `` |  |  |  | 已移除mindspore.ops.auto_generate内部符号；未找... |
| 80 | Custom/Fused NPU Op | `torch_npu.npu_moe_gating_top_k_softmax` | 是 | mindspore.ops.moe_gating_top_k_softmax | - | 代码已有，未对外；参数不同 |
| 81 |  | `` | 是 |  |  | 已移除mindspore.ops.auto_generate内部符号；未找... |
| 82 | Custom/Fused NPU Op | `torch_npu.npu_moe_init_routing` | 是 | - | mindspore.ops.moe_init_routing_v2 | 代码已有，未对外；参数不同 |
| 83 |  | `` |  |  |  | 使用公开MindSpore API替代，参数语义需人工核对。 |
| 84 | Custom/Fused NPU Op | `torch_npu.npu_moe_init_routing_v2` | 是 | - | mindspore.ops.moe_init_routing_v2 | 代码已有，未对外；参数不同 |
| 85 | Custom/Fused NPU Op | `torch_npu.npu_moe_re_routing` | 是 | - | mindspore.ops.moe_init_routing_v2 | 未找到单一对等接口；可按 MoE routing 流程拆分，需人工确认语义 |
| 86 |  | `` |  |  |  | 使用公开MindSpore API替代，参数语义需人工核对。 |
| 87 | Custom/Fused NPU Op | `torch_npu.npu_mrope` | 是 | - | mindspore.ops.rotary_position_embedding | mrope 需按多模态 rope 语义人工改写 |
| 88 | Custom/Fused NPU Op | `torch_npu.npu_prefetch` | 是 | - | - | - |
| 89 | Custom/Fused NPU Op | `torch_npu.npu_quant_lightning_indexer` | 是 | - | - | - |
| 90 | Custom/Fused NPU Op | `torch_npu.npu_quant_matmul` | 是 | - | mindspore.ops.quant_matmul | 代码已有，未对外；Ascend 量化 matmul，参数不同 |
| 91 | Custom/Fused NPU Op | `torch_npu.npu_rms_norm` | 是 | mindspore.ops.rms_norm | - | - |
| 92 | Custom/Fused NPU Op | `torch_npu.npu_rotary_mul` | 是 | - | mindspore.ops.rotary_position_embedding | rotary_mul 与 rotary_position_embeddin... |
| 93 | Custom/Fused NPU Op | `torch_npu.npu_scatter_nd_update_` | 是 | - | mindspore.ops.scatter_nd_update | 需按 inplace 语义改写 |
| 94 | Custom/Fused NPU Op | `torch_npu.npu_scatter_pa_kv_cache` | 是 | mindspore.ops.kv_cache_scatter_update | - | - |
| 95 | Custom/Fused NPU Op | `torch_npu.npu_swiglu` | 是 | mindspore.ops.swiglu | - | - |
| 96 | Custom/Fused NPU Op | `torch_npu.npu_top_k_top_p_sample` | 是 | - | mindspore.ops.topkrouter; mindspore.ops.topprouter | - |
| 97 | Custom/Fused NPU Op | `torch_npu.npu_transpose_batchmatmul` | 是 | - | mindspore.ops.matmul + mindspore.ops.transpose | 需拆分组合实现 |
| 98 | Custom/Fused NPU Op | `torch_npu.torch.ops.custom.npu_ai_infra_quant_l...` | 是，omni-ops-master | - | - | - |
| 194 | NN Module/Parameter | `torch.nn.UninitializedParameter` |  | - | - | - |
| 195 | Other | `torch_npu._C._distributed_c10d.ProcessGroupHCCL...` |  | - | - | - |
| 196 | Other | `torch_npu._C._npu_getOption` |  | - | - | - |
| 197 | Other | `torch_npu.Format.FRACTAL_NZ` |  | - | - | - |
| 198 | Other | `torch_npu.Format.ND` |  | - | - | - |
| 199 | Other | `torch_npu.get_npu_format` |  | - | - | - |
| 201 | Other | `torchair.CompilerConfig` |  | - | - | - |
| 202 | Other | `torchair.get_npu_backend` |  | - | - | - |
| 203 | Other | `torchair.inference.cache_compile` |  | - | - | - |
| 204 | Other | `torchair.patch_for_hcom` |  | - | - | - |
| 205 | Other | `torchair.register_replacement` |  | - | - | - |
| 206 | Other | `torchair.scope.limit_core_num` |  | - | - | - |
| 207 | Other | `torchair.scope.npu_stream_switch` |  | - | - | - |
| 208 | Other | `torchair.scope.npu_wait_tensor` |  | - | - | - |
| 209 | Other | `torchair.scope.super_kernel` |  | - | - | - |
| 223 | Runtime Device/Memory/... | `torch.npu.check_uce_in_memory` |  | - | - | - |
| 254 | Runtime Device/Memory/... | `torch_npu.npu._get_uce_addr` |  | - | - | - |
| 255 | Runtime Device/Memory/... | `torch_npu.npu._recovery.check_npu_tensor_is_safe` |  | - | - | - |
| 256 | Runtime Device/Memory/... | `torch_npu.npu._recovery.update_npu_tensor_to_safe` |  | - | - | - |
| 261 | Runtime Device/Memory/... | `torch_npu.npu.restart_device` |  | - | - | - |
| 262 | Runtime Device/Memory/... | `torch_npu.npu.stop_device` |  | - | - | - |
| 272 | Tensor Method | `torch.Tensor.as_strided_` |  | - | - | - |
| 316 | Tensor Method | `torch.Tensor.indices` |  | - | - | - |
| 404 | Tensor/Math Op | `torch.as_strided` |  | - | - | - |
| 411 | Tensor/Math Op | `torch.contiguous_format` |  | - | - | - |
| 423 | Tensor/Math Op | `torch.fx.Graph` |  | - | - | - |
| 424 | Tensor/Math Op | `torch.fx.GraphModule` |  | - | - | - |
| 427 | Tensor/Math Op | `torch.get_default_dtype` |  | - | - | - |
| 450 | Tensor/Math Op | `torch.ops` |  | - | - | - |
| 467 | Tensor/Math Op | `torch.Tag` |  | - | - | - |

---

## 已废弃 (DEPRECATED_OR_LEGACY) (4 条)

| Row | Type | Torch API | Col I (自定义算子接入) | MindSpore API | MS API2 | 备注 |
|---|---|---|---|---|---|---|
| 231 | Runtime Device/Memory/... | `torch.npu.get_device_name` |  | - | mindspore.get_current_device; mindspore.hal.get... | MindSpore 文档说明该接口后续将废弃 |
| 233 | Runtime Device/Memory/... | `torch.npu.get_device_properties` |  | - | mindspore.hal.get_device_name; mindspore.hal.ge... | 仅能替代部分设备属性 |
| 242 | Runtime Device/Memory/... | `torch.npu.mem_get_info` |  | mindspore.runtime.memory_stats | mindspore.hal.get_device_properties | MindSpore无mem_get_info同名公开接口；runtime.... |
| 259 | Runtime Device/Memory/... | `torch_npu.npu.get_device_name` |  | - | mindspore.get_current_device; mindspore.hal.get... | MindSpore当前无非deprecated的设备型号名称查询直接等价接... |

---

## 外部/非MS (EXTERNAL_OR_NON_MS) (2 条)

| Row | Type | Torch API | Col I (自定义算子接入) | MindSpore API | MS API2 | 备注 |
|---|---|---|---|---|---|---|
| 124 | Distributed Communication | `torch.distributed.reinit_process_group` |  | - | mindspore.mint.distributed.destroy_process_grou... | 无reinit_process_group单接口；需显式destroy后i... |
| 477 | Testing Utility | `torch.testing.assert_close` |  | - | numpy.testing.assert_allclose | 测试断言替代，非 MindSpore API |

---

## 内部/私有 (INTERNAL_OR_PRIVATE) (2 条)

| Row | Type | Torch API | Col I (自定义算子接入) | MindSpore API | MS API2 | 备注 |
|---|---|---|---|---|---|---|
| 187 | NN Module/Parameter | `torch.nn.Module.__init__` |  | - | mindspore.nn.Cell.__init__ | 类初始化替代；通常继承 mindspore.nn.Cell 并调用 sup... |
| 210 | Profiler | `torch_npu.profiler._ExperimentalConfig` |  | mindspore.profiler._ExperimentalConfig | - | - |

