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


---
---

# PanguV2 torch_npu → MindSpore 迁移：测试验收 Checkbox

> 基于 `omni_npu_ms_hybrid_design_final.md` 混跑方案，聚焦 `PanguV2MoEForCausalLM` / `PanguV2MTP`，
> 按迁移后新架构 `ms-models/`（`ms_omni_models` / `ms_omni_npu` / `ms_vllm`）分仓组织。

---

## 怎么读这份文档

这份文档不是逐条搬运 `omni-npu` / `vllm` 的全部 pytest，而是把 PanguV2 从 torch_npu 迁到 MindSpore 时必须验收的风险面整理成 checklist。

先看这四块即可：

| 你想知道什么 | 先看哪里 | 结论 |
|---|---|---|
| 迁移后分几个仓、边界怎么切 | 架构维度总览 | `ms_omni_models` 放纯模型，`ms_omni_npu` 放 MS Ascend/NPU 能力，`ms_vllm` 放 vLLM/omni-npu 桥接 |
| 首发必须守住哪些能力 | 迁移优先级路线图 | Phase 1/2 是 P0 release gate，Phase 3 是扩展能力 |
| 现有测试怎么复用 | 测试引用与新增设计索引 | `EXISTING` 是参考或可迁移测试，`NEW` 是目标仓要新增的测试 |
| 新增测试长什么样 | 非现有测试用例抽象结构 | 每个 `NEW-*` 都给了建议测试文件和函数级入口 |

正文按“做什么”拆成六部分：

| 部分 | 目标仓 | 解决的问题 |
|---|---|---|
| Pure Model | `ms_omni_models` | PanguV2 纯 MS 模型、MLA/MoE/MTP、Embedding/LM Head、权重和 config |
| Bridge | `ms_vllm` | DLPack、forward_context、KV cache adapter、MSBridgeWrapper、stream sync |
| Custom Ops | `ms_omni_npu` | attention、KV cache、MoE、all_to_all、量化/MHC/MOME 等算子等价或 xfail |
| Distributed | `ms_omni_npu` + `ms_vllm` | HCCL/MS comm group、TP/EP/PP、distributed swap、PD 相关能力 |
| Engine | `ms_vllm` | scheduler、KV manager、engine core、OpenAI API、LLM entrypoint |
| Integration & Safety | 全栈 | 单卡/多卡/PD E2E、fallback、unsupported 清单、证据门禁 |

阅读建议：

1. 评审方案完整性：看“架构维度总览”到“测试层级”。
2. 分派开发任务：看第一到第六部分的 checkbox。
3. 写测试代码：看“新增测试设计抽象”和“非现有测试用例抽象结构”。
4. 验收打勾：看“验收证据与失败记录模板”。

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
| 0.13 | MindSpore Ascend smoke | 无 | `ms.set_context(device_target="Ascend")` + 单卡 tensor/算子可执行 |
| 0.14 | HCCL smoke | `torch.distributed`/HCCL | `ms.communication.init("hccl")` + all_reduce/all_gather 可执行 |
| 0.15 | 失败记录 | pytest 日志 | 记录硬件、driver/CANN、commit、命令、pass/fail/skip/xfail、失败归因 |
| 0.16 | skip/xfail 口径 | 平台 skip | 所有 skip/xfail 必须写明环境缺失、功能缺失或暂不支持能力 |

---

## 架构维度总览

将测试验收分为 **6 个维度**，对应到 **3 个目标代码仓**：

| 维度 | 定义 | 对应目标仓 | 项数 | 责任人 |
|---|---|---|---|---|
| **Pure Model** | 纯 MindSpore 模型 1:1 复刻 + 权重加载（ms.nn.Cell，不含桥接代码） | `ms_omni_models` | 26 | ❓ |
| **Bridge** | vLLM/omni-npu 桥接层（DLPack、MSBridgeWrapper、forward_context 代理、KV cache 适配、多流同步、内存管理） | `ms_vllm` | 28 | ❓ |
| **Custom Ops / Ascend Kernels** | MindSpore/Ascend 自定义算子或算子组合等价；条款来自 `ms-hybrid-adaptor` Tier 列表和 PanguV2 本地 `torch_npu` 调用 | `ms_omni_npu` | 9 | ❓ |
| **Distributed** | 分布式能力（HCCL 句柄复用、MS 通信组、all_reduce/gather/send_recv、TP/EP/PP；DCP/PCP/context parallel 在代码和迁移计划中存在但有能力限制；swap 入口归 Bridge） | `ms_omni_npu` + `ms_vllm` | 17 | ❓ |
| **Engine** | vLLM 引擎层（Scheduler / KV Cache / Engine Core / API 入口） | `ms_vllm` | 18 | ❓ |
| **Integration & Safety** | 显式端到端、回退、安全分析和 release gate | 全栈 | 8 | ❓ |
| **总计** | | | **106** | |

### 架构边界规则

- `ms_omni_models`：只放纯 MindSpore 模型和权重映射。模型文件不得直接 import `torch`、`torch_npu`、`vllm`、`omni_npu`，也不承担 DLPack、stream sync、forward_context 或 distributed swap。
- `ms_omni_npu`：提供 MindSpore Ascend/NPU 能力，包括 attention/MoE/linear/embedding 等算子封装、MS 通信组、HCCL group proxy、KV cache 的 MS 侧能力。
- `ms_vllm`：承载 vLLM/omni-npu 适配，包括 `MSBridgeWrapper`、DLPack 转换、`forward_context` proxy、distributed swap 作用域、插件注入、回退控制和 E2E/API 验收入口。
- 非模型代码（KV connector、worker PP send/recv、sampler、API、调度器）默认继续走 PT/vLLM 路径；只有 `MSBridgeWrapper.__call__` 的 try/finally 作用域内允许临时切到 MS 通信。

### 按迁移验收分类总览

当前文档主体按目标仓和责任边界组织，便于分工落地；本节按迁移风险再横向汇总一遍，避免只按目录推进时漏掉关键验收面。本表是基于源码和 `ms-hybrid-adaptor/omni_npu_ms_hybrid_design_final.md` 的验收口径归纳，不表示 `omni-npu` / `vllm` 全量 pytest 已逐条映射到 checkbox。

| 分类 | 迁移验收覆盖口径 | 对应 checkbox / NEW 设计 | 主要目标仓 |
|---|---|---|---|
| `Operator / Custom Ops` | Pangu attention Tier1/算子组合、KV scatter/cache、MoE routing/grouped matmul/finalize、all_to_all；量化/MHC/MOME 按迁移计划列为 unsupported/xfail 风险项 | `1.1`、`1.2`、`2.3`、`3.2.7`、`3.3`、`NEW-PANGU-ATTN`、`NEW-PM-MOE-UNIT`、`NEW-CUSTOM-OPS` | `ms_omni_npu` + `ms_omni_models` |
| `Model` | PanguV2MoE、PanguV2MTP、Embedding、LM Head、权重加载、config 映射 | `1.x`、`1.5`、`NEW-PM-*` | `ms_omni_models` |
| `Parallel` | HCCL、TP/EP/PP、DCP/PCP/context parallel（存在实现与配置，但有能力限制，是否纳入首发验收需确认）、MS comm group、distributed swap、PD 分离 | `3.x`、`5.6`、`5.7`、`NEW-DIST-*`、`NEW-E2E-PD-KV-MS` | `ms_omni_npu` + `ms_vllm` |
| `Bridge / Runtime` | DLPack、forward_context proxy、KV cache adapter、stream sync、MSBridgeWrapper、回退 | `2.x`、`5.1 - 5.4`、`NEW-BR-*` | `ms_vllm` |
| `API / Engine` | Scheduler、KV manager、OpenAI API、LLM entrypoint、sampler/output processor | `4.x`、`5.5`、`NEW-ENGINE-MS-REGRESSION` | `ms_vllm` |
| `Safety / Release Gate` | 异常恢复、状态恢复、资源释放、unsupported 能力、证据模板 | `5.8`、`NEW-SAFETY-GATE` | 全栈 |

### 测试规模与承接口径

- `omni-npu/tests/integration`：6 个测试文件，21 个未展开 test 入口；attention 和 distributed 已显式映射，models/config loader 通过 `1.5` 显式承接。
- `vllm/tests`：沿用验收清单口径，715 个测试文件 / 3007 个未展开 test 入口。
- 本文按 PanguV2 MindSpore 迁移风险承接关键路径，不机械搬运全部 `vllm/tests`；未进入首发范围的 CUDA/ROCm、非目标模型族、多模态、LoRA、量化专项应作为 baseline、裁剪项或后续回归池记录。

### 测试层级

测试应按以下 **3 层 + 2 集成** 逐级推进：

```
Test Level 1: ms_omni_models（纯 MS 模型 forward 数学正确性）
  ↓ 独立可测，仅需 MS 环境 + PT reference
Test Level 2a: ms_omni_npu 组件（MS Ascend 算子 / Comm Group / HCCL）
  ↓ 独立可测，验证通信和 NPU 能力
Test Level 2b: ms_vllm Bridge（DLPack / MSBridgeWrapper / forward_context / KV adapter）
  ↓ 独立可测，验证桥接原语和作用域恢复
Test Level 3: ms_vllm 引擎（Scheduler / KV Cache / Engine Core）
  ↓ 有 vLLM 现成测试可参考
Integration 1: ms_omni_models → ms_vllm → ms_omni_npu（模型+桥接集成 E2E forward）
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
| 1.2.1 | MoE gating top-k | 对齐 `pangu_v2_moe.py` 中 `npu_moe_gating_top_k`，topk_weights/topk_ids 和 `e_score_correction_bias` 生效结果 vs PT 参考 | ⬜ |
| 1.2.2 | MoE routing init/finalize | 对齐 `npu_moe_init_routing_v2`、`npu_moe_finalize_routing`，expanded_x/expanded_row_idx/expert_tokens 和最终还原顺序正确 | ⬜ |
| 1.2.3 | Grouped matmul 专家计算 | 对齐 `npu_grouped_matmul` 两段专家计算，gate_up_proj/down_proj 输出正确 | ⬜ |
| 1.2.4 | SwiGLU 激活 | 对齐 `npu_swiglu`，输出与参考 SiLU + gate 一致 | ⬜ |
| 1.2.5 | Shared expert + routed expert 合并 | 对齐 `NPUSharedFusedMoE` / shared expert 路径，共享专家输出与路由专家输出合并正确 | ⬜ |
| 1.2.6 | 纯 MS MoE forward 端到端 | 纯 MS 环境 MoE 完整 forward vs PT 参考；首轮覆盖 bf16 非量化路径，量化路径默认 xfail | ⬜ |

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

### 1.5 Weight Loading & Config（6 项）— `ms_omni_models` + `ms_vllm`

| # | 测试项 | 描述 | 状态 |
|---|---|---|---|
| 1.5.1 | stacked_params_mapping 拼接 | QKV/gate_up 等拼接参数加载 shape 和 dtype 正确（PT 切片后通过 bridge 转 MS） | ⬜ |
| 1.5.2 | expert_params_mapping 专家权重 | MoE 专家权重正确分发到各 expert | ⬜ |
| 1.5.3 | kv_b_proj 分解为 W_UK/W_UV | `kv_b_proj.weight` 分解正确 | ⬜ |
| 1.5.4 | 对齐 PT AutoWeightsLoader | MS load_weights 结果与 PT 版各参数数值一致 (allclose) | ⬜ |
| 1.5.5 | 模型配置匹配 | HuggingFace config → PanguV2MoEForCausalLM 正确映射 | ⬜ |
| 1.5.6 | FRACTAL_NZ 格式处理 | FRACTAL_NZ 权重不走 DLPack，从磁盘以 ND 重新加载 | ⬜ |

---

## 第二部分：Bridge（桥接层）— `ms_vllm`

> 包含 DLPack 张量转换、forward_context 代理、KV cache 适配、MSBridgeWrapper 编排、多流同步与内存管理。底层 MS attention/MoE/通信能力由 `ms_omni_npu` 提供，但桥接作用域和 vLLM 集成归 `ms_vllm`。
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

## 第三部分：Custom Ops / Ascend Kernels（自定义算子通道）— `ms_omni_npu`

> 这部分专门承接 MindSpore/Ascend 自定义算子或算子组合等价验证。条款只来自两类本地来源：`ms-hybrid-adaptor/omni_npu_ms_hybrid_design_final.md` 的 Tier 列表，以及 `ms-models/omni_models/models/pangu_v2` / `omni-npu/src/omni_npu` 中实际调用的 `torch_npu` / `torch.ops.custom` 算子。它和 Bridge/E2E 解耦：先证明单算子或组件数值正确，再进入模型和全栈。
> 共 **9** 项。

| # | 测试项 | 描述 | 优先级 | 状态 |
|---|---|---|---|---|
| 3.3.1 | Attention fused/sink Tier1 | 覆盖设计文档 Tier1 的 `npu_fused_infer_attention_score`、`npu_fused_infer_attention_sink`；Pangu attention 中 `_npu_attention_pioneer`/sink 路径 prefill/decode 输出与 PT/reference 对齐 | P0 | ⬜ |
| 3.3.2 | KV cache scatter/update Tier1 | 覆盖 `npu_scatter_pa_kv_cache`、`npu_scatter_nd_update_`、`npu_ai_infra_scatter_block_update_`；slot_mapping/block_table 写入、边界 index、重复 index、空更新行为正确 | P0 | ⬜ |
| 3.3.3 | KV RMSNorm + RoPE cache Tier1 | 覆盖 `npu_kv_rmsnorm_rope_cache_v2` / `npu_ai_infra_kv_rmsnorm_rope_cache_v2`；对齐 `npu_pangu.py` 的 k_nope/k_pe cache 写入，bf16 非量化路径优先 | P0 | ⬜ |
| 3.3.4 | Pangu lightning / sparse attention | 覆盖 `npu_lightning_indexer_enhance`、Pangu sparse/pioneer attention 相关路径；按配置启用时输出和 metadata 边界与 PT/reference 对齐 | P0 | ⬜ |
| 3.3.5 | Tier2 norm / RoPE / SwiGLU 组合 | 覆盖 `npu_rms_norm`、`npu_add_rms_norm`、`npu_rotary_mul`、`npu_swiglu` 的 MS 内置或标准算子组合等价；作为模型层 RMSNorm/RoPE/MLP/MoE 的基础验证 | P0 | ⬜ |
| 3.3.6 | MoE local routing + expert compute | 覆盖 PanguV2 代码实际调用的 `npu_moe_gating_top_k`、`npu_moe_init_routing_v2`、`npu_grouped_matmul`、`npu_moe_finalize_routing`、`npu_grouped_matmul_finalize_routing`；首轮覆盖 bf16 非量化 | P0 | ⬜ |
| 3.3.7 | MoE distribute dispatch/combine | 覆盖 `npu_moe_distribute_dispatch_v2`、`npu_moe_distribute_combine_v2`；当 `all2all_backend=deepep_*` 或等价路径启用时，token dispatch/combine 和顺序还原正确 | P1 | ⬜ |
| 3.3.8 | all_to_all_single / re-routing | 覆盖 PanguV2 all-to-all 路径中的 `dist.all_to_all_single`、`npu_moe_re_routing`；MS 暂无等价时必须明确 xfail，并记录对 EP/MoE 的影响 | P1 | ⬜ |
| 3.3.9 | Quant / custom dtype / MHC-MOME 占位 | 覆盖 `npu_dynamic_quant`、`npu_dequant_swiglu_quant`、`npu_quant_matmul`、hifloat8/float8、MHC/MOME 相关 custom ops；当前默认 unsupported/xfail，不计入首轮 bf16 release gate | P2 | ⬜ |

---

## 第四部分：Distributed（分布式并行）— `ms_omni_npu` + `ms_vllm`

> HCCL 句柄复用、MS 通信组创建、_MsGroupProxy 代理、swap 机制、TP/EP/PP 分布式正确性；DCP/PCP/context parallel 在代码和迁移计划中存在，但当前有能力限制，是否纳入首发验收需确认，未纳入时记录为 xfail/unsupported。通信原语和 group proxy 归 `ms_omni_npu`；`_swap_ms_distributed()` 的作用域控制归 `ms_vllm`。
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
| 3.2.9 | DCP/PCP Context Parallel | DCP/PCP/context parallel 转发正确；若未纳入首发验收，记录能力限制和 xfail/unsupported 依据 | ⬜ |
| 3.2.10 | PanguV2MoEForCausalLM 分布式 E2E | TP>1 端到端推理正确 | ⬜ |

---

## 第五部分：Engine（引擎层）— `ms_vllm`

> vLLM 引擎调度和请求生命周期。这些是 ms_vllm 仓的通用测试。
> 共 **18** 项。

| # | 测试项 | 源文件 | 优先级 | 状态 |
|---|---|---|---|---|
| 4.1 | MLA 后端正确性 | v1/attention/test_mla_backends.py | P0 | ⬜ |
| 4.2 | Sparse MLA | v1/attention/test_sparse_mla_backends.py | P1 | ⬜ |
| 4.3 | Scheduler 基本功能 | v1/core/test_scheduler.py | P0 | ⬜ |
| 4.4 | Prefix Caching | v1/core/test_prefix_caching.py | P0 | ⬜ |
| 4.5 | KV Cache 工具函数 | v1/core/test_kv_cache_utils.py | P0 | ⬜ |
| 4.6 | Async Scheduling E2E | v1/e2e/test_async_scheduling.py | P0 | ⬜ |
| 4.7 | Speculative Decode | v1/e2e/test_spec_decode.py | P0 | ⬜ |
| 4.8 | Context Length | v1/e2e/test_context_length.py | P0 | ⬜ |
| 4.9 | Engine Core | v1/engine/test_engine_core.py | P0 | ⬜ |
| 4.10 | LLM Engine | v1/engine/test_llm_engine.py | P0 | ⬜ |
| 4.11 | OpenAI API 兼容性 | v1/entrypoints/openai/ | P0 | ⬜ |
| 4.12 | LLM 入口点 | v1/entrypoints/llm/ | P0 | ⬜ |
| 4.13 | Async LLM | v1/engine/test_async_llm.py | P1 | ⬜ |
| 4.14 | Output Processor | v1/engine/test_output_processor.py | P1 | ⬜ |
| 4.15 | Parallel Sampling | v1/engine/test_parallel_sampling.py | P1 | ⬜ |
| 4.16 | Engine Args | v1/engine/test_engine_args.py | P1 | ⬜ |
| 4.17 | Async Scheduler | v1/core/test_async_scheduler.py | P1 | ⬜ |
| 4.18 | KV Sharing | v1/core/test_kv_sharing.py | P1 | ⬜ |

---

## 第六部分：Integration & Safety（端到端与安全门禁）— 全栈

> 这些不是单元能力，而是 release gate。不能被 Bridge 编排测试或 vLLM 通用测试“隐含替代”。
> 共 **8** 项。

| # | 测试项 | 描述 | 优先级 | 状态 |
|---|---|---|---|---|
| 5.1 | 单卡 bridge E2E prefill+decode | `ms_hybrid_models=<PanguV2>` 启用后，走 PT 管线 + MS 模型完成一次 prefill 和至少 1 步 decode；输出 hidden_states/logits 与 PT baseline 对齐 | P0 | ⬜ |
| 5.2 | `compute_logits` + sampler E2E | MS `compute_logits` 返回 PT tensor，后续 sampler/logprobs/detokenizer 不需要感知 MS | P0 | ⬜ |
| 5.3 | 禁用 bridge 回退 PT | 不传 `ms_hybrid_models` 或卸载 `ms-hybrid-adaptor` 时，PanguV2 完全走原 PT 路径，行为与迁移前一致 | P0 | ⬜ |
| 5.4 | bridge 初始化失败回退 | MS 模型、MS 通信组或权重加载失败时不污染 PT runtime；后续 PT 请求可继续执行或明确 fail-fast | P0 | ⬜ |
| 5.5 | OpenAI API smoke | `/health`、`/v1/models`、`/v1/chat/completions` 非流式和流式请求可完成，错误码/响应 schema 与 PT baseline 兼容 | P0 | ⬜ |
| 5.6 | TP>1 全栈 E2E | TP>1 时 HCCL/MS group/bridge/sampler 共同工作，输出与单卡或 PT golden 在约定容差内对齐 | P0 | ⬜ |
| 5.7 | PD 分离 smoke | 1P1D 下 prefill/decode worker、RDMA KV transfer、ZMQ ACK 和 MS KV cache view 共同工作；`free_blocks` 后不读旧 view | P1 | ⬜ |
| 5.8 | 安全分析与 unsupported 能力清单 | 记录 DLPack 生命周期、stream event、swap 泄漏、scheduler 清理、FRACTAL_NZ、自定义 dtype、LoRA、量化、MHC/MOME、`all_to_all_single`、PP/ms.jit 状态和 skip/xfail 理由 | P0 | ⬜ |

---

## 测试引用与新增设计索引

本节用于把 checkbox 绑定到可执行测试来源。`EXISTING` 表示现有代码仓中已有可参考或可迁移测试；`NEW` 表示当前仓库未发现直接覆盖，需要在目标仓新增抽象测试。

### 现有测试引用

| Checkbox | 引用类型 | 现有测试文件/目录 | 复用方式 |
|---|---|---|---|
| 1.1.7 - 1.1.10 | EXISTING | `omni-npu/tests/integration/attention/test_npu_mla_math.py::test_npu_mla_prefill_matches_reference`、`::test_npu_mla_decode_matches_reference` | 作为 MLA prefill/decode 数学正确性参考，迁移为纯 MS attention/model 对齐测试。 |
| 1.1.7 - 1.1.8, 2.3.5 | EXISTING | `omni-npu/tests/integration/attention/test_mla_chunked_prefill.py::test_mla_chunked_prefill_matches_full_attention` | 作为 chunked prefill、cache metadata、gather/merge 行为参考。 |
| 1.1, 2.2, 4.1 | EXISTING | `omni-npu/tests/unit/attention/backends/test_mla.py::TestNPUAttentionBackendMLAUtilsFunc::*`、`::TestNPUAttentionBackendMLANpuMlaImpl::test_forward_prefill`、`::test_forward_decode` | 作为 MLA backend unit、KV cache reshape、prefill/decode metadata 参考。 |
| 1.1, 2.2, 4.1 | EXISTING | `omni-npu/tests/integration/attention/backends/test_mla.py`；`vllm/tests/v1/attention/test_mla_backends.py::test_backend_correctness` | 作为 attention backend metadata/proxy 和 MLA backend 兼容参考。 |
| 1.1, 2.2 | EXISTING | `omni-npu/tests/unit/attention/backends/test_attention.py::TestNPUAttentionBackendDefault*`；`omni-npu/tests/integration/attention/backends/test_attention.py::TestNPUAttentionBackendDefaultImplIntegration::test_forward_decode_path_calls_npu_fused_infer_attention_score` | 作为 decode backend、metadata、KV cache reshape 和融合 attention 路径 smoke 参考。 |
| 1.1, 5.7 | EXISTING | `omni-npu/tests/unit/attention/backends/test_pangu_hybrid.py::TestPanguKVCacheSpecs::*`、`::TestMomeManager::*`、`::TestNPUPanguBackends::*`、`::TestPanguPatches::*` | 作为 Pangu hybrid attention/cache patch、KV specs 和 Mome/Pangu backend 行为参考；PanguV2 MS 仍需新增专项。 |
| 3.3.1 - 3.3.6 | EXISTING-REFERENCE | `omni-npu/tests/integration/attention/`、`omni-npu/tests/unit/attention/`、`omni-npu/tests/unit/layers/`、`omni-npu/tests/unit/attention/backends/test_pangu_hybrid.py` | 作为 torch_npu attention/MoE/Tier2 layer 行为参考；MS 等价算子需要新增专项测试。 |
| 3.3.7 - 3.3.8 | EXISTING-REFERENCE | `omni-npu/tests/unit/distributed/test_layer_parallel_extensions.py::TestCommunicationOpExtensions::*`；`omni-npu/src/omni_npu/layers/fused_moe/prepare_permute_unpermute_finalize.py` | 作为 MoE distribute/all_to_all/layer parallel 通信参考；MS all_to_all/all_to_allv 等价仍需新增专项。 |
| 3.2.1 - 3.2.6 | EXISTING | `omni-npu/tests/integration/distributed/test_communicator.py::TestNPUCommunicatorIntegration::*`、`::TestNPUCommunicatorMultiDevice::*` | 作为 Ascend/HCCL 设备、tensor、all_reduce/all_gather/send_recv smoke 参考。 |
| 3.1, 3.2 | EXISTING | `omni-npu/tests/unit/distributed/test_communicator.py::TestNPUCommunicatorUnit::*`；`omni-npu/tests/unit/distributed/test_layer_parallel_extensions.py::TestCommunicationOpExtensions::*`、`::TestParallelStateExtensions::*` | 作为 PT/HCCL communicator、layer parallel、pad/slice、local group 参考；MS group 复用仍需新增专项。 |
| 5.7 | EXISTING | `omni-npu/tests/unit/connector/test_llmdatadist_connector_v1.py::TestLLMDataDistConnectorV1LifeCycle::*`、`::TestPrefillConnectorScheduler::*`、`::TestDecodeConnectorScheduler::*`、`::TestDecodeConnectorWorker::*` | 作为 PD connector lifecycle、prefill/decode worker 和 async pull 行为参考。 |
| 5.7 | EXISTING | `omni-npu/tests/unit/connector/test_llmdatadist_manager_v1.py::TestLLMDataDistManager::*`、`::TestUnregisterLink::*`、`::TestUnregisterMemory::*`、`::TestFinalizeAndReinitLLMDataDist::*` | 作为 datadist link/register/pull/unregister/finalize/reinit 参考。 |
| 5.7 | EXISTING | `omni-npu/tests/unit/connector/test_utils.py::TestTPConvertor::*`、`::TestGetPStartRank::*`；`omni-npu/tests/unit/connector/test_register.py::TestSafeRegister::*` | 作为 P/D rank mapping、TP KV 重排、connector 注册参考。 |
| 1.4.2, 5.2 | EXISTING | `omni-npu/tests/unit/sample/test_topk_topp_sampler.py::*`、`test_rejection_sampler.py::*`、`test_thinking_budget_state.py::*`；`vllm/tests/samplers/` | 作为 logits 后处理和 sampler 行为参考；MS `compute_logits` 桥接需新增专项。 |
| 4.2 | EXISTING | `vllm/tests/v1/attention/test_sparse_mla_backends.py::test_sparse_backend_decode_correctness`、`::test_triton_convert_req_index_to_global_index_decode_only`、`::test_split_prefill_chunks` | 作为 sparse MLA backend 兼容参考。 |
| 4.3 | EXISTING | `vllm/tests/v1/core/test_scheduler.py::test_add_requests`、`::test_finish_request`、`::test_schedule`、`::test_schedule_partial_requests`、`::test_preempt_during_execution`、`::test_memory_leak` | 作为 scheduler 基础行为参考。 |
| 4.3, 4.6 | EXISTING | `vllm/tests/v1/core/test_scheduler_e2e.py::test_concurrent_partial_prefill`、`::test_prefix_cache_stats_is_recorded` | 作为 scheduler E2E 参考。 |
| 4.4 | EXISTING | `vllm/tests/v1/core/test_prefix_caching.py::test_prefill`、`::test_prefill_hybrid_model`、`::test_decode`、`::test_evict`、`::test_cache_blocks`、`::test_reset_prefix_cache`、`::test_kv_cache_events` | 作为 prefix cache 命中/失效行为参考。 |
| 4.5 | EXISTING | `vllm/tests/v1/core/test_kv_cache_utils.py::test_kv_cache_block`、`::test_free_kv_cache_block_queue_operations`、`::test_get_kv_cache_configs_multiple_workers`、`::test_merge_mla_spec`；`vllm/tests/v1/core/test_single_type_kv_cache_manager.py::*` | 作为 KV cache 工具和 block 管理参考。 |
| 4.6 | EXISTING | `vllm/tests/v1/e2e/test_async_scheduling.py::test_without_spec_decoding`、`::test_with_spec_decoding` | 作为 async scheduling E2E 参考，不能替代 PanguV2 MS bridge E2E。 |
| 4.7 | EXISTING | `vllm/tests/v1/e2e/test_spec_decode.py::test_mtp_correctness`、`::test_eagle_correctness`、`::test_speculators_model_integration`、`::test_ngram_and_suffix_correctness` | 作为 speculative decode 参考；若 PanguV2 MTP 不首发可降为 P1。 |
| 4.8 | EXISTING | `vllm/tests/v1/e2e/test_context_length.py::test_decoder_max_context_length_validation` | 作为上下文长度边界参考。 |
| 4.9 | EXISTING | `vllm/tests/v1/engine/test_engine_core.py::test_engine_core`、`::test_engine_core_advanced_sampling`、`::test_engine_core_concurrent_batches`、`::test_engine_core_tp` | 作为 engine core 请求生命周期参考。 |
| 4.10 | EXISTING | `vllm/tests/v1/engine/test_llm_engine.py::test_compatibility_with_skip_tokenizer_init`、`::test_parallel_sampling`、`::test_engine_metrics` | 作为 LLM engine 行为参考。 |
| 4.11, 5.5 | EXISTING | `vllm/tests/entrypoints/openai/test_basic.py::test_check_health`、`test_models.py::test_check_models`、`test_chat.py::test_single_chat_session`、`::test_chat_streaming`；`vllm/tests/v1/entrypoints/openai/test_completion.py::test_single_completion`、`::test_completion_streaming` | 作为 OpenAI API health/models/chat/completion 非流式和流式 smoke 参考。 |
| 4.11 | EXISTING | `vllm/tests/entrypoints/openai/test_openai_schema.py::test_openapi_stateless`、`test_completion_error.py::test_completion_error_non_stream`、`::test_completion_error_stream`；`vllm/tests/v1/entrypoints/openai/serving_responses/test_basic.py::test_simple_input`、`::test_streaming` | 作为 OpenAI schema、错误码、Responses API 参考。 |
| 4.12 | EXISTING | `vllm/tests/entrypoints/llm/test_generate.py::test_multiple_sampling_params`、`::test_max_model_len`；`test_chat.py::test_chat`、`::test_multi_chat`、`::test_chat_batch_failure_cleanup`；`vllm/tests/v1/entrypoints/llm/test_struct_output_generate.py::test_structured_output` | 作为 Python `LLM.generate/chat` 和结构化输出入口 smoke 参考。 |
| 4.13 - 4.18 | EXISTING | `vllm/tests/v1/engine/test_async_llm.py::test_abort`、`::test_mid_stream_cancellation`、`::test_check_health`；`test_output_processor.py::test_logprobs_processor`、`::test_stop_token`、`::test_stop_string`；`test_parallel_sampling.py::*`；`test_engine_args.py::*`；`vllm/tests/v1/core/test_async_scheduler.py::*`、`test_kv_sharing.py::*` | 作为扩展 engine、output、async、KV sharing 行为参考。 |
| 1.5.5 | EXISTING | `omni-npu/tests/integration/models/test_loader_integration.py::TestConfigLoaderIntegration::*` | 作为真实 config 文件、best practice config、model extra config 和 duplicate detection 的集成参考，迁移为 PanguV2 MS config matrix 验收。 |
| 1.5 | EXISTING | `vllm/tests/weight_loading/test_weight_loading.py`；`vllm/tests/model_executor/`；`omni-npu/tests/unit/models/test_loader.py::TestConfigLoaderUnit::*`、`test_deepseek_v3.py::*`、`test_deepseek_mtp.py::*` | 作为权重加载、config loader、model executor 行为参考；PanguV2 MS 参数映射仍需新增专项。 |
| 5.1 - 5.8 | EXISTING-REFERENCE | 上述 Engine/API/connector/sampler 测试 | 只能作为 PT/vLLM baseline 或相邻行为参考；不能替代 PanguV2 MSBridgeWrapper release gate。 |

### 新增测试设计抽象

| NEW ID | 覆盖 Checkbox | 目标仓 | 建议测试文件 | 抽象验收设计 |
|---|---|---|---|---|
| NEW-PM-IMPORT | 1.x | `ms_omni_models` | `tests/models/pangu_v2/test_import_boundary.py` | 静态检查纯模型目录不 import `torch`、`torch_npu`、`vllm`、`omni_npu`；允许 `mindspore` 和 `ms_omni_*`。 |
| NEW-PM-MLA-UNIT | 1.1.1 - 1.1.6 | `ms_omni_models` | `tests/models/pangu_v2/test_mla_components.py` | 固定 seed/config，逐模块对齐 Q/KV projection、RoPE、o_proj，记录 dtype、shape、rtol/atol/cosine。 |
| NEW-PM-MOE-UNIT | 1.2.1 - 1.2.6 | `ms_omni_models` + `ms_omni_npu` | `tests/models/pangu_v2/test_moe_components.py` | 固定 gate logits/expert weights，分别验证 gating、grouped matmul、SwiGLU、shared+routed 合并和 MoE forward。 |
| NEW-PM-MTP | 1.3.1 - 1.3.2 | `ms_omni_models` | `tests/models/pangu_v2/test_mtp.py` | 启用 `num_nextn_predict_layers`，验证 MTP forward、`spec_step_idx` 轮转和 logits。 |
| NEW-PM-WEIGHT | 1.5 | `ms_omni_models` + `ms_vllm` | `tests/models/pangu_v2/test_weight_mapping.py` | 构造最小 safetensors/内存权重迭代器，验证 stacked、expert、kv_b_proj、tie embedding、FRACTAL_NZ skip/load 策略。 |
| NEW-PM-CONFIG | 1.5.5 | `ms_omni_models` | `tests/models/pangu_v2/test_config_matrix.py` | 校验 OpenPangu V2 JSON/config 矩阵，覆盖 MLA 必需字段、低延迟/高吞吐配置、MTP/MoE/MHC 开关和 unsupported 标记。 |
| NEW-PANGU-ATTN | 1.1, 2.3 | `ms_omni_npu` | `tests/layers/attention/test_pangu_sparse_attention.py` | 直接覆盖 Pangu-specific attention layer，验证 MLA/DSA/Mome 后端选择、KV cache 接口和 metadata 字段。 |
| NEW-PANGU-PATCHES | 5.1 - 5.8 | `ms_vllm` | `tests/bridge/test_pangu_v2_patch_coverage.py` | 覆盖 Pangu V2 hybrid patch 和 `pangu_v2_moe` patch：cache/modelconfig/models_config/mome/speculative/static sink/num prompt tokens 等 patch 的启用和回退。 |
| NEW-CUSTOM-OPS | 3.3.1 - 3.3.9 | `ms_omni_npu` | `tests/custom_ops/test_pangu_v2_ops.py` | 按本地 source 明确算子组建立 MS/reference 对齐：attention fused/sink、KV scatter/update、KV RMSNorm+RoPE cache、Pangu lightning/sparse attention、Tier2 norm/RoPE/SwiGLU、MoE routing/grouped matmul/finalize、MoE dispatch/combine、all_to_all/re-routing、quant/MHC/MOME xfail。 |
| NEW-BR-DLPACK | 2.1 | `ms_vllm` | `tests/bridge/test_tensor_convert.py` | PT/MS DLPack 往返、递归结构、非连续 tensor、空/零维 tensor、共享内存可见性；禁止常规路径调用全设备同步。 |
| NEW-BR-FCTX | 2.2 | `ms_vllm` | `tests/bridge/test_forward_context_proxy.py` | 构造 fake metadata，验证惰性转换、缓存、嵌套 dataclass、restore 后 object identity。 |
| NEW-BR-KV | 2.3, 5.7 | `ms_vllm` + `ms_omni_npu` | `tests/bridge/test_kv_cache_adapter.py` | 验证 `MSAttentionAdapter` 拦截、MS view 缓存/失效、RDMA pull 后 view 可见、`free_blocks`/sleep/wake 后不读旧 view。 |
| NEW-BR-WRAPPER | 2.4, 5.1 - 5.4 | `ms_vllm` | `tests/bridge/test_ms_bridge_wrapper.py` | fake MS model 注入异常和正常 forward，验证转换顺序、`compute_logits` 独立路径、try/finally 恢复、禁用 bridge 回退。 |
| NEW-BR-SYNC | 2.5, 5.8 | `ms_vllm` | `tests/bridge/test_stream_sync.py` | 实机验证 PT→MS/MS→PT ACL Event；异常路径 event destroy；压力循环确认 hidden/logits 不读脏数据。 |
| NEW-DIST-GROUP | 3.1 | `ms_omni_npu` + `ms_vllm` | `tests/distributed/test_ms_comm_groups.py` | 从 PT ProcessGroup 创建 MS group，验证 world/tp/pp/dp/ep/local/layer group rank list、rank/world_size、proxy all_reduce/gather/scatter。 |
| NEW-DIST-SWAP | 3.1.6 - 3.1.7 | `ms_vllm` | `tests/bridge/test_distributed_swap_scope.py` | 在 wrapper scope 内 monkey patch 到 MS 通信；scope 外 KV connector/worker/sampler 仍走 PT；连续异常调用无泄漏。 |
| NEW-DIST-PANGU | 3.2.7 - 3.2.10, 5.6 | 全栈 | `tests/e2e/test_pangu_v2_distributed.py` | TP>1/EP/PP 最小配置；DCP/PCP/context parallel 若纳入首发验收则补最小配置，否则记录能力限制和 xfail/unsupported，验证 prefill+decode 输出与 PT golden 或单卡 MS golden 对齐。 |
| NEW-E2E-PANGU-BRIDGE | 5.1, 5.2 | 全栈 | `tests/e2e/test_pangu_v2_ms_bridge_smoke.py` | `ms_hybrid_models=<PanguV2>` 下跑一次 prefill+decode，验证 MS forward、`compute_logits`、sampler/output processor 后续仍接收 PT tensor。 |
| NEW-E2E-BRIDGE-FALLBACK | 5.3, 5.4 | `ms_vllm` | `tests/e2e/test_ms_bridge_fallback.py` | 覆盖 bridge 关闭、插件缺失、MS 模型初始化失败、权重加载失败；验证 PT runtime 不被污染，后续 PT 请求可执行或明确 fail-fast。 |
| NEW-E2E-OPENAI-MS | 5.5, 4.11 | 全栈 | `tests/e2e/test_pangu_v2_openai_ms.py` | OpenAI `/health`、`/v1/models`、chat/completions 非流式/流式，对比 PT baseline schema、错误码、usage 字段。 |
| NEW-E2E-LLM-MS | 4.12, 5.1, 5.2 | 全栈 | `tests/e2e/test_pangu_v2_llm_ms.py` | Python `LLM.generate/chat` smoke，覆盖 batch、多采样参数、logprobs、stop、结构化输出最小路径。 |
| NEW-E2E-PD-KV-MS | 5.7, 4.4, 4.5, 4.18 | 全栈 | `tests/e2e/test_pangu_v2_pd_kv_ms.py` | 1P1D 或最小 PD smoke，覆盖 RDMA KV transfer、ZMQ ACK、MS KV view invalidate、`free_blocks` 后不读旧 view。 |
| NEW-ENGINE-MS-REGRESSION | 4.3 - 4.18 | `ms_vllm` | `tests/engine/test_ms_hybrid_regression.py` | 把 scheduler/prefix/KV/engine/output/async 关键 tests 参数化到 `ms_hybrid_models`，形成 MS bridge 回归子集，而不是只复用 PT 测试。 |
| NEW-SAFETY-GATE | 5.8 | 全栈 | `tests/safety/test_ms_bridge_release_gate.py` | 汇总 DLPack 生命周期、stream event、swap 泄漏、scheduler 清理、unsupported 能力清单和 skip/xfail 证据。 |

### 非现有测试用例抽象结构

`NEW-*` 用例不是从现有 pytest 逐条复制，而是在目标仓建立新的最小可执行验收。每个新增测试文件至少包含四类内容：输入构造、PT/reference 结果、MS/Ascend 待测路径、证据化断言。无硬件、无权重或能力未实现时只能 `skip` / `xfail`，且必须写明原因。

```python
import pytest


@pytest.fixture
def pangu_v2_small_config():
    """构造最小 PanguV2 配置，覆盖目标算子需要的 hidden/head/expert/cache 字段。"""


@pytest.fixture
def deterministic_inputs(pangu_v2_small_config):
    """固定 seed、dtype、shape，返回 PT/MS 可复用的输入张量和 metadata。"""


def run_reference(...):
    """PT 原实现、numpy 手写 reference，或现有 omni-npu/vllm baseline。"""


def run_mindspore_path(...):
    """调用 ms_omni_models / ms_omni_npu / ms_vllm 的待测路径。"""


def assert_close_or_status(actual, expected, *, case_id, rtol, atol):
    """记录 case_id、shape、dtype、容差；数值不适用时检查 skip/xfail 状态。"""
```

`NEW-CUSTOM-OPS` 额外使用 `op-analysis.md` 作为 API 候选索引，但最终纳入 3.3 的算子必须满足两类条件之一：PanguV2 / omni-npu 首发路径实际调用，或迁移计划明确列为 release gate / unsupported 风险。测试入口建议保持一个文件内按行为组拆分，而不是按 API 机械拆成几十个文件。

```python
# tests/custom_ops/test_pangu_v2_ops.py

def test_attention_fused_sink_matches_reference():
    """3.3.1: fused/sink/pioneer attention；校验 prefill/decode 输出和 metadata。"""


def test_kv_cache_scatter_update_matches_reference():
    """3.3.2: PA KV cache scatter/update；校验 slot/block 写入、重复 index、空更新。"""


def test_kv_rmsnorm_rope_cache_matches_reference():
    """3.3.3: KV RMSNorm + RoPE + cache 写入；优先 bf16 非量化路径。"""


def test_pangu_lightning_sparse_attention_matches_reference():
    """3.3.4: lightning/sparse attention；未启用配置时记录 skip 原因。"""


def test_norm_rope_swiglu_components_match_reference():
    """3.3.5: RMSNorm/add RMSNorm/RoPE/SwiGLU 基础组件数值对齐。"""


def test_moe_local_routing_grouped_matmul_matches_reference():
    """3.3.6: gating/init routing/grouped matmul/finalize routing 顺序和数值。"""


def test_moe_distribute_dispatch_combine_matches_reference():
    """3.3.7: distribute dispatch/combine；单卡用 fake group，多卡用 HCCL 实机。"""


def test_all_to_all_rerouting_matches_reference_or_xfail():
    """3.3.8: all_to_all_single/re-routing；MS 等价缺失时 xfail 并记录 EP/MoE 影响。"""


@pytest.mark.xfail(reason="quant/custom dtype/MHC/MOME not in bf16 release gate")
def test_quant_mhc_mome_status_is_recorded():
    """3.3.9: 量化、自定义 dtype、MHC/MOME 只做状态和替代路径记录。"""
```

其他 `NEW-*` 用例按责任边界拆到对应目标仓，函数级入口建议如下。

```python
# tests/models/pangu_v2/test_import_boundary.py

def test_pure_model_import_boundary_has_no_pt_or_vllm_dependency():
    """NEW-PM-IMPORT: 纯模型目录不直接 import torch/torch_npu/vllm/omni_npu。"""
```

```python
# tests/models/pangu_v2/test_mla_components.py

def test_q_projection_path_matches_pt_reference():
    """NEW-PM-MLA-UNIT: q_a_proj/layernorm/q_b_proj 数值对齐。"""


def test_kv_projection_and_rope_match_pt_reference():
    """NEW-PM-MLA-UNIT: kv_a_proj、kv_b_proj、RoPE 应用和 shape/layout 对齐。"""


def test_mla_prefill_decode_small_cases_match_reference():
    """NEW-PM-MLA-UNIT: 小 batch prefill/decode 输出与 PT/reference 对齐。"""
```

```python
# tests/models/pangu_v2/test_moe_components.py

def test_moe_gating_topk_matches_pt_reference():
    """NEW-PM-MOE-UNIT: topk_weights/topk_ids/e_score_correction_bias 对齐。"""


def test_moe_expert_weight_mapping_and_grouped_compute_match_reference():
    """NEW-PM-MOE-UNIT: expert 权重、grouped matmul、SwiGLU 和 down_proj 对齐。"""


def test_moe_forward_shared_and_routed_experts_match_reference():
    """NEW-PM-MOE-UNIT: shared expert + routed expert 合并路径对齐。"""
```

```python
# tests/models/pangu_v2/test_mtp.py

def test_mtp_layer_forward_matches_reference():
    """NEW-PM-MTP: enorm/hnorm/eh_proj/mtp_block 输出对齐。"""


def test_mtp_compute_logits_uses_spec_step_idx():
    """NEW-PM-MTP: 多步 speculative logits 与 spec_step_idx 轮转正确。"""
```

```python
# tests/models/pangu_v2/test_weight_mapping.py

def test_stacked_params_mapping_matches_pt_loader():
    """NEW-PM-WEIGHT: QKV/gate_up stacked mapping、shape、dtype、切片策略对齐。"""


def test_expert_params_mapping_matches_pt_loader():
    """NEW-PM-WEIGHT: MoE expert 权重分发到各 expert 的规则对齐。"""


def test_kv_b_proj_split_and_fractal_nz_policy_are_explicit():
    """NEW-PM-WEIGHT: kv_b_proj 分解正确；FRACTAL_NZ 走显式 ND 加载或 xfail。"""
```

```python
# tests/models/pangu_v2/test_config_matrix.py

def test_pangu_v2_required_mla_config_fields_are_validated():
    """NEW-PM-CONFIG: qk_nope/qk_rope/v_head_dim/kv_lora_rank 等必需字段校验。"""


def test_config_matrix_records_moe_mtp_mhc_quant_support_status():
    """NEW-PM-CONFIG: MoE/MTP/MHC/量化开关支持状态和 unsupported 原因可追踪。"""
```

```python
# tests/layers/attention/test_pangu_sparse_attention.py

def test_pangu_attention_backend_selection_matches_config():
    """NEW-PANGU-ATTN: MLA/DSA/Mome/sparse 后端选择和 fallback 规则正确。"""


def test_pangu_attention_kv_cache_and_metadata_contract():
    """NEW-PANGU-ATTN: KV cache、block table、slot mapping、seq lens 字段契约稳定。"""
```

```python
# tests/bridge/test_pangu_v2_patch_coverage.py

def test_required_pangu_v2_patches_are_registered():
    """NEW-PANGU-PATCHES: cache/modelconfig/mome/speculative/static sink 等 patch 已注册。"""


def test_patch_enable_disable_does_not_pollute_pt_path():
    """NEW-PANGU-PATCHES: bridge 禁用或失败后 PT 原路径行为不被污染。"""
```

```python
# tests/bridge/test_tensor_convert.py

def test_tensor_torch_ms_dlpack_roundtrip_shares_memory():
    """NEW-BR-DLPACK: PT/MS DLPack 往返、共享内存可见性和 dtype/shape 保持。"""


def test_tensor_convert_handles_nested_and_non_contiguous_inputs():
    """NEW-BR-DLPACK: dict/list/tuple 递归转换；非连续 tensor 走 safe contiguous。"""
```

```python
# tests/bridge/test_forward_context_proxy.py

def test_forward_context_proxy_lazily_converts_tensor_fields():
    """NEW-BR-FCTX: attn_metadata/dp_metadata tensor 字段按需 DLPack 转换并缓存。"""


def test_forward_context_restore_preserves_original_object_identity():
    """NEW-BR-FCTX: try/finally 后原始 forward_context 字段和对象 identity 恢复。"""
```

```python
# tests/bridge/test_kv_cache_adapter.py

def test_ms_attention_adapter_intercepts_kv_cache_binding():
    """NEW-BR-KV: bind_kv_cache 写入被 adapter 接管，MS view 延迟创建。"""


def test_kv_cache_views_invalidate_after_rdma_free_sleep_wake():
    """NEW-BR-KV: RDMA pull/free_blocks/sleep/wake 后旧 MS view 不再被读取。"""
```

```python
# tests/bridge/test_ms_bridge_wrapper.py

def test_wrapper_forward_converts_inputs_context_distributed_and_outputs():
    """NEW-BR-WRAPPER: 输入转换、forward_context、distributed swap、输出转换完整编排。"""


def test_wrapper_restores_state_on_forward_exception():
    """NEW-BR-WRAPPER: MS forward 抛异常后 forward_context/distributed/stream 状态恢复。"""


def test_compute_logits_path_is_independent_from_forward_context():
    """NEW-BR-WRAPPER: compute_logits 只做 tensor 转换和同步，不依赖 forward_context。"""
```

```python
# tests/bridge/test_stream_sync.py

def test_acl_event_sync_pt_to_ms_and_ms_to_pt_on_real_ascend():
    """NEW-BR-SYNC: PT stream -> MS stream -> PT stream 的 ACL Event 顺序可观测。"""


def test_acl_event_destroy_and_exception_path_has_no_leak():
    """NEW-BR-SYNC: 异常路径 event destroy、empty_cache 和资源释放可追踪。"""
```

```python
# tests/distributed/test_ms_comm_groups.py

def test_create_ms_groups_from_pt_process_groups():
    """NEW-DIST-GROUP: world/tp/pp/dp/ep/local/layer group rank list 与 PT 一致。"""


def test_ms_group_proxy_collectives_match_pt_reference():
    """NEW-DIST-GROUP: all_reduce/all_gather/reduce_scatter 结果与 PT/HCCL baseline 对齐。"""
```

```python
# tests/bridge/test_distributed_swap_scope.py

def test_distributed_swap_scope_only_affects_ms_forward():
    """NEW-DIST-SWAP: wrapper scope 内走 MS proxy，scope 外 KV connector/worker/sampler 走 PT。"""


def test_distributed_swap_restores_after_nested_or_failed_calls():
    """NEW-DIST-SWAP: 连续、嵌套、异常调用后模块函数无泄漏。"""
```

```python
# tests/e2e/test_pangu_v2_distributed.py

def test_pangu_v2_tp2_prefill_decode_matches_single_card_or_pt_golden():
    """NEW-DIST-PANGU: TP>1 最小 E2E 输出与单卡 MS 或 PT golden 对齐。"""


def test_pangu_v2_ep_pp_or_context_parallel_status_is_recorded():
    """NEW-DIST-PANGU: EP/PP/DCP/PCP 纳入则跑最小配置，否则记录 xfail/unsupported。"""
```

```python
# tests/e2e/test_pangu_v2_ms_bridge_smoke.py

def test_single_card_prefill_decode_with_ms_bridge():
    """NEW-E2E-PANGU-BRIDGE: ms_hybrid_models=PanguV2 下完成 prefill + decode。"""


def test_compute_logits_sampler_output_processor_contract():
    """NEW-E2E-PANGU-BRIDGE: MS logits 转回 PT 后 sampler/output processor 无感知。"""
```

```python
# tests/e2e/test_ms_bridge_fallback.py

def test_bridge_disabled_uses_original_pt_runtime():
    """NEW-E2E-BRIDGE-FALLBACK: 未启用 bridge 时 PT path 行为与迁移前一致。"""


def test_bridge_init_or_weight_load_failure_is_fail_fast_or_clean_fallback():
    """NEW-E2E-BRIDGE-FALLBACK: 初始化/权重失败不污染后续 PT runtime。"""
```

```python
# tests/e2e/test_pangu_v2_openai_ms.py

def test_openai_health_models_chat_completion_smoke_with_ms_bridge():
    """NEW-E2E-OPENAI-MS: /health、/v1/models、chat/completions 基础 smoke。"""


def test_openai_streaming_and_error_schema_match_pt_baseline():
    """NEW-E2E-OPENAI-MS: 流式响应、错误码、usage/schema 与 PT baseline 兼容。"""
```

```python
# tests/e2e/test_pangu_v2_llm_ms.py

def test_llm_generate_chat_smoke_with_ms_bridge():
    """NEW-E2E-LLM-MS: Python LLM.generate/chat 覆盖 batch、多采样参数、stop。"""


def test_llm_logprobs_and_structured_output_minimal_path():
    """NEW-E2E-LLM-MS: logprobs、结构化输出最小路径不破坏。"""
```

```python
# tests/e2e/test_pangu_v2_pd_kv_ms.py

def test_pd_kv_transfer_ms_view_sees_rdma_written_cache():
    """NEW-E2E-PD-KV-MS: 1P1D 下 RDMA 写 PT buffer 后 MS KV view 可见。"""


def test_pd_free_blocks_invalidates_ms_kv_views():
    """NEW-E2E-PD-KV-MS: free_blocks 后 adapter 不读取旧 KV view。"""
```

```python
# tests/engine/test_ms_hybrid_regression.py

def test_scheduler_prefix_kv_engine_core_regression_with_ms_hybrid():
    """NEW-ENGINE-MS-REGRESSION: scheduler/prefix/KV/engine core 参数化到 ms_hybrid_models。"""


def test_output_async_parallel_sampling_regression_with_ms_hybrid():
    """NEW-ENGINE-MS-REGRESSION: output processor、async、parallel sampling 回归子集。"""
```

```python
# tests/safety/test_ms_bridge_release_gate.py

def test_release_gate_requires_p0_evidence_records():
    """NEW-SAFETY-GATE: P0/P1 打勾必须有命令、commit、环境、结果和归因。"""


def test_unsupported_skip_xfail_entries_have_reason_owner_and_scope():
    """NEW-SAFETY-GATE: unsupported/skip/xfail 必须写明能力、范围、owner 和补齐计划。"""


def test_runtime_state_recovery_after_failure_scenarios():
    """NEW-SAFETY-GATE: DLPack、stream event、distributed swap、scheduler 清理异常恢复。"""
```

`NEW-*` 用例打勾前必须在验收证据中记录：测试文件、case id、输入规模、dtype、是否实机 HCCL、reference 来源、容差、skip/xfail 原因和失败归因。

---

## 迁移优先级路线图

优先级定义：

- `P0`：release gate。失败则不能认为 PanguV2 MindSpore 核心推理链路可发布；只能用明确 skip/xfail 记录阻塞原因。
- `P1`：重要能力。可以阶段性限制发布，但必须有替代路径、owner 和补齐计划。
- `P2`：覆盖增强。用于长稳、性能、更多 dtype/batch/seq、观测诊断和报表自动化。

### Phase 1 — 核心计算 + 桥接 (P0，阻塞项)

| 层级 | 维度 | Checkbox | 描述 | 数量 |
|---|---|---|---|---|
| Level 1 | Pure Model | ⬜ 1.1.1 - 1.1.10 | MLA Attention 1:1 复刻 | 10 |
| Level 1 | Pure Model | ⬜ 1.2.1 - 1.2.6, 1.4.1 - 1.4.2 | MoE + Embedding 复刻 | 8 |
| Level 2a | Custom Ops | ⬜ 3.3.1 - 3.3.6 | P0 自定义算子 / Ascend kernel 等价 | 6 |
| Level 2 | Bridge | ⬜ 2.1.1 - 2.1.8 | DLPack Tensor 转换 | 8 |
| Level 2 | Bridge | ⬜ 2.2.1 - 2.2.5, 2.3.1 - 2.3.5 | forward_context 代理 + KV cache 适配 | 10 |
| Level 2 | Bridge | ⬜ 2.4.1 - 2.4.4 | MSBridgeWrapper 核心 | 4 |
| Level 2 | Bridge | ⬜ 2.5.1 - 2.5.6 | 多流同步 + 内存/异常恢复 | 6 |
| Level 1+2 | Pure Model + Bridge | ⬜ 1.5.1 - 1.5.6 | 权重加载桥接 | 6 |
| Integration 1 | Pure Model → Bridge | ⬜ 5.1 - 5.4, 5.8 | 模型+桥接 E2E、回退、安全分析 | 5 |

### Phase 2 — 引擎 + 分布式基础 (P0)

| 层级 | 维度 | Checkbox | 描述 | 数量 |
|---|---|---|---|---|
| Level 2 | Distributed | ⬜ 3.2.1 - 3.2.6 | MindSpore Ascend/HCCL 基础 smoke | 6 |
| Level 2 | Distributed | ⬜ 3.1.1 - 3.1.7 | HCCL 复用 + MS 通信组 | 7 |
| Level 2a | Custom Ops | ⬜ 3.3.7 - 3.3.8 | MoE dispatch/combine + all_to_all/re-routing | 2 |
| Level 3 | Engine | ⬜ 4.1, 4.3 - 4.12 | 核心引擎 + API 入口 | 11 |
| Integration 2 | 全栈 | ⬜ 5.5 - 5.6 | API smoke + TP>1 全栈 E2E | 2 |

### Phase 3 — 分布式并行 + 扩展 (P1)

| 层级 | 维度 | Checkbox | 描述 | 数量 |
|---|---|---|---|---|
| Level 2 | Distributed | ⬜ 3.2.7 - 3.2.10 | EP/PP + DCP/PCP/context parallel 能力限制确认 + 分布式模型 E2E | 4 |
| Level 2a | Custom Ops | ⬜ 3.3.9 | 量化算子占位，默认 unsupported/xfail | 1 |
| Level 3 | Engine | ⬜ 4.2, 4.13 - 4.18 | 扩展引擎功能 | 7 |
| Level 1 | Pure Model | ⬜ 1.3.1 - 1.3.2 | MTP 模块 | 2 |
| Integration 2 | 全栈 | ⬜ 5.7 | PD 分离 smoke | 1 |

---

## 进度统计

| 维度 | 总数 | 已通过 | 进度 |
|---|---|---|---|
| Pure Model | 26 | 0 | 0% |
| Bridge | 28 | 0 | 0% |
| Custom Ops / Ascend Kernels | 9 | 0 | 0% |
| Distributed | 17 | 0 | 0% |
| Engine | 18 | 0 | 0% |
| Integration & Safety | 8 | 0 | 0% |
| **总计** | **106** | **0** | **0%** |

> 注：前置环境清单 16 项不计入测试 checkbox 总数。

---

## 关键覆盖分析

### 测试层级与执行顺序

测试应按 **3 层 + 2 集成** 的结构逐级执行，每层可以独立推进，但下层通过后上层结果才可信：

```
 Level 1: ms_omni_models (纯 MS 模型)
   └── 验证模型 forward 数学正确性
   └── 纯 MS 环境，与 PT reference 对比 (cosine sim > 0.999)
   └── 不需要 Bridge / vLLM

 Level 2a: ms_omni_npu 组件 (MS Ascend 算子 / Comm Group / HCCL)
   └── 验证自定义算子 / 算子组合 / 通信和 NPU 能力
   └── 独立单元测试

 Level 2b: ms_vllm Bridge (DLPack / MSBridgeWrapper / forward_context / KV adapter)
   └── 验证桥接原语和作用域恢复
   └── 独立单元测试

 Level 3: ms_vllm 引擎 (Scheduler / KV Cache / Engine Core)
   └── 验证引擎调度逻辑
   └── 有 vLLM 现成测试参考

 Integration 1: ms_omni_models → ms_vllm Bridge → ms_omni_npu (模型 + 桥接 + NPU 能力)
   └── MSBridgeWrapper 加载模型
   └── forward_context 代理 + KV cache 注入
   └── 权重加载端到端
   └── 走 PT 管线 forward

 Integration 2: 全栈集成 (ms_omni_models → ms_vllm → ms_omni_npu)
   └── LLM("PanguV2") 完整推理链路
   └── 含多卡 TP/PP/EP
   └── 最终验收
```

### 已有参考测试可复用/迁移
- MLA Attention 数学正确性：基础算子组合验证
- 分布式通信：HCCL all_reduce/all_gather/send_recv
- vLLM 引擎：Scheduler / KV Cache / Engine Core（现成 vLLM 测试）

### 目标仓新增缺口

| 测试层级 | 缺口 | 项数 | 负责仓 |
|---|---|---|---|
| Level 1 | 纯 MS 模型 1:1 复刻验证（MLA/MoE/Embedding/Logits/MTP） | 26 | `ms_omni_models` |
| Level 2a | 自定义算子 / Ascend kernels | 9 | `ms_omni_npu` |
| Level 2b | DLPack tensor 转换 | 8 | `ms_vllm` |
| Level 2 | HCCL 句柄复用 + MS 通信组 | 7 | `ms_omni_npu` |
| Level 2b | MSBridgeWrapper 编排 | 4 | `ms_vllm` |
| Level 2b | forward_context 代理 | 5 | `ms_vllm` |
| Level 2b | KV cache property 代理 | 5 | `ms_vllm` + `ms_omni_npu` |
| Level 2b | 多流同步 (ACL Event) | 6 | `ms_vllm` |
| Level 2+3 | 分布式并行（TP>1/EP/PP + DCP/PCP/context parallel 能力限制确认 + all-to-all） | 10 | `ms_omni_npu` + `ms_vllm` |
| Integration 1 | 权重加载桥接 | 6 | `ms_omni_models` + `ms_vllm` |
| Integration 1+2 | 端到端集成测试 | 5.1 - 5.8，共 8 项 | 全栈 |

### 建议执行策略

```
Phase 1 (P0): 环境 smoke → Level 2a(Custom Ops) → Level 1(复刻) → Level 2b(Bridge) → Integration 1(模型+桥接)
Phase 2 (P0): Level 2a(Distributed smoke/group) → Level 3(Engine) → API/TP E2E
Phase 3 (P1): EP/PP/PD/MTP 扩展，DCP/PCP/context parallel 若纳入首发验收则补最小配置，否则记录能力限制和 unsupported/xfail → Integration 2(全栈增强)
```

---

## 验收证据与失败记录模板

每个 P0/P1 checkbox 打勾前，必须能追溯到测试命令和证据。无 Ascend/HCCL/模型权重时只能 `skip`；功能尚未实现只能 `xfail`；代码异常不能用 `skip` 掩盖。

| 字段 | 内容 |
|---|---|
| Case ID | 例如 `5.1` / `NEW-BR-SYNC` / `NEW-E2E-PANGU-BRIDGE` |
| 优先级 | `P0` / `P1` / `P2` |
| 引用测试 | `EXISTING` test node 或 `NEW` 测试设计 ID |
| 执行命令 | 完整命令、工作目录、必要环境变量 |
| 代码版本 | repo、branch、commit |
| 环境信息 | 机器型号、NPU 数量、driver、CANN、MindSpore、Python |
| 输入配置 | model、dtype、batch、seq、tp/pp/ep/cp、seed |
| 期望结果 | 明确 pass 条件、rtol/atol/cosine、schema 或资源释放标准 |
| 实际结果 | 返回码、pass/fail/skip/xfail、错误日志、异常栈 |
| 归因分类 | 环境 / 代码 / 数据 / 第三方依赖 / 已知 unsupported |
| 处理结论 | pass / fail / skip / xfail / block |
| 后续动作 | owner、修复 PR、复测命令 |

---

## 使用说明

1. **每个 checkbox 对应一个具体的测试验收点**
2. **迁移方法**：找到原 test 或用混跑方案设计新测试 → 用 MindSpore API 重写 → 在 Ascend NPU 上运行通过 → `⬜` 改为 `✅`
3. **数学正确性基准**：保留 PyTorch reference，用 `ms.ops.allclose` 或 cosine sim 对比
4. **测试层级**：按 Level 1 → Level 2 → Level 3 → Integration 1 → Integration 2 逐级推进
5. **先 Phase 1 → Phase 2 → Phase 3**，按优先级逐步推进
6. **代码仓映射**：
   - Pure Model → `ms_omni_models`
   - Bridge 编排 → `ms_vllm`
   - Distributed 通信能力 → `ms_omni_npu`，distributed swap 作用域 → `ms_vllm`
   - Engine/API → `ms_vllm`

