# 调试归档: test_instance_norm_model_num_dim_1_npu

**日期**: 2026-04-07
**状态**: 进行中 (CPU fallback 已实现，待验证)
**远程服务器**: root@192.168.9.116

---

## 问题概述

测试 `test_instance_norm_model_num_dim_1_npu` 在 NPU 上运行时出现数值精度错误。该测试是 PyTorch 的 InstanceNorm1d expanded weights 测试套件的一部分。

### 错误现象
```
Mismatched elements: 1000 / 1000 (100.0%)
AssertionError: The values for attribute grad_input do not match
```

---

## 根因分析

### 问题定位

问题发生在 `instance_norm_expanded_weights` 将输入从 `(b, c, spatial)` 重塑为 `(1, b*c, spatial)` 后，调用 `native_batch_norm_backward` 并传入外部计算的 mean/variance 时。

**验证结果:**
1. CPU `native_batch_norm_backward` 配合手动统计值: 正常 (diff=1.6e-07)
2. NPU 正常 `instance_norm` 反向传播: 正常 (diff=3.3e-07)
3. NPU `native_batch_norm_backward` 配合手动统计值且 batch_size=1: **失败** (diff=2.84)

### 技术根因

NPU 的 `BNTrainingReduceGrad` 操作（训练模式反向传播使用）无法正确处理 batch_size=1 时外部传入的 mean/variance。原因如下：

1. 正常的 batch norm 训练中，mean/var 从当前批次计算
2. 当 batch_size=1 时，单个样本的统计值没有意义
3. `instance_norm_expanded_weights` 手动计算 mean/var 并作为参数传入
4. NPU 操作假设统计值是内部计算的，无法正确处理这种边界情况的外部统计值

**调用链路:**
```
instance_norm_expanded_weights.backward()
  ↓ 重塑输入 (b, c, ...) → (1, b*c, ...)
  ↓ 手动计算 mean/var
native_batch_norm_backward(train=True, save_mean=手动值, save_invstd=手动值)
  ↓ self.size(0) == 1
BNTrainingReduceGrad  ← 此处产生错误结果
```

---

## 已实现的修复

### 修改的文件

1. `third_party/op-plugin/op_plugin/ops/aclops/BatchNormBackwardKernelNpu.cpp` (第 178-215 行)
2. `third_party/op-plugin/op_plugin/ops/opapi/BatchNormBackwardKernelNpuOpApi.cpp` (第 32-69 行)

### 修复策略

当 `train=True && batch_size==1` 时，回退到 CPU 实现：

```cpp
// 当训练模式下 batch size 为 1 时，回退到 CPU 实现。
// 原因: NPU 的 BNTrainingReduceGrad 操作无法正确处理 batch size 为 1 时的
// 外部计算 mean/variance，而 instance_norm_expanded_weights 会将输入
// 从 (b, c, ...) 重塑为 (1, b*c, ...)，导致此问题。
if (train && self.size(0) == 1) {
    // 将所有张量转移到 CPU
    at::Tensor grad_out_cpu = grad_out.to(at::kCPU);
    at::Tensor self_cpu = self.to(at::kCPU);
    // ... 其他张量同理

    // 调用 CPU 实现
    auto result_cpu = at::native_batch_norm_backward(...);

    // 将结果转移回 NPU
    return std::make_tuple(grad_input, grad_weight, grad_bias);
}
```

---

## 待验证事项

1. **重新编译 torch_npu** 在远程服务器上
2. **运行测试** 验证修复:
   ```bash
   cd /home/lch/work && source env_ms.sh && python /home/lch/code/pytorch/test/test_expanded_weights.py -v -k test_instance_norm_model_num_dim_1_npu
   ```
3. **添加调试日志** 确认 fallback 代码路径被执行
4. **隔离测试 CPU fallback** 验证正确性

---

## 未解决问题

- [ ] 验证 fallback 代码是否真正执行（需添加调试日志）
- [ ] 在远程服务器重新编译后测试
- [ ] 确认无 segfault 发生
- [ ] 确认数值正确性

---

## 测试复现命令

```bash
# 在远程服务器上
cd /home/lch/work && source env_ms.sh
python /home/lch/code/pytorch/test/test_expanded_weights.py -v -k test_instance_norm_model_num_dim_1_npu
```

## 编译命令

```bash
# 在远程服务器上
docker exec -it lch_test bash -c 'cd /home/lch/work/torch_npu && bash ci/build.sh --python=3.10'
```

---

## 相关代码路径

### PyTorch 侧
- `/root/miniconda3/envs/lch_py310/lib/python3.10/site-packages/torch/nn/utils/_expanded_weights/instance_norm_expanded_weights.py`

### torch_npu 侧
- `third_party/op-plugin/op_plugin/ops/aclops/BatchNormBackwardKernelNpu.cpp`
- `third_party/op-plugin/op_plugin/ops/opapi/BatchNormBackwardKernelNpuOpApi.cpp`

---

## 经验总结

1. NPU batch norm 反向传播对外部传入的统计值存在限制
2. batch_size=1 是需要特殊处理的边界情况
3. CPU fallback 是解决边界情况的有效方案
4. 需要验证张量在 CPU 和 NPU 之间转移的正确性
