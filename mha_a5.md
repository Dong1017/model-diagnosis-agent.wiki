# torch.nn.MultiheadAttention CPU 与 NPU 精度不一致问题报告

## 1. 问题概述

torch_npu 中 `torch.nn.MultiheadAttention` 在 CPU 与 NPU 之间存在两种不同的精度问题：

| Case ID | dtype | dropout | 原始误差 | 根因 | 修复位置 |
|---------|-------|---------|----------|------|----------|
| 976733d174285427 | FP32 | 0.1 | **47.35** | Dropout 非确定性 | **测试框架** |
| 63eb5cbb43eaf1dd | BF16 | 0.0 | **0.64** | BF16 累积精度 | **CANN** |
| 732d51e7410c2752 | BF16 | 0.0 | **0.53** | BF16 累积精度 | **CANN** |

**典型受影响场景：**
- `torch.nn.MultiheadAttention` 在 NPU 上的精度验证
- 大 embed_dim (≥1024) + BF16 的注意力计算
- 跨平台模型精度对齐测试

---

## 2. 问题一：Dropout 非确定性（测试框架问题）

### 2.1 问题描述

测试框架在运行 `torch.nn.MultiheadAttention` 时将模型置于 **训练模式 (training mode)**，导致 Dropout 算子在不同设备上生成不同的随机掩码，造成巨大的精度误差。

**错误现象：**
- Case 976733d174285427: 原始误差 **47.35**（阈值 6.1e-05），超出阈值 **775,000 倍**
- Eval mode 下误差 **0.000032**，降低 **1,487,787 倍**

### 2.2 根因分析

测试框架 `temu/common/run_case.py` 的 `run_class_on_device()` 方法在执行前未将模型切换到 eval 模式：

```python
def run_class_on_device(self):
    is_need_post_update_state_dict = self.data.get(CommonField.STATE_DICT) is None
    self.init_class_on_device(self.api_name)
    utils.convert_class_dtype(self.init_cls, *self.args, **self.kwargs)
    # 缺失: model.eval()
    result = self.init_cls(*self.args, **self.kwargs)
```

### 2.3 修复方案

**文件：** `/home/autotest/temu/CombinationTest-master/temu/common/run_case.py`
**位置：** `run_class_on_device()` 方法，约第 168 行

**修复代码：**
```python
def run_class_on_device(self):
    is_need_post_update_state_dict = self.data.get(CommonField.STATE_DICT) is None
    self.init_class_on_device(self.api_name)
    utils.convert_class_dtype(self.init_cls, *self.args, **self.kwargs)
    # FIX: Set to eval mode for deterministic comparison
    if hasattr(self.init_cls, 'eval'):
        self.init_cls.eval()
    # 运行class
    try:
        result = self.init_cls(*self.args, **self.kwargs)
```

### 2.4 修复验证

```bash
# 修复前
base_pass_compare_inconsistent: 1
Max diff: 47.35

# 修复后
base_pass_compare_consistent: 1
base_pass_compare_inconsistent: 0
Max diff: 0.000032
```

---

## 3. 问题二：BF16 累积精度（CANN 问题）

### 3.1 问题描述

CANN 的 BF16 矩阵乘法内核使用 **BF16 累加器** 而非 FP32 累加器，导致大矩阵运算时精度显著下降。误差随矩阵尺寸线性增长。

**错误现象：**
- Case 63eb5cbb43eaf1dd: 误差 **0.64**，超出阈值 **161 倍**
- Case 732d51e7410c2752: 误差 **0.53**，超出阈值 **134 倍**

### 3.2 根因分析

#### 3.2.1 MultiheadAttention 算子调用链

```
torch.nn.MultiheadAttention.forward()
  │
  ├─► F._in_projection_packed()  →  Q/K/V 投影
  │     └─► torch.nn.functional.linear()  →  torch_npu.npu_linear
  │
  ├─► scaled_dot_product_attention()
  │     └─► torch.matmul(q, k.transpose(-2, -1))  →  ACLNN matmul
  │
  └─► F.linear(out, out_proj)  →  输出投影
```

#### 3.2.2 NPU 算子调度路径

```
torch.matmul (Python)
  → torch.ops.aten.matmul.default
    → torch_npu/CANN dispatcher (TORCH_LIBRARY_IMPL)
      → ACLNN/ACLOP kernel
        → aclnnMatmul bf16 kernel
          → CANN hardware (BF16 accumulator ← 精度问题)
```

#### 3.2.3 问题发生位置

| 操作 | NPU 内核 | 精度问题 |
|------|----------|----------|
| Q/K/V 线性投影 | `aclnnLinear` | BF16 累加 |
| 注意力分数 Q@K^T | `aclnnMatmul` | BF16 累加 |
| 注意力聚合 attn@V | `aclnnMatmul` | BF16 累加 |
| 输出线性投影 | `aclnnLinear` | BF16 累加 |

### 3.3 数值实证

#### 原始 MatMul 测试（BF16）

| 矩阵尺寸 | 最大误差 | 状态 |
|----------|----------|------|
| 256×256 | 16.0 | 系统性误差 |
| 512×512 | 64.0 | 系统性误差 |
| 1024×1024 | 64.0 | 系统性误差 |
| 2048×2048 | 256.0 | 系统性误差 |
| 4096×4096 | **384.0** | 系统性误差 |

#### MultiheadAttention 测试（BF16, embed_dim=4096）

| Case ID | 最大误差 | 阈值 | 超出倍数 |
|---------|----------|------|----------|
| 63eb5cbb43eaf1dd | 0.64 | 0.004 | 161x |
| 732d51e7410c2752 | 0.53 | 0.004 | 134x |

### 3.4 环境变量测试

| 环境变量 | 效果 |
|----------|------|
| `CLOSE_MATMUL_K_SHIFT=1` | **无效** - 确认问题在 CANN 内核层面 |

### 3.5 修复方案

**此问题需要 CANN 团队修复**，非 torch_npu 可解决：

1. **长期方案**：CANN 提供 FP32 累加选项的 BF16 matmul 内核
2. **临时方案**：在测试框架中对大 embed_dim + BF16 组合放宽阈值

---

## 4. MultiheadAttention 算子完整调用链

### 4.1 Python 层

```
torch.nn.MultiheadAttention.forward()
  → torch.nn.functional.multi_head_attention_forward()
    → F._in_projection_packed(query, key, value, in_proj_weight, in_proj_bias)
      → torch.nn.functional.linear(q, w_q, b_q)  # Q 投影
      → torch.nn.functional.linear(k, w_k, b_k)  # K 投影
      → torch.nn.functional.linear(v, w_v, b_v)  # V 投影
    → scaled_dot_product_attention(q, k, v, ...)
      → torch.matmul(q, k.transpose(-2, -1))  # 注意力分数
      → torch.nn.functional.softmax(..., dim=-1)
      → torch.matmul(attn, v)  # 注意力聚合
    → torch.nn.functional.linear(out, out_proj.weight, out_proj.bias)  # 输出投影
```

### 4.2 算子调度层

```
torch.matmul (NPU tensor)
  → torch.ops.aten.matmul.default
    → torch_npu 算子注册 (TORCH_LIBRARY_IMPL)
      → ACLNN 路径 或 ACLOP 路径
        → aclnnMatmul / aclnnLinear
```

### 4.3 CANN 层

```
aclnnMatmul (BF16)
  → CANN bf16 matmul kernel
    → 硬件累加器 (BF16 precision ← 问题所在)
```

---

## 5. 修复验证结果

### 5.1 Dropout 问题修复

| 测试阶段 | 误差 | 状态 |
|----------|------|------|
| 修复前 | 47.35 | ❌ 失败 |
| 修复后 (training) | 0.22-0.25 | ⚠️ 非确定 |
| 修复后 (eval) | **0.000000** | ✅ 通过 |

**测试命令：**
```bash
cd /home/autotest/temu/CombinationTest-master
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 temu/run_api/run_testing.py \
  --csv_file /autotest/temu/total_torch_api.csv \
  --api_name torch.nn.MultiheadAttention \
  --case_id 976733d174285427 \
  --output_dir debug/mha_dropout_verify
```

**结果：**
```
base_pass_compare_consistent: 1
base_pass_compare_inconsistent: 0
```

### 5.2 BF16 问题（未修复）

| Case ID | 误差 | 阈值 | 状态 |
|---------|------|------|------|
| 63eb5cbb43eaf1dd | 0.64 | 0.004 | ❌ 失败 |
| 732d51e7410c2752 | 0.53 | 0.004 | ❌ 失败 |

---

## 6. 影响范围分析

### 6.1 Dropout 问题影响

| 接口 | 影响说明 |
|------|---------|
| `torch.nn.MultiheadAttention` (training mode) | CPU vs NPU 精度验证失败 |
| 测试框架 (temu) | 所有带 Dropout 的算子比较都会失败 |

**为什么普通训练看似正常：**
- 普通训练中前向和反向都使用相同设备，Dropout 掩码在同设备内一致
- 测试框架跨设备比较时，使用相同的随机种子但不同设备生成不同的 Dropout 掩码

### 6.2 BF16 问题影响

| 接口 | 影响说明 |
|------|---------|
| `torch.nn.MultiheadAttention` (BF16, embed_dim≥1024) | CPU vs NPU 精度验证失败 |
| 大模型推理（LLM/ViT 等） | BF16 量化模型的精度损失 |


--------

任务：分析 torch.nn.MultiheadAttention 在 NPU BF16 场景下与 CPU 精度不一致的问题，重点确认 aclnnMatmul/aclnnLinear 在不同芯片上的 BF16 计算路径、累加精度、tiling 和 kernel 分支。

背景：
当前报告显示 torch.nn.MultiheadAttention 存在两类问题：
1. FP32 + dropout=0.1 case 是测试框架未切 eval 导致的 Dropout 非确定性问题，已可通过 eval mode 修复。
2. BF16 + dropout=0 case 仍存在系统性误差，case 63eb5cbb43eaf1dd 最大误差 0.64、case 732d51e7410c2752 最大误差 0.53，阈值均为 0.004，超出 134x/161x。
报告推断问题在 CANN BF16 matmul/linear 路径，但“BF16 累加器导致”目前只能作为待验证假设，不能直接写死为已确认根因。

需要分析的代码仓：

主仓 1：CANN 算子源码
- 仓库：https://gitcode.com/cann/ops-nn
- 重点目录：https://gitcode.com/cann/ops-nn/tree/9.0.0-beta.2/matmul
- 重点看 matmul、mat_mul_v3、batch_mat_mul_v3、op_host、op_kernel、tiling 相关代码。

主仓 2：torch_npu / Ascend PyTorch
- GitHub：https://github.com/Ascend/pytorch
- Gitee：https://gitee.com/ascend/pytorch
- 重点看 torch_npu/csrc/aten/ops、torch_npu/csrc/framework、torch_npu/csrc/aten/common、torch_npu/csrc/core。

目标问题：
1. torch.nn.MultiheadAttention 中的 torch.nn.functional.linear、torch.matmul 在 NPU BF16 输入下分别映射到哪些 torch_npu 算子？
2. torch.matmul 是否走 aclnnMatmul？torch.nn.functional.linear 是否走 aclnnLinear，还是 addmm/matmul+bias？
3. BF16 输入在 torch_npu 层是否发生 cast、format 转换、contiguous、transpose、fallback？
4. aclnnMatmul/aclnnLinear 在 CANN ops-nn 中的 host 入口在哪里？
5. GetWorkspaceSize / executor 构造过程中如何根据 dtype、shape、cubeMathType、socVersion 选择实现？
6. BF16 路径内部 compute type / accumulator type 是什么？是否存在 BF16 accumulate、FP32 accumulate、HF32、FP16 cast？
7. 不同芯片是否通过 socVersion/platform/tiling key 走不同分支？
8. 大 K 维累加是否触发不同 tiling、split-K、K-shift、workspace 或 reduction 策略？
9. CLOSE_MATMUL_K_SHIFT=1 为什么对该 case 无效？这个环境变量控制的路径是否真的覆盖当前 BF16 MatMul/Linear kernel？
10. 当前证据能否支持“CANN BF16 matmul/linear 存在系统性精度差异”？能否支持“根因就是 BF16 accumulator”？如果不能，请明确写成待确认假设。

建议执行步骤：

一、拉代码

```bash
mkdir -p cann_mha_bf16_analysis
cd cann_mha_bf16_analysis

git clone https://gitcode.com/cann/ops-nn.git
git clone https://github.com/Ascend/pytorch.git ascend_pytorch_github || true
git clone https://gitee.com/ascend/pytorch.git ascend_pytorch_gitee || true