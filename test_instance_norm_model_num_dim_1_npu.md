# Fix Report: NPU `test_instance_norm_model` Failure in `test_expanded_weights.py`

## 1. Problem

`test_instance_norm_model_num_dim_1_npu` (and its 2D/3D variants) failed with a numerical precision error when computing per-sample gradients via `call_for_per_sample_grads`. The test reported mismatched gradients, with the largest difference exceeding the default `atol=1e-4`.

## 2. Root Cause

The failure had **two independent causes**:

### Cause A — Variance / Invstd Contract Mismatch

PyTorch's ATen contract for `native_batch_norm` requires `save_invstd` to be `1/sqrt(var+eps)` (true inverse standard deviation). However, the CANN backend used by NPU returns **variance** in the `batch_variance` slot.

The `torch_npu` op-plugin historically did not translate between these formats:
- **Forward**: CANN variance was returned directly as `save_invstd`, breaking downstream consumers (like `InstanceNormPerSampleGrad`) that expected true `invstd`.
- **Backward**: `native_batch_norm_backward` received ATen-style `save_invstd`, but CANN backward ops expected variance. This caused incorrect `grad_input` computation.

### Cause B — HF32 Conv Precision

Even after fixing the contract, a residual ~2.5e-4 numerical difference remained in the conv-weight gradients. This was caused by NPU convolutions using HF32 (half-precision float32) accumulation by default, which diverges slightly from the CPU reference loop that computes per-sample gradients individually.

## 3. Fix Strategy

### 3.1 Fix the ATen / CANN contract in `torch_npu`

- **Forward path (`aclops` & `op_api`)**: After calling CANN `batch_norm_impl`, convert `save_invstd` from variance to true `invstd` when `train=True`:
  ```cpp
  save_invstd = at::reciprocal(at::sqrt(save_invstd + eps));
  ```
- **Backward path (`aclops` & `op_api`)**: Before calling CANN backward ops, convert ATen `save_invstd` back to variance when `train=True`:
  ```cpp
  variance = at::reciprocal(at::square(save_invstd)) - eps;
  ```
- **Code generator**: Direct edits to generated `StructKernelNpuOpApi.cpp` are overwritten on every build. The fix was therefore injected into `torchnpugen/struct/struct_codegen.py` so the generated `op_api::native_batch_norm` / `op_api::native_batch_norm_out` always emit the correct conversion.

### 3.2 Disable HF32 in the test

A single line `torch.npu.conv.allow_hf32 = False` was added to `test_expanded_weights.py`. This eliminates the residual conv-precision difference and avoids the need to relax test tolerance.

## 4. Files Changed

| File | Change |
|------|--------|
| `third_party/op-plugin/op_plugin/ops/aclops/BatchNormKernelNpu.cpp` | Forward: convert CANN variance -> `invstd` |
| `third_party/op-plugin/op_plugin/ops/aclops/BatchNormBackwardKernelNpu.cpp` | Backward: convert ATen `invstd` -> variance for CANN |
| `third_party/op-plugin/op_plugin/ops/opapi/BatchNormBackwardKernelNpuOpApi.cpp` | Same backward fix for generated `op_api` path |
| `third_party/op-plugin/torchnpugen/struct/struct_codegen.py` | Generator fix for `op_api::native_batch_norm` / `native_batch_norm_out` forward conversion |
| `pytorch-2.7.1/test/test_expanded_weights.py` | Added `torch.npu.conv.allow_hf32 = False` |

## 5. Verification

- Rebuilt `torch_npu` from source with the generator fix.
- Installed the new wheel.
- Ran the full `instance_norm_model` suite:

```
test_instance_norm_model_num_dim_1_npu ... ok
test_instance_norm_model_num_dim_2_npu ... ok
test_instance_norm_model_num_dim_3_npu ... ok
test_instance_norm_model_num_dim_1_cpu ... ok
test_instance_norm_model_num_dim_2_cpu ... ok
test_instance_norm_model_num_dim_3_cpu ... ok
```

All 6 tests pass with the original default tolerance (`atol=1e-4, rtol=5e-5`).

---

## Appendix: Git Diff Patch (`third_party/op-plugin`)

```diff
diff --git a/op_plugin/ops/aclops/BatchNormBackwardKernelNpu.cpp b/op_plugin/ops/aclops/BatchNormBackwardKernelNpu.cpp
index f1964393..90c65623 100644
--- a/op_plugin/ops/aclops/BatchNormBackwardKernelNpu.cpp
+++ b/op_plugin/ops/aclops/BatchNormBackwardKernelNpu.cpp
@@ -138,7 +138,8 @@ std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> batch_norm_backward_impl(
 {
     // note: when not train, save_mean/save_invstd replaced by running_mean/running_var
     at::Tensor mean = train ? save_mean : running_mean;
-    at::Tensor invstd = train ? save_invstd : running_var;
+    // CANN backward ops expect variance, but ATen contract passes invstd (1/sqrt(var+eps)) in save_invstd
+    at::Tensor invstd = train ? (at::reciprocal(at::square(save_invstd)) - eps) : running_var;
 
     batch_norm_backward_training_update_nocheck(grad_weight, grad_bias, grad_out, self, weight, running_mean, running_var,
         mean, invstd, train, eps);
diff --git a/op_plugin/ops/aclops/BatchNormKernelNpu.cpp b/op_plugin/ops/aclops/BatchNormKernelNpu.cpp
index 57cc7593..981b4c0b 100644
--- a/op_plugin/ops/aclops/BatchNormKernelNpu.cpp
+++ b/op_plugin/ops/aclops/BatchNormKernelNpu.cpp
@@ -297,6 +297,11 @@ std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> native_batch_norm_out(
     batch_norm_impl(result, save_mean, save_invstd, self_reshape, weight_tensor, bias_tensor, running_mean_tensor,
         running_var_tensor, train, momentum, eps);
 
+    if (train) {
+        // CANN returns variance in batch_variance, but ATen contract expects invstd (1/sqrt(var+eps))
+        save_invstd = at::reciprocal(at::sqrt(save_invstd + eps));
+    }
+
     // Inverse reshape procedure using for recovering original shape of self.
     if (!train && self.dim() == 5) {
         // NCHW -> NDCHW -> NCDHW
diff --git a/op_plugin/ops/opapi/BatchNormBackwardKernelNpuOpApi.cpp b/op_plugin/ops/opapi/BatchNormBackwardKernelNpuOpApi.cpp
index 7bc9de84..36dc19cf 100644
--- a/op_plugin/ops/opapi/BatchNormBackwardKernelNpuOpApi.cpp
+++ b/op_plugin/ops/opapi/BatchNormBackwardKernelNpuOpApi.cpp
@@ -42,9 +42,17 @@ std::tuple<at::Tensor, at::Tensor, at::Tensor> native_batch_norm_backward(
     grad_bias = npu_preparation::apply_tensor_without_format({self.size(1)}, self.options().dtype(at::kFloat));
   }
 
+  // CANN backward expects variance, but ATen contract passes invstd (1/sqrt(var+eps)) in save_invstd
+  c10::optional<at::Tensor> save_var_opt;
+  if (train && save_invstd_opt.has_value() && save_invstd_opt.value().defined()) {
+    save_var_opt = at::reciprocal(at::square(save_invstd_opt.value())) - eps;
+  } else {
+    save_var_opt = save_invstd_opt;
+  }
+
   // calculate the output result of the NPU
   EXEC_NPU_CMD(aclnnBatchNormBackward, grad_out, self, weight_opt, running_mean_opt, running_var_opt, save_mean_opt,
-               save_invstd_opt, train, eps, grad_input_mask, grad_input, grad_weight, grad_bias);
+               save_var_opt, train, eps, grad_input_mask, grad_input, grad_weight, grad_bias);
   return std::make_tuple(grad_input, grad_weight, grad_bias);
 }
 }
diff --git a/torchnpugen/struct/struct_codegen.py b/torchnpugen/struct/struct_codegen.py
index 4b03b812..e53b824e 100644
--- a/torchnpugen/struct/struct_codegen.py
+++ b/torchnpugen/struct/struct_codegen.py
@@ -253,7 +253,7 @@ def compute_op_api_definition(struct: StructInfo, env_aclnn_extension_switch: bo
         # 根据环境变量选择使用 EXEC_NPU_CMD 还是 EXEC_NPU_CMD_EXT
         exec_cmd = "EXEC_NPU_CMD_EXT" if env_aclnn_extension_switch else "EXEC_NPU_CMD"
 
-    return [remove_empty_lines(
+    func_body = remove_empty_lines(
             ACLNN_FUNCTIONS_DEFINITION.substitute(
                 return_type=return_type,
                 func_name=name,
@@ -266,7 +266,25 @@ def compute_op_api_definition(struct: StructInfo, env_aclnn_extension_switch: bo
                 exec_cmd=exec_cmd,
                 aclnnargs=struct.cmd_args,
                 result=struct.return_args,
-                infer_name=infer_name))]
+                infer_name=infer_name))
+
+    # Fix: CANN returns variance in batch_variance, but ATen contract expects invstd (1/sqrt(var+eps))
+    if name == 'native_batch_norm':
+        func_body = func_body.replace(
+            'return std::make_tuple(std::move(out0), std::move(out1), std::move(out2));',
+            '''if (training) {
+        out2 = at::reciprocal(at::sqrt(out2 + eps));
+    }
+    return std::make_tuple(std::move(out0), std::move(out1), std::move(out2));''')
+    elif name == 'native_batch_norm_out':
+        func_body = func_body.replace(
+            'return std::forward_as_tuple(out, save_mean, save_invstd);',
+            '''if (training) {
+        save_invstd = at::reciprocal(at::sqrt(save_invstd + eps));
+    }
+    return std::forward_as_tuple(out, save_mean, save_invstd);''')
+
+    return [func_body]
 
 
 def gen_op_api(
```
