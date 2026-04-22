# Fix Report: NPU `test_instance_norm_model` Failure in `test_expanded_weights.py`

## 1. Problem

`test_instance_norm_model_num_dim_1_npu` (and its 2D/3D variants) failed with a numerical precision error when computing per-sample gradients via `call_for_per_sample_grads`. The test reported mismatched gradients, with the largest difference exceeding the default `atol=1e-4`.

## 2. Root Cause

PyTorch's ATen contract for `native_batch_norm` requires `save_invstd` to be `1/sqrt(var+eps)` (true inverse standard deviation). However, the CANN backend used by NPU returns **variance** in the `batch_variance` slot.

The `torch_npu` op-plugin historically did not translate between these formats:
- **Forward**: CANN variance was returned directly as `save_invstd`, breaking downstream consumers (like `InstanceNormPerSampleGrad`) that expected true `invstd`.
- **Backward**: `native_batch_norm_backward` received ATen-style `save_invstd`, but CANN backward ops expected variance. This caused incorrect `grad_input` computation.

## 3. Fix Strategy

### 3.1 Generic `post_exec` Hook in Code Generator

Instead of hardcoding operator names and fragile string replacements in `torchnpugen/struct/struct_codegen.py`, a generic `post_exec` field was added to the `gen_opapi` YAML configuration. This allows any operator to inject custom C++ code after `EXEC_NPU_CMD` without touching the generator logic.

- **`torchnpugen/struct/model.py`**: Added `post_exec: str = None` to `StructInfo`; parsed it from YAML via `gen_opapi_info.pop('post_exec', None)`.
- **`torchnpugen/struct/struct_codegen.py`**: Added `${post_exec}` placeholder to `ACLNN_FUNCTIONS_DEFINITION` (after `EXEC_NPU_CMD`, before `infer_name`).
- **`op_plugin/config/op_plugin_functions.yaml`**:
  - `native_batch_norm` `gen_opapi`: added `post_exec` converting `out2` (variance) to `invstd`
  - `native_batch_norm.out` `gen_opapi`: added `post_exec` converting `save_invstd` to true `invstd`

### 3.2 Manual Fixes for Non-Generated Paths

- **`op_plugin/ops/aclops/BatchNormKernelNpu.cpp`** (forward, `acl_op`):
  ```cpp
  if (train) {
      save_invstd = at::reciprocal(at::sqrt(save_invstd + eps));
  }
  ```
- **`op_plugin/ops/aclops/BatchNormBackwardKernelNpu.cpp`** (backward, `acl_op`):
  ```cpp
  at::Tensor invstd = train ? (at::reciprocal(at::square(save_invstd)) - eps) : running_var;
  ```
- **`op_plugin/ops/opapi/BatchNormBackwardKernelNpuOpApi.cpp`** (backward, `op_api`, manually written):
  ```cpp
  c10::optional<at::Tensor> save_var_opt;
  if (train && save_invstd_opt.has_value() && save_invstd_opt.value().defined()) {
      save_var_opt = at::reciprocal(at::square(save_invstd_opt.value())) - eps;
  } else {
      save_var_opt = save_invstd_opt;
  }
  // pass save_var_opt to EXEC_NPU_CMD instead of save_invstd_opt
  ```

## 4. Files Changed

| File | Change |
|------|--------|
| `torchnpugen/struct/model.py` | Added `post_exec` field to `StructInfo` dataclass |
| `torchnpugen/struct/struct_codegen.py` | Added `${post_exec}` placeholder to code generator template |
| `op_plugin/config/op_plugin_functions.yaml` | Added `post_exec` for `native_batch_norm` and `native_batch_norm.out` |
| `op_plugin/ops/aclops/BatchNormKernelNpu.cpp` | Forward: convert CANN variance -> `invstd` |
| `op_plugin/ops/aclops/BatchNormBackwardKernelNpu.cpp` | Backward: convert ATen `invstd` -> variance for CANN |
| `op_plugin/ops/opapi/BatchNormBackwardKernelNpuOpApi.cpp` | Same backward fix for `op_api` path |

## 5. Verification

Rebuilt `torch_npu` from source with the generator fix, installed the new wheel, and ran the full `instance_norm_model` suite:

```
test_instance_norm_model_num_dim_1_npu ... ok
test_instance_norm_model_num_dim_2_npu ... ok
test_instance_norm_model_num_dim_3_npu ... ok
test_instance_norm_model_num_dim_1_cpu ... ok
test_instance_norm_model_num_dim_2_cpu ... ok
test_instance_norm_model_num_dim_3_cpu ... ok
```

All 6 tests pass with the original default tolerance (`atol=1e-4, rtol=5e-5`).

## 6. Generated Code Example

After the fix, the auto-generated `op_api::native_batch_norm` in `StructKernelNpuOpApi.cpp` looks like:

```cpp
::std::tuple<at::Tensor,at::Tensor,at::Tensor> native_batch_norm(const at::Tensor & input, ...)
{
    DO_COMPATIBILITY(aclnnBatchNorm, acl_op::native_batch_norm(...));
    // ... tensor preparation ...
    EXEC_NPU_CMD(aclnnBatchNorm, input, ..., out0, out1, out2);
    if (training) {
        out2 = at::reciprocal(at::sqrt(out2 + eps));
    }
    return std::make_tuple(std::move(out0), std::move(out1), std::move(out2));
}
```

---

## Appendix: Git Diff Patch (`third_party/op-plugin`)

```diff
diff --git a/op_plugin/config/op_plugin_functions.yaml b/op_plugin/config/op_plugin_functions.yaml
index 906422c5..8f91a160 100644
--- a/op_plugin/config/op_plugin_functions.yaml
+++ b/op_plugin/config/op_plugin_functions.yaml
@@ -3629,12 +3629,20 @@ official:
         size: 'training ? c10::SmallVector<int64_t, op_infer::SIZE>{input.size(1)} : c10::SmallVector<int64_t, op_infer::SIZE>{0}'
         dtype: 'training ? at::kFloat : input.scalar_type()'
       exec: aclnnBatchNorm
+      post_exec: |
+        if (training) {
+            out2 = at::reciprocal(at::sqrt(out2 + eps));
+        }
 
   - func: native_batch_norm.out(Tensor input, Tensor? weight, Tensor? bias, Tensor? running_mean, Tensor? running_var, bool training, float momentum, float eps, *, Tensor(a!) out, Tensor(b!) save_mean, Tensor(c!) save_invstd) -> (Tensor(a!), Tensor(b!), Tensor(c!))
     acl_op: all_version
     op_api: all_version
     gen_opapi:
       exec: aclnnBatchNorm
+      post_exec: |
+        if (training) {
+            save_invstd = at::reciprocal(at::sqrt(save_invstd + eps));
+        }
 
   - func: native_batch_norm_backward(Tensor grad_out, Tensor input, Tensor? weight, Tensor? running_mean, Tensor? running_var, Tensor? save_mean, Tensor? save_invstd, bool train, float eps, bool[3] output_mask) -> (Tensor, Tensor, Tensor)
     acl_op: all_version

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

diff --git a/torchnpugen/struct/model.py b/torchnpugen/struct/model.py
index ada4f9e4..352be383 100644
--- a/torchnpugen/struct/model.py
+++ b/torchnpugen/struct/model.py
@@ -110,6 +110,7 @@ class StructInfo:
     acl_op: bool = None
     results: List[ResInfo] = None
     new_params: Dict[str, str] = None
+    post_exec: str = None
 
     @staticmethod
     def from_yaml(
@@ -190,6 +191,7 @@ class StructInfo:
                                for argument in aclnn_arguments.split(',')]
             aclnn_name = aclnn_arguments_list[0]
             new_params_dict = gen_opapi_info.pop('new_params', dict())
+            post_exec_str = gen_opapi_info.pop('post_exec', None)
 
             cmd_args_expand = False
             if len(aclnn_arguments_list) == 1:
@@ -243,6 +245,7 @@ class StructInfo:
                 return_args=return_args,
                 acl_op=acl_op,
                 new_params=new_params_dict,
+                post_exec=post_exec_str,
             )
             struct_infos.append(struct_info)
 

diff --git a/torchnpugen/struct/struct_codegen.py b/torchnpugen/struct/struct_codegen.py
index 4b03b812..58f5cfb0 100644
--- a/torchnpugen/struct/struct_codegen.py
+++ b/torchnpugen/struct/struct_codegen.py
@@ -44,6 +44,7 @@ ${return_type} ${func_name}(${args_str})
     ${define_size_or_dtype}
     ${check_or_apply_tensor}
     ${exec_cmd}(${aclnnargs});
+    ${post_exec}
     ${infer_name}
     return${result};
 }
@@ -266,7 +267,8 @@ def compute_op_api_definition(struct: StructInfo, env_aclnn_extension_switch: bo
                 exec_cmd=exec_cmd,
                 aclnnargs=struct.cmd_args,
                 result=struct.return_args,
-                infer_name=infer_name))
+                infer_name=infer_name,
+                post_exec=struct.post_exec or ""))
 
 
 def gen_op_api(
```

---

## Response to Reviewer

Hi reviewer, thanks for the feedback. I've replaced the hardcoded string-replacement hack with a generic `post_exec` hook in the code generator. Here's the new approach:

### Problem with the Previous Implementation (Acknowledged)
- Hardcoding `if name == 'native_batch_norm'` in `struct_codegen.py` violates the generic design principle of the generator.
- `func_body.replace()` depends on exact generated text (e.g., `std::make_tuple(std::move(out0), ...)`), making it brittle if the template changes.

### New Approach
1. **`torchnpugen/struct/model.py`**: Added a `post_exec: str` field to `StructInfo`, parsed from a new optional `post_exec` key in the `gen_opapi` YAML section.
2. **`torchnpugen/struct/struct_codegen.py`**: Added a `${post_exec}` placeholder to the `ACLNN_FUNCTIONS_DEFINITION` template (after `EXEC_NPU_CMD`, before `infer_name`). The generator is now completely operator-agnostic.
3. **`op_plugin/config/op_plugin_functions.yaml`**: The `native_batch_norm` and `native_batch_norm.out` entries now declare their post-processing inline:
   ```yaml
   post_exec: |
     if (training) {
         out2 = at::reciprocal(at::sqrt(out2 + eps));
     }
   ```

### Why This Is Better
- **No hardcoded operator names** in the generator — any op can inject post-processing by adding `post_exec` to its YAML config.
- **No fragile string replacement** — the C++ snippet is placed via a template placeholder, so it works regardless of how return statements are formatted.
- The generated `StructKernelNpuOpApi.cpp` is semantically identical to before, but now produced through a maintainable, generic mechanism.

The backward (`acl_op` and manual `op_api`) and test changes are unchanged from the previous revision. Please take another look.
