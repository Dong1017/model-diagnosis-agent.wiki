# PLAN v0.2
## Failure-Agent 改造规划（按 B1.2 重新对齐）

### Summary
重构 [failure-agent/SKILL.md](/d:/codex_workspace/mindspore-skills/skills/failure-agent/SKILL.md) 为一个真正按 `B1.2 failure-agent` 驱动的统一诊断 skill：不仅在 `When to use` 列出场景，还要把 `Recommended use` 的 4 类问题转成明确的诊断动作、优先路由、证据采集要求和知识检索顺序。整合方向仍然是“以统一 `failure-agent` 替代双 skill 入口”，但本轮改造重点放在行为设计和测试对齐，而不是先扩充大量 reference 内容。

### Key Changes
- 重写 `SKILL.md` 主线，使其直接映射 B1.2 的六项 guidance：
  - 收集日志和错误证据
  - 用规范词汇识别 operator / component / platform
  - 若有 Factory tooling，先查 `known_failure`
  - 无匹配再查 `operator`
  - 给出根因与修复选项
  - 对新问题输出 `report` 候选建议
- 在 `When to use` 之外新增一个明确章节，例如 `## Scenario-Specific Handling`，把 B1.2 的 4 个 recommended use 落成操作规则：
  - `training crash`
    - 必采信息：训练阶段、step/epoch、单卡/多卡、最近 batch/model/config 变化
    - 优先区分 crash / hang / OOM / device abort
    - 默认先查 `known_failure`，再走 Platform/Backend 或 Scripts/Framework
  - `runtime failure`
    - 必采信息：完整 traceback、首个报错点、异常类型或错误码
    - 按 Python exception、CANN/ACLNN code、PTA `ERRxxxxx`、device runtime 分流
  - `HCCL / NCCL / device communication issues`
    - 必采信息：world size、rank、collective 类型、timeout/hang 是否稳定复现、拓扑/通信后端版本
    - 明确先查 communication 类 `known_failure`
    - 诊断顺序固定为 Scripts -> Communication Backend -> Platform
  - `missing operator / unsupported path`
    - 必采信息：operator 名称、调用栈、backend、dtype/shape、执行模式
    - 明确先判断“算子不存在 / 后端不支持 / 路径未注册 / 参数不满足约束”
    - 无 `known_failure` 命中时必须查 `operator` 卡或本地 operator reference
- 保留统一双栈结构，但收紧成一个主流程：
  - Stage 0: Gather Context and Detect Stack
  - Stage 1: Scenario-Specific Intake
  - Stage 2: Knowledge Lookup First
  - Stage 3: Layered Diagnosis
  - Stage 4: Fix Options and Validation
  - Stage 5: Knowledge / Report Candidate
- 统一分层诊断模型：
  - `ms`: Platform -> Scripts -> MindSpore Framework -> Backend
  - `pta`: Platform -> Scripts -> torch_npu Framework -> CANN
  - 但 Quick Route 由“场景 + 错误信号”共同决定，避免只按 stack 粗分
- 统一 canonical vocab 规则，要求在输出里显式标注：
  - stack: `ms` / `pta`
  - failure_kind: `crash` / `runtime_exception` / `hang` / `communication_failure` / `unsupported_operator`
  - framework_component: `mindspore` / `torch_npu` / `cann` / `aclnn` / `cuda` / `nccl` / `hccl`
  - platform: `ascend` / `gpu` / `cpu`
- 统一知识使用策略：
  - 本地 reference 始终可作为兜底
  - 有 Factory tooling 时，严格按 `known_failure -> operator -> local reference` 顺序
  - 不允许跳过知识检索直接拍结论
- 统一新问题沉淀方式：
  - 不自动写知识库
  - 仅输出结构化 `report` 候选内容，供后续人工整理
  - 只有在用户明确确认修复有效后，才允许生成知识候选

### References And Content Integration
- 本轮不要求立即把所有 reference 正文大改，但要完成“统一入口”设计：
  - 保留专题文档分开：`mindspore-api.md`、`torch-npu-operators.md`、`backend-diagnosis.md`
  - 统一 `failure-showcase.md` 作为经验库主入口
  - 统一 `error-codes.md` 作为错误码入口
- 在 `SKILL.md` 中明确引用规则：
  - MindSpore API/模式/graph 问题 -> `mindspore-api.md`
  - PTA / `torch_npu` operator 问题 -> `torch-npu-operators.md`
  - 后端/日志/通信问题 -> `backend-diagnosis.md`
  - 历史命中/相似问题 -> `failure-showcase.md`
- 旧 `ms-failure-analyze` 与 `pta-failure-analyze` 仅作为迁移来源，不在新计划中继续作为对外入口维护

### Test Plan
- 更新 [test_skill_structure.py](/d:/codex_workspace/mindspore-skills/skills/failure-agent/tests/test_skill_structure.py)，改为断言：
  - 新的 6 个主阶段标题存在
  - `Scenario-Specific Handling` 存在
  - 4 个 recommended use 场景在正文中都有对应动作
  - `known_failure`、`operator`、`report` 候选逻辑被明确写出
  - canonical vocab 中的 stack / failure_kind / platform / component 约束被写出
- 保留 [test_manifest_contract.py](/d:/codex_workspace/mindspore-skills/skills/failure-agent/tests/test_manifest_contract.py)，并补充最小结构测试：
  - `skill.yaml` 描述与双栈 failure 诊断定位一致
  - 必要 reference 文件存在
- 新增一个面向文档行为的测试文件，验证 `SKILL.md` 是否覆盖：
  - `training crash`
  - `runtime failure`
  - `HCCL / NCCL / device communication issues`
  - `missing operator / unsupported path`
- 新增知识流测试，断言文案顺序是：
  - collect evidence
  - identify canonical facts
  - query `known_failure`
  - query `operator`
  - propose fixes
  - suggest `report` candidate for novel failures

### Assumptions
- 本轮目标是“重新规划改造”，不是立即编辑文件。
- 现有 `failure-agent` 将继续作为唯一融合目标，不再规划长期并行双 skill。
- B1.2 是当前最高优先级约束，因此本轮计划优先修正 `SKILL.md` 行为和测试覆盖，再考虑更大规模的 reference 重组。
- Factory query tooling 是可选能力，所以 `SKILL.md` 必须同时定义“有 tooling”和“无 tooling”两条路径。
