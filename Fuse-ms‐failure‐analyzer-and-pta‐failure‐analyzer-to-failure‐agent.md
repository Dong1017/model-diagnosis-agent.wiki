# PLAN v0.3
- model-diagnosis-agent/skills/ms-failure-analyzer + pta-failure-analyzer
- mindspore-skills/skills/failure-agent (branch refactor-arch-1.0)

<proposed_plan>
## Failure-Agent 改造规划（去重版，含最终规范复核）

### Summary
重写 [failure-agent/SKILL.md](/d:/codex_workspace/mindspore-skills/skills/failure-agent/SKILL.md)，按 [ms-skills-update-plan.md](/d:/codex_workspace/ms-cli/docs/ms-skills-update-plan.md#L190C1) 的 `B1.2 failure-agent` 要求，把现有统一版 `failure-agent` 打磨成一个真正可用的 MindSpore + `torch_npu` 双栈故障诊断 skill。重点是四件事：让 `Recommended use` 变成明确动作、给 Factory 留出清晰入口、把行为底线和 workflow 分开表达、最后按 `ms-skills-update-plan.md` 做一遍规范复核。

### Golden Rules
- Collect evidence before diagnosis.
- State assumptions and unknowns explicitly.
- Every root-cause claim must include a validation check.
- Do not treat a fix as confirmed until the user verifies it.

### Workflow Changes
- 重写主流程为 5 段，减少重复表达：
  1. `Stage 0: Gather Context and Detect Stack`
  2. `Stage 1: Scenario Intake`
  3. `Stage 2: Knowledge Lookup First`
  4. `Stage 3: Layered Diagnosis`
  5. `Stage 4: Fix, Verify, and Report Candidate`
- `Stage 0` 只做事实收集和栈识别：
  - 收集失败症状、完整日志、命令、最近变更、版本、后端、分布式信息
  - 明确识别 `stack` 为 `ms` 或 `pta`
  - 明确识别 `platform` 为 `ascend` / `gpu` / `cpu`
- `Stage 1` 把 `B1.2 Recommended use` 的 4 类场景转成明确动作：
  - `training crash`
    - 采集 step/epoch、单卡或多卡、最近配置变化、是否与 batch/model size 相关
    - 先区分 crash / hang / OOM / device abort
  - `runtime failure`
    - 提取首个报错点、异常类型、错误码、触发操作
    - 先区分 Python exception、backend code、PTA `ERRxxxxx`
  - `HCCL / NCCL / device communication issues`
    - 采集 rank/world size、collective 类型、timeout 形态、通信后端和拓扑
    - 固定进入 communication 诊断路径
  - `missing operator / unsupported path`
    - 采集 operator 名称、backend、dtype/shape、调用栈、执行模式
    - 先判断“未注册 / 后端不支持 / 参数不满足约束 / 路径缺失”
- `Stage 2` 专门负责知识检索，并显式预留 Factory 接口：
  - 有 Factory tooling 时：先查 `known_failure`，无命中再查 `operator`
  - 无 Factory tooling 时：先查本地 `failure-showcase`，再查 topic references
  - 这一阶段只负责“找已有知识”，不跳过验证闭环
- `Stage 3` 统一分层诊断模型：
  - `ms`: Platform -> Scripts -> MindSpore Framework -> Backend
  - `pta`: Platform -> Scripts -> torch_npu Framework -> CANN
  - 输出必须显式标注 `failure_kind`、`stack`、`platform`、`component`
- `Stage 4` 统一收口：
  - 给出 ranked causes
  - 每个 cause 配一个 validation check
  - 给出 fix options 和低风险优先顺序
  - 用户确认后，若为新问题，再输出 `report` candidate

### Factory And References
- 在 `SKILL.md` 中单独加入 `Factory Integration` 小节：
  - `known_failure` 是首选知识入口
  - `operator` 是 second-pass 查询入口
  - novel failure 仅输出 `report` candidate
  - 不声称自动写入 Factory
- 参考资料维持“统一入口、专题保留”：
  - [failure-showcase.md](/d:/codex_workspace/mindspore-skills/skills/failure-agent/reference/failure-showcase.md) 作为相似问题入口
  - `error-codes.md` 作为错误码入口
  - [mindspore-api.md](/d:/codex_workspace/mindspore-skills/skills/failure-agent/reference/mindspore-api.md) 处理 MindSpore API/模式问题
  - [torch-npu-operators.md](/d:/codex_workspace/mindspore-skills/skills/failure-agent/reference/torch-npu-operators.md) 处理 PTA/operator 问题
  - `backend-diagnosis.md` 处理 backend、日志、通信问题
- 不在本轮计划里大规模重写 reference 正文，只要求 `SKILL.md` 明确什么时候查哪份文档。

### Test And Compliance Plan
- 更新 [test_skill_structure.py](/d:/codex_workspace/mindspore-skills/skills/failure-agent/tests/test_skill_structure.py)，断言：
  - `Golden Rules` 章节存在，且只有精简的行为规则
  - 新的 5 个主阶段存在
  - `Recommended use` 的 4 类场景都在 workflow 中落成具体动作
  - Factory 接入口存在，并明确 `known_failure -> operator -> report candidate`
- 保留并扩展 [test_manifest_contract.py](/d:/codex_workspace/mindspore-skills/skills/failure-agent/tests/test_manifest_contract.py)，验证：
  - `skill.yaml` 仍然描述双栈 failure 诊断定位
  - 关键 reference 文件存在
- 新增一组文档行为测试，验证 `SKILL.md` 是否要求：
  - 先收集证据
  - 显式声明 assumptions/unknowns
  - 每个 root cause 带 validation check
  - 用户未确认前不把修复当成 confirmed
- 新增场景测试覆盖：
  - MindSpore runtime failure
  - PTA `ERRxxxxx`
  - HCCL/NCCL communication issue
  - missing operator / unsupported path
  - novel failure -> `report` candidate
- 最后新增一条规范复核：
  - 以 [ms-skills-update-plan.md](/d:/codex_workspace/ms-cli/docs/ms-skills-update-plan.md#L190C1) 的 `B1.2 failure-agent` 为 checklist
  - 逐项核对 `Purpose`、`Recommended use`、`SKILL.md guidance` 六项要求是否都在 `failure-agent` 中有明确落点
  - 将这次复核落成一个独立测试或明确断言集合，避免后续改动再次偏离 B1.2

### Assumptions
- `failure-agent` 继续作为唯一融合目标，不再规划双 skill 长期并存。
- 本轮优先重写 `SKILL.md` 行为和测试，不先做大规模 reference 合并。
- Factory query tooling 是可选能力，因此必须同时定义“有 tooling”和“无 tooling”的路径。
- 旧 `ms-failure-analyze` 与 `pta-failure-analyze` 仅作为迁移来源，不再作为对外入口规范。
</proposed_plan>