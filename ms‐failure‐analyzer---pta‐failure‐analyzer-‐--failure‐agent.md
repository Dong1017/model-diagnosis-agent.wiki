# PLAN v0.1
## Failure-Agent 融合规划

### Summary
基于 [ms-skills-update-plan.md](/d:/codex_workspace/ms-cli/docs/ms-skills-update-plan.md#L190C1) 的 `B1.2 failure-agent` 要求，按“重写统一版 + 包含旧 skill 退役”的方式整合 `ms-failure-analyze` 与 `pta-failure-analyze`，以现有 [failure-agent/SKILL.md](/d:/codex_workspace/mindspore-skills/skills/failure-agent/SKILL.md) 为过渡稿，重构为一个面向 MindSpore 与 `torch_npu` 的统一故障诊断 skill。统一版必须满足 B1.2 的六步要求：收集证据、用规范词汇标注组件/平台、优先检索 `known_failure`、无命中时查 `operator`、给出根因与修复选项、对新问题输出 `report` 候选建议。

### Key Changes
- 重写 `failure-agent` 的诊断主流程，统一为：
  1. 收集日志与环境事实
  2. 识别栈与平台事实
  3. 先查知识库/本地 showcase
  4. 再做分层诊断
  5. 输出修复选项与验证步骤
  6. 对新问题输出知识候选/报告建议
- 保留 `ms-failure-analyze` 的骨架能力，并作为统一版主干：
  - 保留 Stage 0 的上下文收集
  - 保留 Quick Route / 分层诊断思想
  - 保留“修复后必须让用户验证”的闭环
  - 保留多后端视角：Ascend / GPU / CPU
  - 保留 MindSpore 专属分支：`mindspore.mint`、`ops`、`nn`、Graph/PyNative、MindSporeTest 环境变量、backend diagnosis
- 吸收 `pta-failure-analyze` 的 PTA 专项能力，并作为统一版的 `pta` 分支：
  - 保留 `ERRxxxxx` 体系与 PTA 子模块分类
  - 保留 `torch_npu` / PyTorch operator 参考路径
  - 保留 `Platform -> Scripts -> torch_npu Framework -> CANN` 的定向诊断经验
  - 保留 HCCL、operator registration、`torch_npu` API 使用错误等高频 PTA 场景
- 删除或收缩会造成重复的部分：
  - 不再保留两套独立 Stage 结构
  - 不再分别维护两套“经验沉淀规则”，统一采用更严格的验证后沉淀规则
  - 不把 MindSpore-only 或 PTA-only 的长篇细节放在主线流程里，而改为“统一主线 + 栈分支引用”
- 重构参考资料组织，而不是简单拼接正文：
  - 合并 `failure-showcase` 为统一经验库，并增加最少分类字段约定：`framework`、`backend`、`failure_type`
  - 合并 `error-codes` 为统一入口文档，分章节覆盖 MindSpore exception、PTA `ERRxxxxx`、CANN、ACLNN、CUDA/NCCL
  - 保留专题文档分开维护：`mindspore-api.md`、`torch-npu-operators.md`、必要时补 `pytorch-operators.md`
  - 新增一个统一索引文档，明确“什么问题查哪份 reference”
- 统一输出规范：
  - Failure summary
  - Stack detected and route used
  - Evidence snapshot
  - Knowledge hits / none
  - Ranked causes
  - Validation checks
  - Recommended fixes
  - Risks / rollback
  - Next actions
  - Knowledge/report candidate
- 旧 skill 退役安排：
  - 将 `ms-failure-analyze` 与 `pta-failure-analyze` 视为来源资产，不再作为最终用户入口
  - 在统一 skill 稳定后，替换文档/命令/索引中对旧 skill 的直接引用
  - 明确保留期内的迁移说明，避免 reference 和测试仍隐式依赖旧目录

### Interfaces And Artifacts
- 公共接口维持单一 skill 入口：[failure-agent/skill.yaml](/d:/codex_workspace/mindspore-skills/skills/failure-agent/skill.yaml)
- `SKILL.md` 的行为说明要显式包含 B1.2 所需的 Factory 可选能力：
  - 若有 Factory query tooling，先查 `known_failure`
  - 无命中时查 `operator`
  - 新问题输出 `report` 候选建议，而不是声称自动写入
- 统一 reference 布局建议保留在 `skills/failure-agent/reference/` 下，避免跨 skill 目录依赖
- 测试接口统一到 `skills/failure-agent/tests/`，不长期并行维护旧 skill 的行为测试

### Test Plan
- 结构测试：
  - `SKILL.md` 包含 B1.2 六步要求对应的关键段落
  - `skill.yaml` 与共享 schema 保持合法
  - 统一 reference 文件存在且命名稳定
- 路由测试：
  - MindSpore 异常样例能进入 `ms` 分支
  - PTA / `torch_npu` 错误码样例能进入 `pta` 分支
  - 通信类问题能覆盖 HCCL / NCCL 路由
- 知识检索测试：
  - 文案明确“先查 `known_failure`，再查 `operator`”
  - 无知识命中时进入分层诊断
  - 新问题时输出 `report` 候选建议
- 参考资料完整性测试：
  - 统一 `failure-showcase` 与 `error-codes` 可被 skill 正常引用
  - 栈专属 reference 仍独立存在并能从主文档跳转
- 回归测试：
  - 现有 [test_skill_structure.py](/d:/codex_workspace/mindspore-skills/skills/failure-agent/tests/test_skill_structure.py) 改为断言新主流程和 B1.2 关键行为
  - 现有 [test_manifest_contract.py](/d:/codex_workspace/mindspore-skills/skills/failure-agent/tests/test_manifest_contract.py) 保留，并补充 reference/输出格式相关测试
  - 新增场景测试样本，至少覆盖：MindSpore graph/ACLNN、PTA `ERRxxxxx`、NCCL/HCCL、unsupported operator、novel failure/report candidate

### Assumptions
- 统一 skill 以 `failure-agent` 作为唯一对外名称，不再新增第二个融合 skill 名称。
- 当前 [failure-agent/SKILL.md](/d:/codex_workspace/mindspore-skills/skills/failure-agent/SKILL.md) 只是过渡稿，规划按“重写统一版”执行，而不是在现有章节上做小修小补。
- 旧 `ms-failure-analyze` 与 `pta-failure-analyze` 的内容只作为迁移来源，不作为长期并行维护对象。
- Factory query tooling 属于可选能力，因此 `SKILL.md` 要写成“如果可用则优先使用”，并为本地 reference 保留无工具时的后备路径。
