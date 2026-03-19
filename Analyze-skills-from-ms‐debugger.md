# Skills Repo Current State Notes

Date: 2026-03-19
Workspace target: `d:\codex_workspace\skills`

## Purpose of this note

Record the current known state of the `skills` repo so the next session can start formal analysis directly instead of redoing the initial repo scan.

## Current high-level assessment

The [repo](https://github.com/chenghuiliang/skills) is already usable as a skill collection, but it is not yet internally standardized.

The most important current observation is that the repo mixes two different product shapes:

- workflow-heavy skills for debugging/review
- tool-style skills that behave more like executable utilities

The main issue is not lack of content. The main issue is repo-level consistency, indexing, and packaging drift.

## Confirmed top-level skills

The repo currently contains 5 top-level skills:

- `mindspore-ops-debugger`
- `torch-npu-debugger`
- `ascend-ops-reviewer`
- `web-fetch`
- `mhtml-to-md`

## Confirmed repo-level inconsistency

Top-level repo docs do not fully match the actual directory layout.

- [`README.md`](/d:/codex_workspace/skills/README.md) indexes 4 skills only
- [`README.zh-CN.md`](/d:/codex_workspace/skills/README.zh-CN.md) indexes 4 skills only
- `torch-npu-debugger` exists as a real top-level skill but is omitted from the repo index

This is the clearest current repo-level documentation drift.

## Current skill grouping

### 1. Workflow / diagnosis / review oriented

These skills are primarily process assets with explicit workflows, references, and expected outputs:

- [`mindspore-ops-debugger/SKILL.md`](/d:/codex_workspace/skills/mindspore-ops-debugger/SKILL.md)
- [`torch-npu-debugger/SKILL.md`](/d:/codex_workspace/skills/torch-npu-debugger/SKILL.md)
- [`ascend-ops-reviewer/SKILL.md`](/d:/codex_workspace/skills/ascend-ops-reviewer/SKILL.md)

Observed characteristics:

- strong step-by-step workflow structure
- heavy use of references and procedural guidance
- often assume external source repos or remote execution environments
- closer to engineering playbooks than standalone tools

### 2. Tool / utility oriented

These skills are closer to local executable tools with installation and runtime guidance:

- [`web-fetch/SKILL.md`](/d:/codex_workspace/skills/web-fetch/SKILL.md)
- [`mhtml-to-md/SKILL.md`](/d:/codex_workspace/skills/mhtml-to-md/SKILL.md)

Observed characteristics:

- installation-oriented documentation
- runtime flags / arguments / examples
- script entrypoints are central
- documentation reads more like product/tool usage docs

## Per-skill current notes

### `web-fetch`

Current impression: most operationally complete skill in the repo.

Evidence:

- [`web-fetch/requirements.txt`](/d:/codex_workspace/skills/web-fetch/requirements.txt)
- [`web-fetch/plugin.json`](/d:/codex_workspace/skills/web-fetch/plugin.json)
- [`web-fetch/SKILL.md`](/d:/codex_workspace/skills/web-fetch/SKILL.md)

Observed signals:

- clear dependency declaration
- explicit install docs
- plugin/config packaging
- examples present
- verification / transformation docs present

Tentative status: closest to a packaged, runnable deliverable.

### `mindspore-ops-debugger`

Current impression: deep workflow asset with substantial reference material, but environment-heavy.

Evidence:

- [`mindspore-ops-debugger/SKILL.md`](/d:/codex_workspace/skills/mindspore-ops-debugger/SKILL.md)
- [`mindspore-ops-debugger/docs/remote-execution-guide.md`](/d:/codex_workspace/skills/mindspore-ops-debugger/docs/remote-execution-guide.md)

Observed signals:

- rich diagnostic workflow
- explicit output/report structure
- strong dependence on external MindSpore repo layout and remote Ascend setup
- better suited to engineering troubleshooting than lightweight end-user usage

### `ascend-ops-reviewer`

Current impression: strong hybrid between workflow guidance and script-backed analysis.

Evidence:

- [`ascend-ops-reviewer/SKILL.md`](/d:/codex_workspace/skills/ascend-ops-reviewer/SKILL.md)
- scripts under [`ascend-ops-reviewer`](/d:/codex_workspace/skills/ascend-ops-reviewer)

Observed signals:

- explicit review steps
- structured output expectations
- automation support through parsing / analysis scripts
- likely one of the stronger repo assets after `web-fetch`

### `torch-npu-debugger`

Current impression: real skill with meaningful content, but underrepresented at repo level.

Evidence:

- [`torch-npu-debugger/SKILL.md`](/d:/codex_workspace/skills/torch-npu-debugger/SKILL.md)
- [`torch-npu-debugger/CLAUDE.md`](/d:/codex_workspace/skills/torch-npu-debugger/CLAUDE.md)

Observed signals:

- belongs with the workflow-heavy debugger category
- depends on external engineering context
- currently has low visibility because repo-level README omits it

### `mhtml-to-md`

Current impression: useful utility, but structurally less aligned with the rest of the repo.

Evidence:

- [`mhtml-to-md/SKILL.md`](/d:/codex_workspace/skills/mhtml-to-md/SKILL.md)
- [`mhtml-to-md/CLAUDE.md`](/d:/codex_workspace/skills/mhtml-to-md/CLAUDE.md)

Observed signals:

- reads more like a standalone script package than a workflow-oriented skill
- less convention-aligned with the reference-heavy debugger/reviewer skills
- likely the least structurally uniform with the rest of the repo

## Cross-skill convention notes

Shared patterns already confirmed:

- all 5 top-level skills have `SKILL.md`
- all 5 top-level skills have `CLAUDE.md`
- `SKILL.md` files use front matter with at least `name` and `description`

But current consistency is incomplete:

- `SKILL.md` structure is not standardized across all skills
- `CLAUDE.md` files do not appear to serve one single consistent purpose
- some skills behave like workflow playbooks, others like tool packages
- repo docs do not clearly explain this split

## Language / encoding note

There is a display-risk note to keep in mind for the formal analysis:

- some Chinese content appeared as mojibake in the current shell output
- this should be treated first as a terminal/display or decoding issue
- do not assume source corruption without separate verification

## Recommended structure for the next session's formal report

Planned formal report sections:

1. Executive summary
2. Repo positioning and overall judgment
3. Skill inventory and horizontal classification
4. Documentation and authoring consistency
5. Tooling and operational maturity
6. Risks, maintenance cost, and prioritized recommendations

## Working conclusions to carry forward

- The repo has meaningful, non-trivial content already.
- The repo is not yet standardized as one coherent skill framework.
- `web-fetch` appears to be the most operationally complete asset.
- `mindspore-ops-debugger` and `ascend-ops-reviewer` appear strong in engineering workflow depth.
- `torch-npu-debugger` is currently under-indexed at repo level.
- `mhtml-to-md` appears useful but structurally less aligned with the rest of the collection.
- The most immediate cleanup target is repo-level documentation consistency.

## Next step

Use this note as the starting point for the formal comprehensive analysis report, with explicit per-skill comparison and prioritized maintenance recommendations.
