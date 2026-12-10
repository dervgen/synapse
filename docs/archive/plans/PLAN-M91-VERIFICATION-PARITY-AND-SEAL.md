---
type: Implementation
title: "PLAN-M91: E1–E7 全真验证、Serving 实卡 Parity 门禁与 M88–M91 封板收口实施子计划 (PR-M91-01 ~ PR-M91-05)"
description: "承接 PLAN-M88-M91 v2.0 与 PR #414 评审决议，将 M91 拆解为 Waves W75–W76 共 5 张原子 PR（PR-M91-01 ~ PR-M91-05）：补齐 run_cpu_verification.py E1-E7 全覆盖、彻底重写 colab_runner.py 实卡模式去 Mock（含 E5/E6/E7）、建立离线 vs HTTP Serving 真卡 Parity 与 CUDA VRAM LRU 压测、完成全域商用防火墙终审并刷新双端验收报告封板。"
tags: [synapse, plan, verification, colab, gpu, serving, parity, security, seal, m91]
status: superseded
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2027-06-09T00:00:00Z
related_repos: [synapse, aether, foundary, all-overview]
sources:
  - resource: "plan-pipeline-eval-and-dataset-closure.md"
    title: "PLAN-M88-M91 Master Umbrella Plan (v2.0)"
  - resource: "REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md"
    title: "PR #414 深度源码复核与架构改善报告"
---
# PLAN-M91: E1–E7 全真验证、Serving 实卡 Parity 门禁与 `M88–M91` 封板收口实施子计划

- **所属总计划**: [PLAN-M88-M91 (v2.0)](plan-pipeline-eval-and-dataset-closure.md) · **评审依据**: [REVIEW-PR414](../audits/REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md)
- **执行波次**: **Wave W75 (`PR-M91-01 ~ 02`) + Wave W76 (`PR-M91-03 ~ 05`)** · 共 **5 张原子 PR**
- **聚焦原则（依据 `REVIEW-PR414` 去重）**：既有测试库已覆盖 GPL 静态扫描（[test_license_isolation.py](../../../tests/test_license_isolation.py)）、RFC-0116 HTTP 403 商用拦截（[test_plan0196_serving_dinov2_and_live_cli.py](../../../tests/test_plan0196_serving_dinov2_and_live_cli.py)）、900s HITL 熔断（[test_bridge_and_hitl.py](../../../tests/test_bridge_and_hitl.py)）与 CPU Mock VRAM LRU（[test_vram_manager.py](../../../tests/test_vram_manager.py)）。**`M91` 严禁重复造已有单测，全部算力集中攻克 4 项真缺口**：(1) CPU/Colab E1–E7 真跑闭环；(2) 离线库 vs HTTP `dervgen_serving` 真卡数值 Parity；(3) 真 CUDA VRAM LRU 压测与旧 RFC-0094/训练防火墙补漏；(4) 双端报告刷新与全文档同步封板。

---

## 1. 依赖拓扑与并行排程 (Waves W75–W76)

```mermaid
flowchart LR
    classDef cpu fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef gpu fill:#7f1d1d,stroke:#ef4444,color:#fef2f2

    subgraph W75 ["Wave W75: E1-E7 CPU & Colab GPU 验证脚手架彻底去 Mock"]
        M91_01["PR-M91-01 [ubuntu24]<br/>run_cpu_verification.py<br/>E1-E7全覆盖真跑"]:::cpu
        M91_02["PR-M91-02 [Colab GPU]<br/>colab_runner & run_gpu_smoke<br/>E1-E7实卡去Mock/去静默PASS"]:::gpu
    end

    subgraph W76 ["Wave W76: 实卡Parity、全域防火墙终审与M88-M91封板"]
        M91_03["PR-M91-03 [Colab GPU]<br/>离线 vs HTTP Serving 实卡 Parity<br/>+ 真 CUDA VRAM LRU 零泄漏压测"]:::gpu
        M91_04["PR-M91-04 [ubuntu24]<br/>全域商用防火墙补漏终审<br/>(ProviderRouter + 旧RFC0094 + Training)"]:::cpu
        M91_05["PR-M91-05 [双端封板]<br/>刷新ubuntu24/Colab报告 + 文档/技能同步"]:::gpu
    end

    M91_01 --> M91_02 --> M91_05
    M91_03 & M91_04 --> M91_05
```

| PR 编号 | 波次 | 建议分支名 | 前置依赖 | 预估规模 | 核心文件范围 | 执行环境 | 落地状态 |
| :---: | :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **`PR-M91-01`** | W75 | `feat/m91-01-cpu-verification-e1-e7` | `M88-07, M90-02` | ~420 行 | `scripts/run_cpu_verification.py`, `tests/test_cpu_verification_e1_e7.py` (新) | `ubuntu24` | ✅ `#448` |
| **`PR-M91-02`** | W75 | `feat/m91-02-colab-runner-real-gpu-e1-e7` | `M91-01, M89-02, M89-04` | ~560 行 | `scripts/colab_runner.py`, `scripts/_colab_real_gpu.py` (新), `scripts/run_gpu_smoke.py`, `workenv/google-colab/README.md`, `tests/test_colab_runner_contracts.py` (新) | `ubuntu24` + **Colab GPU** | ✅ 代码/AST 契约 `#446`<br>⏳ 待 Colab GPU 实跑 |
| **`PR-M91-03`** | W76 | `test/m91-03-serving-parity-and-cuda-vram` | `M88-03, M88-04` | ~480 行 | `tests/test_serving_parity_gpu.py` (新), `scripts/run_serving_parity_suite.py` (新) | `ubuntu24` + **Colab GPU** | ✅ 脚手架/CPU 契约 `#444`<br>⏳ 待 Colab GPU 实跑 |
| **`PR-M91-04`** | W76 | `fix/m91-04-commercial-firewall-final-audit` | `M88-03, M88-07, M89-01` | ~380 行 | `orchestration/provider_router.py`, `dervgen_serving/server.py`, `tests/test_commercial_firewall_e2e.py` (新) | `ubuntu24` | ✅ `#442` |
| **`PR-M91-05`** | W76 | `chore/m91-05-reports-refresh-and-seal` | `M90-05, M91-01..04` | ~360 行 | `data/manifests/ubuntu24_cpu_verification_report.json`, `ARCHITECTURE.md`, `docs/IMPLEMENTATION_PLAN.md`, `docs/plan-pipeline-eval-and-dataset-closure.md`, `docs/PLAN-M89..M91`, `.agents/skills/*` | `ubuntu24` (+ Colab 摘要待补) | ✅ `#449` (CPU 封板)<br>⏳ Colab 摘要随 GPU 窗口补齐 |

---

## 2. 逐张原子 PR 详细规格

### `PR-M91-01`: 升级 `scripts/run_cpu_verification.py` 实现 E1–E7 全覆盖真跑
- **根治缺陷**：G-E3 + `R414-P1-04`（`--exp` 缺 `e6`、E5 只数 `>= 30` 场景文件不执行、E7 用合成 `_mk_report` 假分数和 `allow_fallback=True`、E4 写 `b"safetensors_hero"` 假字节、E1 仅查输出形状不算指标）。
- **核心改动**：
  1. [scripts/run_cpu_verification.py](../../../scripts/run_cpu_verification.py)：
     - `--exp` 补齐 `["all", "e1", "e2", "e3", "e4", "e5", "e6", "e7"]`，确保 `--exp all` 严格跑满全部 7 组；
     - **E1**：对 `MockVideoAdapter` Clean vs Defect-Injected 两组输出实算 `depth_rmse_m` / `normal_angular_error_deg` / `silhouette_iou` / `temporal_warp_error` 并断言 Clean 严格优于 Defect；
     - **E4**：通过真实 `safetensors.numpy.save_file`（或有效 Safetensors 头+张量）写出合法 `.safetensors` 文件（禁止 `b"safetensors_hero"` 假字节）并通过 `MultiLoRAManager` 完整性校验；
     - **E5**：更新断言 `len(scenarios) == 50`，并实际驱动 `BenchPipelineRunner` 跑通覆盖 T1–T5 的代表性子集（`>= 10` 场景，含 `t5_spatia_corridor_200f_memory` 验证无崩溃），输出真实 `coverage_ratio` 与汇总分；
     - **E6（新增）**：使用原生 `@aether//geo`（`backend="native"`，强制通过 `has_aether_geo()` 检查）执行真实多视角重建往返，断言 Clean vs Corrupted 差分比 `>= 3.0×`；
     - **E7**：移除合成 `_mk_report` 伪造指标，改为驱动 `RLRSIClosedLoopOrchestrator` 调用真实 `CompositeRewardModel` + `AnalyticalPhysicsEvaluator` + `RewardHackingDetector`（含退化注入必触 `ExitCode 60/61` 负向断言）；
     - 报告 JSON 强制写入 `git_sha`、`timestamp_utc`、`aether_geo_native: true`、`sha256_checked: true` 与全 7 项状态。
- **验收标准 (DoD & `NEG-M91-01`)**：
  - `python3 scripts/run_cpu_verification.py --exp all` 在 `ubuntu24` 耗时 `< 90s` 全绿退出 `0`；报告包含完整 `E1..E7` 与 `synapse_bench_total_scenarios == 50`。
- **验证命令**：`uv run pytest tests/test_cpu_verification_e1_e7.py -v`

### `PR-M91-02`: 彻底去 Mock 化 `scripts/colab_runner.py` & `scripts/run_gpu_smoke.py`（E1–E7 真卡闭环）
- **根治缺陷**：G-E3 + `R414-P1-04`（`EXPERIMENTS` 漏 `e5`/`e6`、未知 stage 静默 `"PASS"`、`real-gpu` 下 E1 无 A/B/C/D 消融、E2/E3 回跑 CPU 函数、E4 用 `build_mock_dit_backbone(dim=64)` 跑 1 步、E6 造 48×48 正弦+球体+`python` 后端、E7 用 `build_mock_dit_backbone(dim=16)`）。
- **核心改动**：
  1. [scripts/colab_runner.py](../../../scripts/colab_runner.py)：
     - 升级 `EXPERIMENTS = ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]` 并同步 `--exp` 参数；
     - 删除 L784-785 & L806-807 未知 stage 静默返回 `{"status": "PASS"}` 的兜底，改为显式抛 `NotImplementedStageError(50)`；
     - **硬性隔离 `real-gpu` 模式**（严禁任何 mock 回退，缺权重/缺 CUDA 严格退 `30`）：
       - **E1**：执行 A（无条件）/ B（仅深度）/ C（深度+法线）/ D（完整 7 通道控制）四组真 `Wan2.1` 推理，实算 `depth_rmse_m` / `normal_angular_error_deg` / `silhouette_iou` / `psnr_db` 消融对照表并写出帧图产物；
       - **E2 / E3**：在真实 GPU 推理输出上执行 ACEScg 风格锁 + 真 `SAM2` 16px 手术刀合成（E2）与真实 97f/201f 长滑窗推理 + 切镜重锚定定量对比（E3），不再回退 CPU 函数；
       - **E4**：加载真实 Wan DiT + `PR-M88-07` 真编码 WebDataset 分片，执行 `>= 10` 步真实 LoRA/QLoRA 训练并断言末段平均 Loss 严格低于初段，导出真 `.safetensors` 验证可加载；
       - **E5**：运行 `Synapse-Bench` 代表性 GPU 套件（含真 VGG/DINOv2/R3D-18 特征）；
       - **E6**：必须读入真实多视角/轨道视频（禁止 48×48 正弦与 `SPHERE` 替代），强制 `geometry_backend="native"`（`@aether//geo`）运行真实 `ReconPipeline` + 3DGS 打包；
       - **E7**：移除 `build_mock_dit_backbone(dim=16)`，在真实 5D Wan DiT + 物理 Reward Oracle 上运行在线 `FlowGRPOTrainer` 闭环验证；
     - 报告 JSON 新增机器可审计字段 `"mock_fallbacks_used": []`（`real-gpu` 下必须为空列表，非空即退码 `40`！）。
  2. [scripts/run_gpu_smoke.py](../../../scripts/run_gpu_smoke.py)：支持传入真实黄金 FGPP 帧目录替代 64×64 常量深度合成帧，严格区分 `real_weights` 与 `mock` 烟测结果。
  3. 同步更新 [workenv/google-colab/README.md](../../../workenv/google-colab/README.md)（补齐 E5/E6/E7 说明与 `runtime.unassign()` 检查点）。
- **验收标准 (DoD & `NEG-M91-02`)**：
  - `tests/test_colab_runner_contracts.py`（CPU 可跑）：AST/静态断言 `real-gpu` 路径零调用 `build_mock_dit_backbone`、未知 stage 返回 `50`、`--exp all` 覆盖全部 7 项；
  - Colab L4/A100 实卡验收：`colab_runner.py --mode real-gpu --exp all` 全 7 项通过且 `"mock_fallbacks_used": []`，结束后执行 `runtime.unassign()`。
- **验证命令**：`uv run pytest tests/test_colab_runner_contracts.py -v`

### `PR-M91-03` `[Colab GPU Window]`: 离线库 vs HTTP `dervgen_serving` 实卡 Parity 与 CUDA VRAM LRU 压测
- **根治缺陷**：`PR-M91-02` 真实缺口（全仓 0 项离线库 vs HTTP 侧车数值一致性测试 + 无真实 CUDA `torch.cuda.memory_allocated()` 显存驱逐/泄漏压测）。
- **核心改动**：
  1. 新建 `tests/test_serving_parity_gpu.py`（标记 `@pytest.mark.gpu_smoke`）与独立执行脚本 `scripts/run_serving_parity_suite.py`：
     - 拉起本地 `127.0.0.1` `dervgen-serving` HTTP 进程，对同输入同随机种子比对「进程内直接调上游库」vs「经 HTTP `/v1/{service}` 推理」的数值 Parity：
       - `sam2`：前景掩码 IoU `>= 0.995`；
       - `dinov2_embed`：L2 归一化特征余弦相似度 `>= 0.9999`；
       - `trellis2_4b`：导出网格 Chamfer 距离 `<= 0.5 mm` / 顶点数偏差 `<= 1%`；
       - `diffusion_renderer` / `open_delight`：4D `albedo` / `normal` / `depth` PSNR `>= 42 dB`；
       - `gvhmr_motion` / `wham_comm`：世界系根轨迹与关节旋转误差 `< 1e-3 rad`；
     - **真实 CUDA VRAM LRU 驱逐压测**：在单卡 T4 (16 GB) / L4 (24 GB) 上连续轮换调用 4+ 重模型，校验 `VRAMBudgetManager` 触发真实驱逐 + `torch.cuda.empty_cache()`，全程零 `CUDA OutOfMemoryError`，且 3 轮循环后常驻显存漂移 `< 128 MiB`（零句柄泄漏）。
- **验收标准 (DoD)**：Colab L4/T4 实卡运行 `scripts/run_serving_parity_suite.py --json` 全部 Parity 与 VRAM 驱逐断言通过并归档 JSON 报告至 Drive。

### `PR-M91-04`: 全域商用防火墙与安全边界终审门禁
- **根治缺陷**：`REVIEW-PR414` 检出的商用合规残留缺口（`ProviderRouter` 未并入 `FACE_TEX_MODEL_PROFILES`/`sam2`/`hunyuan3d_part`/`hairstep`、旧 RFC-0094 适配器策略核验、训练/推理跨模块端到端防火墙验证）。
- **核心改动**：
  1. [python/synapse/orchestration/provider_router.py](../../../python/synapse/orchestration/provider_router.py)：将 `FACE_TEX_MODEL_PROFILES` 与 `couture`/`domains` 模型档案统一并入路由许可矩阵，确保 `commercial_only=True` 对所有域 100% 生效（含自动降级至商用替代模型或 Fail-Closed 抛 `10`）；
  2. [python/dervgen_serving/server.py](../../../python/dervgen_serving/server.py)：启动自检断言所有已注册适配器均显式声明 `commercial_allowed: bool`，未声明者禁止注册（防未来新适配器漏标合规属性！）；
  3. 新建 `tests/test_commercial_firewall_e2e.py`：一网打尽式端到端回归测试矩阵，同时覆盖：
     - `ProviderRouter(commercial_only=True)` 全档案拦截；
     - `ServingEngine(commercial_only=True)` 对新旧全量 38 个服务（含 `gvhmr`, `smirk`, `hamer`, `decloth`, `gvhmr_motion`, `diffusion_renderer`, `hunyuan3d`, `arcface_r100`）的非商用 403 拦截；
     - `FeatureStoreBuilder` / `LocalDPO` / `JevDefectFactory` / `QuadCorpusIngestor` / `MotionBenchManifest` 商业训练池零污染校验。
- **验收标准 (DoD)**：`tests/test_commercial_firewall_e2e.py` 100% 绿灯，新增任意未声明 `commercial_allowed` 的适配器在 `ServingEngine` 初始化即被拦截。
- **验证命令**：`uv run pytest tests/test_commercial_firewall_e2e.py tests/test_license_isolation.py tests/test_plan0196_serving_dinov2_and_live_cli.py -v`

### `PR-M91-05`: 双端全量验收报告刷新、文档/技能同步与 `M88–M91` 封板收口
- **前置条件**：`PR-M88-01..07`、`PR-M89-01..06`、`PR-M90-01..06`、`PR-M91-01..04` 全部合入 `main`。
- **核心交付**：
  1. 在 `ubuntu24`（含原生 `@aether//geo` + `@aether//metrics`）运行全量静态门禁、全量单测与 `scripts/run_cpu_verification.py --exp all`，刷新 [data/manifests/ubuntu24_cpu_verification_report.json](../../../data/manifests/ubuntu24_cpu_verification_report.json)（完整记录 E1–E7、50 场景、`sha256_checked: true`）；
  2. 归档 Colab L4/A100 实卡 E1–E7 与 Serving Parity 报告摘要；
  3. 同步更新全仓活文档与 Built-in Skills：
     - [ARCHITECTURE.md](../../../ARCHITECTURE.md)（Stage 总数 `28 → 31`、新下沉模块与更新后的目录树/阈值表）；
     - [docs/IMPLEMENTATION_PLAN.md](../../IMPLEMENTATION_PLAN.md)（标记 §4.21 `M88–M91` ✅ 已完成并补齐 PR 编号与实测指标）；
     - [docs/plan-pipeline-eval-and-dataset-closure.md](plan-pipeline-eval-and-dataset-closure.md) 及 4 份子计划更新状态并按需归档；
     - [docs/index.md](../../index.md)、[docs/plans-and-audits-index.md](../../plans-and-audits-index.md) 与 `.agents/skills/synapse-overview/SKILL.md` / `.agents/skills/synapse-colab-testing/SKILL.md` 同步最新能力与退出码契约。
- **封板终审门禁（全部 0 错误方可合入）**：
  ```bash
  just py-lint
  uv run mypy --strict python/synapse python/dervgen_serving tests/ scripts/ tools/
  uv run pytest tests/ -q
  python3 tools/import_dag_guard.py --check
  python3 tools/wire_guard.py --check --require-aether --require-style
  python3 scripts/check_doc_links.py
  ```
