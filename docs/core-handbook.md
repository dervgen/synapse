---
type: Guide
title: "synapse 核心手册：核心概念、规则、隐含约定与核心流程"
description: "DervGen Layer 2.5 AI 原生 3D 资产构建流水线算法核 synapse 的核心手册，涵盖 28 子包 5 层 DAG、dervgen-serving 46 服务、3DGS SH/COLMAP 坐标、11 退出码与 Colab cp312/VRAM 约定。"
tags: [handbook, core-concepts, rules, conventions, workflows, synapse]
status: active
last_revised: 2027-01-02
stale_after: 2027-07-02T00:00:00Z
related_repos: [synapse, all-overview, aether, wgp, fulgur, caelum-core, foundary, render-farm, asset-vault, grand-studio]
---

# `synapse` 核心手册（Layer 2.5 · AI 原生 3D 资产构建流水线算法核）

> **仓库定位**：DervGen Layer 2.5 合法 Python 保留域（`synapse@9.2.2` + 单向推理伴生包 `dervgen-serving@1.1.2`），面向电影与游戏生产整合 AI 3D 重建/原生生成、AI 动捕/绑骨/数字人 PBR、`WGP-Geo` 大模型建模与 `Visual-JEV` / 3D RLVR 飞轮，并严格调用 `aether`/`fulgur`/`caelum-core` 原生经典内核。
> **关联 Review 技能**：[`.agents/skills/synapse-review/SKILL.md`](../.agents/skills/synapse-review/SKILL.md)

---

## 1. 核心概念 (Core Concepts)

| 核心层级 / 模块 | 权威载体 | 语义边界与职责 |
|---|---|---|
| **28 子包 5-Tier 导入 DAG (`python/synapse/`)** | **T0**: `render_core`/`fgpp`/`bridge` · **T1**: `io`/`style`/`metrics`/`models`/`orchestration` · **T2**: `adapters`/`audio_physio`/`composite`/`couture`/`inspect`/`mocap`/`physics`/`recon`/`refine`/`reverse`/`terrain` · **T3**: `bench`/`morph`/`rl`/`rsi`/`training`/`video_legacy` · **T4**: `pipeline` (43 无状态 Stage)/`viewer`/`cli` | 4 大混合流水线：A) AI 3D 重建/生成 → `@aether//geo` 重拓扑/UV/烘焙；B) AI 动捕/绑骨/皮肤 PBR → `@aether//animation` + `fulgur::dynamics`；C) LLM/VLM `WGP-Geo` 确定性建模；D) `Visual-JEV` / Best-of-N / Flow-GRPO 后训练飞轮。 |
| **单GPU 推理 Sidecar (`python/dervgen_serving/`)** | 46 个规范推理服务 + `VRAMBudgetManager` | 单向依赖 `synapse`（`synapse` 严禁反向导入）；由 Go `foundary (:8082)` 控制（`127.0.0.1:8080`），与 `foundary/internal/service/serving_recipes.go` 严格 46:46 锁步。 |
| **跨语言原生桥 (`bridge/`, `fgpp/`)** | `aether-py` (私有 PyPI) · `fulgur_bridge` · `caelum_bridge` · `wire_guard.py` | FGPP v1.0 15 通道 EXR（34 B/px）对齐 `aether/fgpp/fgpp_types.h`；`coord_bridge` 全量委托 `aether.coord.with_coord_system`。 |

**明确非职责边界 (`ARCHITECTURE.md` NG-1..NG-7)**：绝不做常驻业务 HTTP/gRPC 微服务、DB 或任务队列（归 `render-farm`/`foundary`）；绝不重造经典几何/FEM/物理/光栅引擎；绝不直连 `asset-vault` DB/凭据（仅走 RFC 0039 `JobBundle`/预签名 URL）；严禁被桌面端（`grand-studio`/`kalpa`）直接 `import`；不承载交互 3D 视口或 MCP 编排（归 `forgekit`/`grand-studio`）；严禁客户端覆写 `strict_real_3d=True`/`allow_mock=False` 或将 `Tier-S/C` 合成数据混入 `Tier-G`。

---

## 2. 核心规则 (Explicit Rules & Invariants)

1. **Python 保留域原生内核边界 (`tests/test_python_native_boundary.py`)**：严禁引入纯 Python 3D/物理替代库（`pyrender`/`moderngl`/`vispy`/`pygame`/`panda3d`/`ursina`/`pybullet`/`pymunk`/`pythreejs`）或已退役 PyPI 包（`dervgen-wgp`/`fulgur`/`caelum-core`）；`pyproject.toml` 禁 `file://` 本地覆盖，通过 `uv.lock`（`uv sync --frozen`）锁定私有 PyPI `aether-py`；基础依赖仅 `numpy`/`pydantic`/`jsonschema`，`import synapse` 零 GPU 分配/权重加载/网络 IO；`SYNAPSE-ONLY` CPU 参考光栅仅允许用于 `Tier-S/C` 单测，严禁送入 `DINOv2`/`LPIPS`/`Visual-JEV`/`Tier-G`。
2. **5 层 DAG、FGPP 线格式与架构卫生守卫**：`import_dag_guard.py`、`architecture_hygiene_guard.py`（AST 安全/SPDX/LOC 熵棘轮/Tier-S/C/G 溯源）、`wire_guard.py` 与 `verify_cross_repo_contracts.py`（11/11 跨仓契约）全部强制 `--check`。
3. **Serving 安全与 RFC 0146 防蒸馏硬锁**：非回环 `--host` 缺 `DERVGEN_SERVING_AUTH_TOKEN` 直接 Fail-Closed；客户端传 `test_fixture_override`/`_synthetic_fixture` 返 `503`；46 个适配器全声明 `commercial_allowed` 对齐 `synapse.models.spdx`；`SceneLayerNb3Bridge` 强制 `> 127` 掩码、零未遮罩漂移（`max_abs_diff == 0`）与 `.meta.json` (`training_allowed=false`)，全部 4 条训练摄取管线遇之必返退出码 **`42`**。
4. **15 分钟 HITL 熔断与白模下限**：角色白模顶点数 `>= 1500` + 关节化肢体；长耗时生成强制 900s HITL 熔断（`PersistentHitlLedger`）。

---

## 3. 隐含约定 (Implicit Conventions & Gotchas)

1. **3DGS 实球谐无 Condon-Shortley 相位与四元数序 (`gaussian_splat_ir.py`, `_spz_v2.py`)**：`evaluate_real_sh_basis_l3` 采用 Sloan/Inria 无 `(-1)^m` 相位正交实球谐（`Y_{l,m}(-d) = (-1)^l Y_{l,m}(d)`）；`_spz_v2.py` 以精确 15 元符号向量 `_OPENCV_TO_CANONICAL_SH_SIGNS` 转换 OpenCV RDF ↔ Canonical RUB，且对非 `{DERVGEN_CANONICAL, OPENCV}` Fail-Closed；注意 `GaussianSplatCloud`/`_spz_v2.py` 四元数为 **`(w,x,y,z)`**，而 `RelightableGaussianSplatIR` 线格式为 **`(x,y,z,w)`**。
2. **COLMAP/OpenCV `w2c` 相机约定 (`tracking.py`, `coord_bridge.py`)**：`CameraExtrinsics.transform` 严格存储 OpenCV **world-to-camera (`w2c`, `+Z` 前)**，世界中心 `-R^T @ t`；全部坐标变换必须经 `coord_bridge` 调 `aether.coord.with_coord_system`（禁手写基底矩阵）；USD 打包器取逆 `c2w = inv(w2c)`。
3. **11 项确定性 CLI 退出码 (`synapse.errors`)**：`0` OK / `10` 契约/FGPP/SPDX 错 / `20` 资产缺失或哈希错 / `30` VRAM OOM / `40` 15m HITL 熔断或质检不达标 / `42` `ANTI_DISTILLATION_VIOLATION` / `43` 动镜未锚定编辑 / `50` 未实现（绝不返 0）/ `60` Reward Hacking / `61` Flow-GRPO 零方差 / `62` 物理求解发散。
4. **Colab `cp312` ABI 与显存预算硬门槛 (`vram_manager.py`, `face_morph_edit.py`)**：Colab 默认 Python 3.13 与 Ubuntu 预编 `aether_*.so`（`cp312`）ABI 冲突，必须在 Colab 建 `/content/venv312` 并按双账号流程运行、退出清空 `0600` rclone 配置且核验 `SESS == 0`；`VRAMBudgetManager` 91% 安全上限（T4 `14.5 GiB` 仅 FP16 / L4 `22.5 GiB` / A100-40G `37 GiB`），连续 3 次残留 `> 1.5 GiB` 触发优雅重启；`TRELLIS2_MIN_VRAM_GB = 18.0` 拒收 16 GB T4；Wan 2.1 `umt5-xxl` 需 `T4 --high-mem` 或 L4/A100，`TripoSG` 必传 `use_flash_decoder=False` 防 NaN 网格。

---

## 4. 核心流程 (Core Workflows & Cross-Repo Handoffs)

### 4.1 混合 3D 生产与跨仓契约流

```text
JobBundle (render-farm :8084 / foundary :8082) -> synapse 43 无状态 Stage & dervgen-serving (46 服务)
  └─► 边界坐标归一化 (coord_bridge -> aether.coord) + 原生内核 (@aether//geo + fulgur + caelum-core)
        └─► FGPP 15-ch EXR / Visual-JEV 质检 + SPDX 防蒸馏校验 -> 预签名回传 asset-vault :8083
```

### 4.2 本仓 Tier 1 必跑门禁命令

```bash
# 1. 全套静态、DAG、架构卫生、FGPP 线格式与原生边界门禁
just pre-pr   # 等价于 just py-lint + just py-typecheck (mypy --strict)

# 2. 单元测试与跨仓契约/Serving 对账
just py-test tests/ -q
just verify-cross-repo
just serving-parity

# 3. 轻量基准冒烟
just recon-bench-fast && just wgp-roundtrip-bench-fast
```

---

## 5. 关联 Review 与权威入口
- 本仓专属 Review 技能：[`.agents/skills/synapse-review/SKILL.md`](../.agents/skills/synapse-review/SKILL.md)
- 权威入口：[`AGENTS.md`](../AGENTS.md) · [`ARCHITECTURE.md`](../ARCHITECTURE.md) · [`justfile`](../justfile) · [`tools/wire_guard.py`](../tools/wire_guard.py)
