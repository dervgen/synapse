---
name: synapse-review
description: "synapse Layer 2.5 AI 3D 流水线专属零信任 Review 技能：联动 review-framework、数学/渲染/跨仓专项，专检原生边界、46 Serving 锁步、3DGS SH/COLMAP 与防蒸馏。"
---

# 🧠 `synapse` 专属 Review 技能 (Layer 2.5 · AI 原生 3D 资产流水线)

> **三向 Review 联动**：
> - **继承 Layer 1 总控**：`all-overview/devenv-skills/skills/review-framework/SKILL.md`
> - **绑定 Layer 2A 跨仓专项**：`review-math-and-coord` · `review-rendering-systems` · `review-cross-repo-integration`（涉 `dervgen_serving` / 鉴权 / FinOps 加挂 `review-backend-and-security`）
> - **必读本仓核心手册**：[`docs/core-handbook.md`](../../../docs/core-handbook.md)

---

## 1. 上下游跨仓互调路由表

`synapse` 处于 **Layer 2.5**（Python 保留域，原生调用 `aether`/`wgp`/`fulgur`/`caelum-core`；与同层 `soma` 保持零直接依赖）：

| 本仓变更触发面 | 必联邻居 `<repo>-review` 技能 | 联合核查契约 |
|---|---|---|
| `render_core/coord_bridge.py` · `fgpp/` · `recon/{gaussian_splat_ir,_spz_v2,tracking}.py` | `aether-review` · `fulgur-review` · `caelum-core-review` | FGPP v1.0 15-ch EXR (`wire_guard`)、无 Condon-Shortley 实球谐、COLMAP `w2c` 与 `aether-py cp312` |
| `recon/wgp_geo/` · `reverse/` | `wgp-review` · `grand-studio-review` | `WGP-Geo` 语义 IR 与无直连桌面端边界 |
| `python/dervgen_serving/` (46 服务) | `foundary-review` | 46:46 锁步 `foundary/internal/service/serving_recipes.go`、SPDX `commercial_allowed` 与 `18 GB` VRAM 门禁 |
| `pipeline/stages/` (43 Stage) · `adapters/` | `render-farm-review` · `asset-vault-review` · `forgekit-review` | RFC 0039 `JobBundle`、11 项退出码与 NB3 `ExitCode 42` 防蒸馏锁 |

---

## 2. 本仓专属深度 Review 检查清单

### P0 · 硬阻断项
1. **原生边界与依赖破防**：引入纯 Python 3D/物理替代库（`pyrender`/`moderngl`/`pybullet`/`pythreejs`）或已退役 PyPI 包；`pyproject.toml` 含 `file://`；`synapse` 反向导入 `dervgen_serving`；客户端可覆写 `strict_real_3d`/`allow_mock` 或用 `Tier-S/C` 合成图混入 `Tier-G`/`Visual-JEV`。
2. **坐标/球谐/四元数错**：手写 OpenCV↔Canonical 基底矩阵绕过 `coord_bridge`；混淆 `w2c` 与 `c2w`；3DGS SH 混入 Condon-Shortley `(-1)^m` 相位；混淆 `_spz_v2` `(w,x,y,z)` 与 `RelightableGaussianSplatIR` `(x,y,z,w)`；未校验 `sh_rest` 坐标系。
3. **防蒸馏与 Serving 安全漏洞**：4 条训练摄取管线漏拦 `training_allowed=false`（必须 `ExitCode 42`）；`SceneLayerNb3Bridge` 未遮罩像素 `max_abs_diff != 0`；非回环 Serving 缺鉴权令牌或放行 `test_fixture_override`；直连 `asset-vault` DB/凭据。
4. **Colab / GPU 致命坑**：在 Colab 跑 C++ 编译或混用 Python 3.13 加载 `cp312` `.so`；`TripoSG` 漏传 `use_flash_decoder=False`；GPU 作业结束未停机清 `0600` rclone 配置（`SESS != 0`）。

### P1 · 契约与一致性项
1. **46 服务与退出码漂移**：增改 `dervgen_serving` 适配器未同步 `foundary/serving_recipes.go` 或未标注 `commercial_allowed`；未实现分支返回 `0` 而非退出码 `50`。
2. **导入与卫生退化**：`import synapse` 触发 GPU/权重/网络副作用；破坏 5 层 `import_dag_guard` 或 `loc_entropy_ratchet.json`。

### P2 · 工程卫生项
1. **类型与格式门禁**：`just pre-pr`（`ruff` + `mypy --strict` + 全部 7 项脚本守卫）与 `just verify-cross-repo` 全绿。

---

## 3. 反假绿陷阱与必跑 Tier 1 门禁

- **本仓高频假绿陷阱**：只跑 `pytest` 跳过 `test_python_native_boundary.py` / `wire_guard.py` / `architecture_hygiene_guard.py`；在 CPU 环境用 mock 放过 18 GB VRAM 门禁或 `ExitCode 42` 负例。
- **必跑命令**：
```bash
just pre-pr
just py-test tests/ -q
just verify-cross-repo
just serving-parity
```
