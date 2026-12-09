---
type: Implementation
title: "PLAN-GNM-HEAD-INTEGRATION: Google GNM (gnm-v3) 商用 SOTA 人头拓扑、拟合与口腔眼眸接入计划"
description: "严格遵循 GOVERNANCE.md §10 Tier Q1 单仓隔离准则，分 4 个原子 PR（PR-GNM01 ~ PR-GNM04）在 synapse 内完成 Google GNM Head (v3.0, Apache-2.0) 纯 NumPy 运行时、UV 接缝拆角皮肤子网、68 点重心拟合、FaceTexBench-v2 消融实证及 ComposableHuman/Viseme 口腔眼眸联动。"
tags: [synapse, plan, gnm, facial_texture, face_reconstruction, 3dmm, udim, viseme, benchmark]
status: active
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2028-12-09T00:00:00Z
related_repos: [synapse]
---
# Google GNM (`gnm-v3`) 人头模型接入实施计划 (`PR-GNM01 ~ PR-GNM04`)

- **计划版本**: `v1.0`
- **基线起点**: `dervgen/synapse` @ `ef5b1a0` (`v7.2.0` + `PR #413` 合入后主干)
- **前置架构规约**: [`SYN-RFC-0072 §10`](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md#gnm-v3-addendum)
- **执行模型标识**: `[gemini4-hydrogen]`
- **交付规模**: **4 个单仓原子 PR（`PR-GNM01 ~ PR-GNM04`，全部严格收敛在 `synapse` 仓库）**

> [!IMPORTANT]
> **治理与合规硬约束（对齐 `all-overview/rfcs/GOVERNANCE.md §10` & [`AGENTS.md`](../AGENTS.md)）**：
> 1. **Tier Q1 单仓实验隔离**：在 `synapse` 内完成真权重加载、`FaceTexBench-v2` 量化对比与商用 SPDX 净室核验之前，**严禁**向 `aether` / `fulgur` / `caelum-core` / `foundary` / `asset-forge` 提交跨仓 Schema 或引擎枚举变更。
> 2. **零新增核心依赖 (`R-PY-01`)**：[`pyproject.toml`](../pyproject.toml) 根依赖保持 `[numpy, pydantic]`。GNM 核心推理（线性形变基 + 4 关节 LBS + pose correctives）以**纯 NumPy 零依赖实现**，外部 `gnm` 包或 `torch` 仅作为可选懒加载路径。
> 3. **权重不入 Git & Fail-Closed (`NEG-FT01` / `NEG-FT02`)**：`gnm_head.npz`（`53,328,601` 字节，SHA256 `61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb`）通过本地/CAS 路径或 `SYNAPSE_GNM_HEAD_NPZ` 注入，严禁入 Git；缺失权重时按 `ExitCode 20/30` 显式报错，严禁静默伪造或退回程序化椭球。
> 4. **第三方贴图净室隔离 (`R-LIC-01`)**：`google/GNM` 代码与 `google/gnm-v3/v3_0/gnm_head.npz` 均为 **Apache-2.0 (`commercial_allowed=True`)**；第三方基于 FFHQ 衍生的 `CC BY-NC-SA` 皮肤贴图严禁接入商用轨。
> 5. **Worktree 隔离与 5-Tier DAG**：严禁直推 `main`，每次修改必过 `ruff`、`mypy --strict`、`tools/import_dag_guard.py --check`、`tools/wire_guard.py --check` 与 `scripts/check_doc_links.py`。

---

## 1. 实核 GNM Head v3.0 技术基线

经对 `google/GNM` 源码与 `google/gnm-v3` (`v3_0/gnm_head.npz`) 实盘文件核验，关键几何与工程边界如下：

| 维度 | 实测规格 (`gnm_head.npz` v3.0) | 对 `synapse` 的工程影响与适配要点 |
|---|---|---|
| **总网格规模** | `17,821` 顶点 · `17,662` 四边面 · `35,324` 三角面 | 显著高于 `dervgen_head_v1`（2,640 顶点）与 `FLAME`（5,023 顶点），需保持向量化光栅与树查询性能 |
| **参数维度** | `identity=253` (`170` head + `3` eyes + `80` teeth)<br/>`expression=383` (`100` L-eye + `100` R-eye + `150` lower-face + `32` tongue + `1` pupils)<br/>`joints=4` (`neck`, `head`, `left_eye`, `right_eye`) + `pose_correctives_regressor` `(36, 53463)` | 远超当前程序化椭球的 `8+8` 维；须对高维 BA 施加分组 Tikhonov 先验正则防止单图过拟合 |
| **坐标与尺度** | 右手系 **Y-Up `+Z` 前向 `+X` 角色左侧**，单位**米**；颈肩底部在 `y ≈ 0.066 m`、静止鼻尖在 `(0.0001, 0.2683, 0.1465)`、皮肤质心 `(0, 0.2555, 0.0530)` | 朝向与 `synapse` 100% 一致，但中心相对 `dervgen_head_v1` 偏高；`CanonicalHeadTemplate("gnm_v3")` 默认施加 `(0.0, 0.275, 0.025) m` 颅骨居中偏移对齐五官原点，避免 `UVTransferLUT` 26 cm 错位 |
| **UDIM 与 UV 接缝** | 6 个组件 / **7 个 UDIM Tile**（`35,324` 全覆盖、`0` 未分配）：`1001` skin（`24,820`）、`1002/1003` 左眼内/外（`744/768`）、`1004/1005` 右眼内/外（`744/768`）、`1006` 上下齿龈（`5,656`）、`1007` 舌头（`1,824`）；`triangle_uvs` 皮肤存在 `419` 处接缝角点 | **关键坑点**：直接压缩为 `vertex_uvs` 会撕裂后脑/颈部 UV 接缝；提取 `1001` 皮肤子网时按 `(orig_vert, round(u, 6), round(v, 6))` 拆角，产生 `12,608` 渲染顶点（含 `+142` 拆分顶点）并保留 `render_to_gnm_vertex` / `gnm_to_first_render_vertex` 双向索引 |
| **内置语义与锚点** | 自带 **46 个解剖顶点组**（含 `forehead_region`、`nose_region`、`left/right_cheek_region`、`ears`、`eye_sockets` 等）与 `head_sparse_68.txt`（68 点 3-顶点重心权重，**0-based 顶点索引**） | 直接复用官方 68 点重心锚点（切记 **0-based** 不可减 1）；映射至 12 区 `FACE_UV_REGIONS` 时对齐观察者视角左右 chirality（GNM `+X` `left_*` ↔ 图像右 `+X` 侧、GNM `-X` `right_*` ↔ 图像左 `-X` 侧），并标定离线先验坐标 |

### 1.1 关键契约与防踩坑细则

1. **0-based 关键点索引契约**：`google/GNM` 的 `head_sparse_68.txt` 每行 `v0 w0 v1 w1 v2 w2` 为 **0-based 顶点索引**（非 OBJ 1-based）；误做 `index - 1` 会导致静止鼻尖 `#30` 偏移 `~1.4 cm`、整体最大偏移达 `7.3 cm`。
2. **左右手系 / Chirality 映射**：`synapse.recon.face_tex` 的 `FACE_UV_REGIONS` 遵循观察者图像左右（`-X / u < 0.5` 为 `left_cheek`/`left_ear`，`+X / u > 0.5` 为 `right_cheek`/`right_ear`），与 GNM 角色本体坐标系（`+X` 为 `left_*`）相反；光栅化 GNM 皮肤顶点组到 12 区掩码时须显式对齐，确保与 `build_anatomical_region_masks("gnm_v3")` 及 `UVTransferLUT` 空间一致。
3. **UDIM `1001` 实测 UV 质心参考**（`+U` 左→右、`+V` 底→顶）：`forehead (0.500, 0.715)`、`left/right_brow (0.425/0.575, 0.666)`、`left/right_eye_socket (0.427/0.573, 0.626)`、`nose (0.500, 0.565)`、`left/right_cheek (0.401/0.599, 0.464)`、`upper_lip (0.500, 0.484)`、`lower_lip (0.500, 0.452)`、`chin (0.500, 0.384)`、`ears (0.145/0.855, 0.603)`。
4. **纯 NumPy 前向求值等价门禁**：在同随机 `(identity, expression, rotations, translation)` 输入下，纯 NumPy 运行时与 `google/GNM` `gnm_numpy.GNM` 顶点/关节位置最大绝对误差 `<= 1e-6`；`dervgen_head_v1 <-> gnm_v3` `UVTransferLUT` 往返迁移 `PSNR >= 38 dB`、法线方向误差 `<= 1.5°`。

---

## 2. 四张原子 PR 拆解 (`PR-GNM01 ~ PR-GNM04`)

```mermaid
flowchart LR
    G01["PR-GNM01<br/>gnm_v3 Schema/Profile + 纯NumPy运行时<br/>UV拆角皮肤子网 + 68点锚点 + 真实解剖UV掩码"]
    G02["PR-GNM02<br/>重心关键点BA拟合 (CPU+GPU)<br/>GnmNumpyBaFitter + dervgen_serving face_gnm_fit"]
    G03["PR-GNM03<br/>FaceTexBench-v2 gnm_v3 消融轨<br/>真权重垂直切片实测 + 肤色/换光/传递对比"]
    G04["PR-GNM04<br/>UDIM 1002..1007 口腔眼眸 GLB 导出<br/>+ viseme_performance 舌颌驱动 + 跨仓RFC决策"]

    G01 --> G02 --> G03 --> G04
```

| PR 编号 | 分支名 | 预估规模 | 核心文件范围 | 验收标准与门禁 | 状态 |
|---|---|---:|---|---|---|
| **`PR-GNM01`** | `feat/gnm-01-plan-and-core` | ~550 行 | `python/synapse/recon/face_tex/schemas.py`, `python/synapse/models/profiles.py`, `python/synapse/recon/face_tex/gnm_model.py`, `python/synapse/recon/face_tex/data/gnm_head_sparse_68.txt`, `python/synapse/recon/face_tex/topology.py`, `python/synapse/recon/face_tex/__init__.py`, `pyproject.toml`, `tests/test_face_tex_gnm_model.py`, `tests/test_face_tex_schemas.py` | 1. `CANONICAL_UV_SPECS["gnm_v3"]` (`commercial_allowed=True`, `Apache-2.0`) 与 `FACE_TEX_MODEL_PROFILES["gnm_v3_head"]` 注册并过 `--commercial-only`；<br/>2. 纯 NumPy 解析 `gnm_head.npz`（LBS + pose correctives + 0-based 68 点重心 + UDIM 拆角皮肤子网 `12,608` 顶点零撕裂）；<br/>3. 合成 GNM 夹具 + 本地真实 `gnm_head.npz` 验证前向几何、`UVTransferLUT` (`dervgen_head_v1 <-> gnm_v3`) `PSNR >= 38 dB` / 法线 `<= 1.5°`；<br/>4. `ruff` / `mypy --strict` / `import_dag_guard` / `wire_guard` / `check_doc_links` 全绿 | 🔲 待开始 |
| **`PR-GNM02`** | `feat/gnm-02-barycentric-ba-and-serving` | ~520 行 | `python/synapse/recon/face_tex/fitting.py`, `python/dervgen_serving/studio_adapters.py`, `python/dervgen_serving/schemas.py`, `tests/test_face_tex_gnm_fitting.py` | 1. `CanonicalHeadTemplate` 与 `LandmarkPcaBaFitter` 支持任意 3 顶点重心关键点（兼容单点）；<br/>2. 新增 `GnmNumpyBaFitter`（支持关节旋转 + 分组正则化 253/383 拟合）与 `face_gnm_fit` serving 端点（含 `gnm_pytorch` 轮廓/光度精修，缺权重 Fail-Closed `30`）；<br/>3. 注册 `gnm_ba` 拟合后端并在多视角测试上重投影误差 `< 1.5 px` | 🔲 待开始 |
| **`PR-GNM03`** | `feat/gnm-03-bench-v2-ablation-and-real-weights` | ~450 行 | `benchmarks/face_tex_bench/recipes_v2.yaml`, `python/synapse/bench/face_tex_ablation.py`, `scripts/run_face_tex_bench.py`, `tests/test_face_tex_gnm_bench.py` | 1. 在 `FaceTexBench-v2` 新增 `gpu_commercial_gnm` / `cpu_gnm` 对照轨；<br/>2. 于 `ubuntu24` 与 Colab 实跑真实 `gnm_head.npz` 端到端垂直切片（Track A 20 例 + Track B 8 例），输出与 `dervgen_head_v1` / `flame_2023` 的实测对比数值（`NEG-FT08/09` 全绿） | 🔲 待开始 |
| **`PR-GNM04`** | `feat/gnm-04-oral-ocular-rig-and-viseme` | ~550 行 | `python/synapse/recon/face_tex/packager.py`, `python/synapse/recon/viseme_performance.py`, `python/synapse/recon/composable_human.py`, `tests/test_gnm_oral_ocular_glb.py` | 1. 将 UDIM `1002..1007`（双层眼球、上下齿龈、舌头）子网格与材质槽导出至 `ComposableHuman` `.glb`；<br/>2. 建立 `383 -> ARKit52 + 15-Viseme`（含舌位 `TH/DD/RR/nn`）线性混合映射矩阵；<br/>3. 汇总实测报告决定是否向 `all-overview` 提起跨仓晋升 RFC | 🔲 待开始 |

---

## 3. 阶段性退出门禁与跨仓晋升条件

仅当 **`PR-GNM01 ~ PR-GNM03`** 全部合入 `synapse/main`，且满足以下全部条件时，才允许向 `all-overview` 提议将 `gnm_v3` 升级为生态跨仓（`aether` / `fulgur` / `asset-vault` / `asset-forge`）公共标准头部资产：

1. **真权重垂直切片实证**：在 `ubuntu24`（NumPy CPU）与 GPU 节点使用真实 `google/gnm-v3` (`gnm_head.npz`) 完整跑通 `Stage 1 -> Stage 5 -> FaceTexBench-v2`；
2. **量化收益证明**：商用轨相对程序化 `dervgen_head_v1` 在侧脸轮廓、重打光一致性（`light_flip_albedo_delta_e00`）或 Holdout-CV 指标上有可验证的净提升，且 `NEG-FT09` 肤色公平性极差 `<= 2.5`；
3. **SPDX 净室归档**：确认全程零混入 `CC BY-NC-SA` 第三方纹理，且 `gnm_head.npz` 的 SHA256 与离线分发源（Google Drive / CAS）已固定。
