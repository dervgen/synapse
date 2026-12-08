---
type: Implementation
title: "PLAN-FACE-TEX-BENCH-V2: 写实人脸 PBR 贴图重建完整评估体系分阶段落地计划 (Phase E1–E4)"
description: "基于 DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md 与 SYN-RFC-0072 的 FaceTexBench-v2 实施蓝图：按 Phase E1–E4（4 个原子阶段 / PR-FTE01..08）增量落地真 3D→2D→重建→3D 重打光往返工厂（NEG-FT08）、Model × R0..R5 二维消融引擎与 Track A 20 例 + Track B 8 例双轨数据集（Holdout-CV + Fitzpatrick I–VI 公平性护栏 NEG-FT09）、FaceJevCritic 10 探针 VLM/物理双审 + UV 热力图 + 4×微距切片 + 360° Light-Sweep/ARKit52 视频与 HTML v2 仪表盘，以及 baseline_v2 标定、测试指南与内置 Skill 封板。"
tags: [synapse, plan, benchmark, facial_texture, face_tex_bench, pbr, relighting, ablation, vlm_critic, evaluation]
status: superseded
created_date: "2026-12-07"
last_revised: "2026-12-08"
stale_after: 2028-12-07T00:00:00Z
related_repos: [synapse, aether, fulgur, caelum-core, foundary]
---
# PLAN-FACE-TEX-BENCH-V2：写实人脸 PBR 贴图完整评估体系落地计划 (`Phase E1–E4`)

- **设计依据**：[DESIGN: FaceTexBench-v2 完整评估体系架构设计](../../DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md) · [SYN-RFC-0072: FaceTexRecon-v1](../../SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md)
- **前置已封板底座**：[PLAN-M82-M86](PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md)（`PR #383–#390`，已合入 `FaceTexturePipeline` Stage 1–5 + `FaceTexBench-v1`）
- **对标成熟规范**：[PLAN-M77-M81: ReconBench-v1](PLAN-M77-M81-RECON-BENCH-V1.md) · [ReconBench-v1 测试指南](../../recon-bench-testing-guide.md)
- **日期**：`2026-12-07` · **执行标识**：`[gemini4-neon]`

---

## §1 实施目标与工程硬约束

1. **零破坏性演进**：完全保留 `FaceTexBench-v1`（`manifest_v1.json`、`baseline_v1.json`、`run_face_tex_bench.py --version v1` 及 37 个既有 `test_face_tex_*.py` 单测）向后兼容；新增 `v2` 全链路能力作为一等公民平滑接入。
2. **严守 5-Tier Import DAG (`tools/import_dag_guard.py --check`)**：
   - Tier 1 (`synapse.metrics.face_texture`)：双域指标扩展（UV 逐通道 GT 误差、FLIP/LPIPS 代理、SSS 背面轮廓光一致性、Fitzpatrick I–VI 跨肤色极差）。
   - Tier 2 (`synapse.inspect.face_jev_critic`)：10 项人脸专属 VLM 缺陷探针（支持 `Qwen2.5-VL` HTTP 端点 + 确定性启发式物理/图像回退 + `NEG-FT09` 不可覆盖硬门禁锁）。
   - Tier 3 (`synapse.bench.face_tex_rig`, `synapse.bench.face_tex_ablation`, `synapse.bench.face_tex_report`)：3D→2D→3D PBR 渲染往返工厂、`Model × R0..R5` 二维消融引擎、Track B `Holdout-CV` 评估器、UV 误差热力图、4×微距切片、H.264 扫光/表情视频及零 CDN HTML v2 仪表盘。
3. **零新增基础依赖**：`pyproject.toml` 核心依赖保持 `[numpy, pydantic]`；YAML/FFmpeg/OpenEXR/vLLM HTTP 均使用标准库或延迟加载，离线 CPU 环境（`ubuntu24`）全量单测与 `fast` / `cpu-replay` 100% 确定性跑通。
4. **防作弊红线全覆盖 (`NEG-FT01 ~ NEG-FT09`)**：特别将 `NEG-FT08`（新视角 $\ge 15^\circ$ + 光场与目录物理隔离）与 `NEG-FT09`（VLM 高分不可覆盖硬门禁 + Fitzpatrick I–VI 跨肤色 `light_flip_delta_e00` 极差 $\le 2.5$）写入自动化单测与运行时门禁。

---

## §2 四阶段原子 PR 执行矩阵 (`Phase E1–E4`, `PR-FTE01..08`)

| 阶段 | 原子任务 | 目标分支 / 范围 | 核心产出文件 | 量化验收门禁 | 状态 |
|---|---|---|---|---|:---:|
| **Prep** | **设计 & 计划入库** | `docs/face-tex-bench-v2-plan` | `docs/DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md`、`docs/plans/PLAN-FACE-TEX-BENCH-V2.md`、`docs/index.md`、`docs/plans-and-audits-index.md` | `scripts/check_doc_links.py` 0 断链 | ✅ `PR #392` |
| **Phase E1** | **`PR-FTE01..02`: 真 3D 往返渲染工厂 & 双域指标** | `feat/face-tex-bench-v2-e1` | `python/synapse/bench/face_tex_rig.py`、`python/synapse/metrics/face_texture.py`、`scripts/build_face_tex_bench_dataset.py`、`tests/test_face_tex_rig_and_roundtrip.py` | 真实 `3D GT → 2D 渲染 → FaceTexturePipeline Stage 1..5 → 新视角×新光场重渲染` 跑通；`NEG-FT08` 视角夹角 `23.0° >= 15°` 与光场/目录隔离单测全绿；SSS 背面光对 `thickness_map` 敏感度验证通过 | ✅ `PR #394` |
| **Phase E2** | **`PR-FTE03..04`: `R0..R5` 二维消融引擎 & Track A/B 双轨数据集** | `feat/face-tex-bench-v2-e2` | `benchmarks/face_tex_bench/recipes_v2.yaml`、`benchmarks/face_tex_bench/manifest_v2.json`、`python/synapse/bench/face_tex_ablation.py`、`scripts/fetch_face_tex_bench_assets.py`、`tests/test_face_tex_ablation_v2.py` | Track A 20 例（`FT01–FT20`）+ Track B 8 例（`RB01–RB08`）SPDX/SimHash64 校验通过；实测 `R1` 相对 `R0` 将 `light_flip_albedo_delta_e00` 降低 **82.2%**（`19.91 → 3.55`）；`NEG-FT09` 捕获并修复深肤色 `fitz_vi` 亮度截断偏差，极差降至 **`2.00 <= 2.5`** | ✅ `PR #396` |
| **Phase E3** | **`PR-FTE05..06`: `FaceJevCritic` 10 探针 + 热力图 + 4×微距 + 扫光/表情 MP4 + HTML v2** | `feat/face-tex-bench-v2-e3` | `python/synapse/inspect/face_jev_critic.py`、`python/synapse/bench/face_tex_report.py`、`tests/test_face_jev_and_report_v2.py` | 10 探针结构化 JSON + `NEG-FT09` 不可覆盖硬门禁单测全绿；生成 UV $\Delta E_{00}$/法线热力图、4×毛孔/眼角/虹膜切片、H.264 扫光/表情动画与零 CDN 交互 HTML v2 仪表盘 | ✅ `PR #397` |
| **Phase E4** | **`PR-FTE07..08`: v2 CLI 接入、`baseline_v2` 标定、测试指南与内置 Skill 封板** | `feat/face-tex-bench-v2-e4` | `scripts/run_face_tex_bench.py`、`scripts/run_face_tex_bench_nightly_gpu.py`、`benchmarks/face_tex_bench/{baseline_v2.json,README.md}`、`justfile`、`docs/face-tex-bench-testing-guide.md`、`.agents/skills/synapse-face-tex-bench/SKILL.md`、`AGENTS.md`、`tests/test_face_tex_bench_v2_cli.py` | `ubuntu24` 实跑 `FaceTexBench-v2 --mode fast`（`exit_code=0`, `composite_score=84.27`, `fairness_spread=2.00`）+ 全量 52 项单测与 `ruff` / `mypy --strict` / `import_dag_guard` / `check_doc_links` 全绿封板 | ✅ 本 PR 封板 |

---

## §3 各阶段详细接口与契约

### 3.1 Phase E1 (`face_tex_rig.py` & `face_texture.py`)
- **相机阵与光场隔离 (`NEG-FT08`)**：
  - 输入相机阵：`rig_1v_front`（1 视角）、`rig_5v_arc`（`[-40°, -20°, 0°, +20°, +40°]`）、`rig_orbit_60f_expr`（可配帧数转头 + ARKit52 表情峰值序列）；
  - 隔离评测阵：`rig_eval_novel_8v`（8 个新仰俯/侧脸视角，保证与所有输入视角球面夹角 $\ge 15^\circ$）；
  - 输入光场：`Light-LeftKey`、`Light-RightKey`、`Light-WarmIndoor`、`Light-HarshOil`；
  - 隔离评测光场：`Eval-Studio-3Point`、`Eval-Opposite-Hard`、`Eval-Overcast-HDRI`、`Eval-Rim-Backlight-SSS`；
  - `assert_face_eval_isolated()` 强校验三件事：① 相机最小夹角 $\ge 15^\circ$；② 光场名称严格不相交；③ 磁盘目录 `views_input` 与 `views_eval` 物理隔离无重叠。
- **3D 纹理人头 PBR 渲染器 (`render_textured_head_view`)**：
  - 纯 NumPy 向量化透视投影 + Z-Buffer + UV 双线性采样（标记 `renderer_fidelity="preview_sw"`，并预留 `fulgur` / `caelum` 外部渲染器路由钩子）；
  - 完整物理项：漫反射 Albedo、Macro+Micro 法线扰动、GGX 双叶镜面高光（受 `roughness` 与 `specular` 调制）、`ao_cavity` 遮蔽、背面光 SSS 次表面透射（受 `thickness` 调制）、掠射毳毛绒光（受 `fuzz_mask` 调制）以及可选眼镜/刘海 2D 遮挡层。

### 3.2 Phase E2 (`face_tex_ablation.py`, `recipes_v2.yaml`, `manifest_v2.json`)
- **纵向消融配方 (`R0–R5`)**：
  - `R0_raw_uv_bake`：仅执行 `ingest → fit → uv_bake(hard_stitch)`，无去光照、无盲区补全、平坦默认 PBR；
  - `R1_laplacian_delight`：启用拉普拉斯融合与去光照（SH2 / 神经去光照）；
  - `R2_masked_complete`：叠加 19 类语义遮挡剔除与可见区锁定（`NEG-FT03`）的盲区 UV 补全；
  - `R3_full_pbr_2k`：叠加完整 10 通道皮肤 PBR（毛孔微法线/Toksvig/SSS/毳毛）与虹膜去高光；
  - `R4_video_sr_wrinkles`：叠加视频多帧亚像素 UV 超分与表情差分 `ARKit52` 动态皱纹；
  - `R5_cross_topo_glb`：叠加跨拓扑 `UVTransferLUT` 迁移、`16px` Gutter 与 `.glb` 挂接往返验证。
- **Track B 无真值评估协议**：
  - `B1` 双侧光配对：独立重建左右主光图像，直测 `light_flip_albedo_delta_e00`；
  - `B2` 多视角/转头视频：`split_track_b_holdout_views()` 按球面角度自动留出夹角 $\ge 15^\circ$ 的 20% 帧作 Holdout 评测帧，重渲染测量 `holdout_cv_ssim` / `holdout_cv_id_cos`；
  - `B3` 遮挡实拍：结合语义遮挡洁净度与 `FaceJevCritic` 审核。

### 3.3 Phase E3 (`face_jev_critic.py` & `face_tex_report.py` v2)
- **`FaceJevCritic` 10 探针**：`baked_shadow_or_highlight`、`plastic_wax_skin`、`identity_drift`、`uv_seam_or_stretch`、`occluder_bleed`、`double_feature_ghosting`、`eye_catchlight_baked`、`neck_skin_mismatch`、`wrinkle_noise_artifact`、`ear_nostril_collapse`。
- **双传输实现**：`HttpFaceJevTransport`（对接 `foundary` OpenAI/vLLM `Qwen2.5-VL` 多图接口）+ `DeterministicHeuristicFaceJevTransport`（离线物理/图像信号校准探针，保证 CPU CI 100% 确定性可执行且对真实缺陷敏感）。
- **视觉与视频产物**：UV $\Delta E_{00}$ / 法线角度热力图、4× 鼻翼/眼角/虹膜微距切片、6 栏高清对比、`360° Light-Sweep` H.264 MP4 与 `ARKit52` 表情转盘 H.264 MP4，全部集成至零 CDN 交互式 `report.html`。

### 3.4 Phase E4 (CLI / Baseline / Guide / Skill)
- `scripts/run_face_tex_bench.py --version v2` 支持 `--mode {fast,cpu-replay,gpu-nightly,gpu-weekly-all}`、`--stage-recipes R0_raw_uv_bake,R1_laplacian_delight,...,R5_cross_topo_glb`、`--render-videos`、`--enable-vlm-critic`、`--track-b-dir`。
- 在 `ubuntu24` 隔离工作区完成全量 Tier 1 静态检查、单元测试与 `fast`/`cpu-replay` 端到端实跑，锚定 `benchmarks/face_tex_bench/baseline_v2.json` 并产出测试指南与内置 Skill。

---

## §4 闭环验收清单

- [x] **Prep**：设计文档与本计划 PR 合入（`PR #392`），0 断链。
- [x] **Phase E1**：3D→2D→Pipeline→3D 全链路往返 + `NEG-FT08` 单测全绿，PR 合入（`PR #394`）。
- [x] **Phase E2**：`R0..R5` 二维消融 + Track A 20 例 / Track B 8 例 + `Holdout-CV` + `NEG-FT09` 肤色公平性守卫与深肤色修复全绿，PR 合入（`PR #396`）。
- [x] **Phase E3**：`FaceJevCritic` 10 探针 + 热力图 + 4×微距 + `360° Light-Sweep` / `ARKit52` 动画/MP4 + HTML v2 全绿，PR 合入（`PR #397`）。
- [x] **Phase E4**：v2 CLI + `baseline_v2.json` + `justfile` + 测试指南 + Skill 封板，`ubuntu24` 实跑产出可浏览的 HTML v2 报告与诊断动画，全量 52 项单测与静态门禁全绿。
