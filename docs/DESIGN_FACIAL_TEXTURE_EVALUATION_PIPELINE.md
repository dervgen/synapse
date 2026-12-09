---
type: Design
title: "DESIGN: 写实人脸 PBR 贴图重建完整评估体系架构设计 (FaceTexBench-v2)"
description: "面向 SYN-RFC-0072 (FaceTexRecon-v1) 的完整工业级人脸贴图评估流程设计：确立 Track A（已知 3D 真值全链路 3D→2D→重建→3D 重打光往返）与 Track B（真实照片/视频 Holdout-CV + 跨光照配对 + 无参考生物物理与 FaceJevCritic VLM 双审）双轨评测范式、UV×重渲染双域指标、模型×阶段二维消融矩阵、360° 扫光/表情驱动视频可视化报告与四档自动化回归门禁。"
tags: [synapse, design, evaluation, benchmark, facial_texture, pbr, relighting, ablation, vlm_critic, face_tex_bench]
status: active
created_date: "2026-12-07"
last_revised: "2026-12-09"
stale_after: 2028-12-07T00:00:00Z
related_repos: [synapse, aether, fulgur, caelum-core, foundary]
---
# 写实人脸 PBR 贴图重建完整评估体系架构设计 (`FaceTexBench-v2`)

- **关联架构规约**：[SYN-RFC-0072: FaceTexRecon-v1 (v1.3 · 含 §10 GNM-v3)](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [PLAN-M82-M86](archive/plans/PLAN-M82-M86-FACIAL-TEXTURE-RECONSTRUCTION.md) · [DESIGN: Google GNM-v3 接入与无偏评测增量设计](DESIGN_GNM_HEAD_INTEGRATION.md) · [PLAN-GNM-HEAD-INTEGRATION (`v2.0` · `PR-GNM05/07`)](archive/plans/PLAN-GNM-HEAD-INTEGRATION.md)
- **对标成熟范式**：[SYN-RFC-0071: ReconBench-v1](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) · [ReconBench-v1 测试与四模型消融指南](recon-bench-testing-guide.md)
- **当前基线 (`v1.0`)**：[face_tex_bench.py](../python/synapse/bench/face_tex_bench.py) · [face_tex_report.py](../python/synapse/bench/face_tex_report.py) · [face_texture.py](../python/synapse/metrics/face_texture.py) · [run_face_tex_bench.py](../scripts/run_face_tex_bench.py)
- **设计日期**：`2026-12-07` · **设计方**：DervGen 数字人与评测架构组 (`[gemini4-neon]`)

---

## §1 设计动机：从 `v1` 基线迈向不可作弊的完整生产评测闭环

当前已落地的 `FaceTexBench-v1`（`M86`）跑通了纯 CPU 确定性程序化基准（`16` 例、`composite_score = 90.10`），证明了算法与门禁链路联通。但对照工业级数字人资产交付标准与 `ReconBench-v1` 实战经验，若要真正指导 **模型选型、去光照优化、神经 UV 补全迭代与跨引擎 Lookdev 签收**，必须补齐 **4 大评测断层**：

1. **断层 1：UV 空间简化测试 ≠ 真实 3D→2D→3D→2D 全链路往返**
   - `v1` 在 UV 空间直接施加 Lambertian 光照并调用 Stage 4 去光照，跳过了 Stage 1（真实 2D 像素人脸检测/19 类语义分割）、Stage 2（3DMM/FLAME 拟合误差）、Stage 3（2D→3D→UV 逆投影重采样与 Z-Buffer 遮挡）以及真实引擎皮肤光学（双叶镜面反射、SSS 次表面散射、鼻翼/眼眶自阴影）。
   - **完整流程**必须从 **真实高精 3D 人头真值** 经 `fulgur` / `caelum-core` 渲染出 2D 照片/多视角/视频，只将 2D 介质喂给完整 `FaceTexturePipeline`，再将重建的 10+1 通道 PBR 贴图重新挂回 3D 头模，在**完全隔离的新视角与新光场**下重渲染评估。
2. **断层 2：缺少「无 UV 真值真实拍摄照片/视频」的客观评估轨**
   - 真实演员自拍、手机转头视频、影棚多机位拍摄没有 UV 真值贴图；如果仅靠“原图重投影 PSNR”，把带硬阴影的原图原封不动贴回去也能拿 35+ dB 假高分。
   - 必须建立 **Track B 真实拍摄无真值评估协议**：**角度隔离 Holdout 帧交叉验证 (`Holdout-CV`) + 同主体双侧光照配对一致性 (`Cross-Lighting Pair`) + 生物物理统计 + `FaceJevCritic` 10 项人脸 VLM 缺陷探针**。
3. **断层 3：缺少「后端模型 × 流水线阶段」二维消融归因**
   - 无法量化回答：“`IC-Light` 比解析 SH2 在强侧光下将 `light_flip_delta_e00` 多降低了多少？”、“视频亚像素超分相对单图带来多少毛孔高频增益？”、“神经 UV 补全是否悄悄漂移了可见区五官身份？”。
4. **断层 4：缺少动态扫光与微距诊断可视化产物**
   - 静态 2D 缩略图很难一眼看出“烘死阴影、蜡像感、毛孔糊化、耳颈色差与动态皱纹错位”。必须引入 **`360° Light-Sweep` 环绕扫光 MP4 视频**、**`ARKit52` 表情驱动 MP4 视频**、**UV $\Delta E_{00}$ / 法线误差热力图**与 **4× 鼻翼毛孔/眼角微距放大切片**。

---

## §2 总体双轨评估架构 (`Dual-Track End-to-End Evaluation Architecture`)

```mermaid
flowchart TB
    subgraph TA["Track A: 有 3D 真值全链路往返轨 (20 例高精 3D 头模 · F1–F4)"]
        GT3D["高精 3D GT 头模 (已知 10 通道 PBR + 动态皱纹 + SPDX + SimHash64)"]
        R_IN["输入渲染工厂 (fulgur 默认 / caelum 对标)<br/>Rig-1V / Rig-5V / Rig-Orbit-60F-Expr × 4 种输入光场"]
        R_EVAL["隔离真值渲染 (物理目录隔离 · 严禁泄露给重建)<br/>Rig-Eval-Novel-8V (≥15°) × Light-Eval-4Suite (含背面 SSS 轮廓光)"]
        GT3D --> R_IN
        GT3D --> R_EVAL
    end

    subgraph TB["Track B: 真实照片 & 视频无 UV 真值轨 (8–12 例实拍采集)"]
        REAL["真实人像 / 影棚双侧光配对 / 手机转头表情视频"]
        SPLIT["确定性切分器: 80% 重建输入 vs 20% Holdout 评测帧 (视角差 ≥15°)<br/>+ 同主体 Left-Key / Right-Key 跨光照配对"]
        REAL --> SPLIT
    end

    subgraph PIPE["统一被测重建矩阵 (Model Lane × Stage Recipe R0..R5)"]
        REC["FaceTexturePipeline (Stage 1 Ingest → Stage 2 Fit → Stage 3 UV Bake → Stage 4 Delight/PBR → Stage 5 Package)<br/>模型轨: cpu_classical | gpu_commercial | gpu_sota_research | 外部基线(DECA/HRN/NextFace)<br/>消融配方: R0_raw_bake → R1_delight → R2_complete → R3_full_pbr_2k → R4_video_wrinkles_4k → R5_transfer"]
    end

    subgraph EVAL["三轴量化评估引擎 (Dual-Domain × Dual-Axis)"]
        AX1["Axis 1 · UV 空间逐通道 GT 对比 (Track A)<br/>Albedo ΔE00 (可见区/盲区分计) · Normal/MicroNormal 角度误差<br/>Roughness/Specular/AO/Thickness MAE · Pore PSD KL · Wrinkle ROI Corr"]
        AX2["Axis 2 · 3D 重渲染新视角×新光场对比 (Track A + Track B Holdout)<br/>fulgur / caelum 挂载重建 PBR 重渲染 -> PSNR / SSIM / LPIPS / FLIP / ΔE00<br/>ArcFace 512-D 跨视角跨光照 ID Cosine · 背面光 SSS 透光一致性"]
        AX3["Axis 3 · 物理与感知无参考审计 (全轨通用)<br/>物理反照率/法线/Gutter/接缝/MaterialIR v2/GLB 往返<br/>+ FaceJevCritic 10 项人脸 VLM 缺陷探针 (不可覆盖硬门禁)"]
    end

    subgraph GATE["门禁、消融归因与富媒体交付"]
        POL["Hard Gate + Baseline Delta Gate + 9 条防作弊红线 (NEG-FT01~09)<br/>确定性退出码: 0 / 10 / 20 / 30 / 40 / 60"]
        OUT["零 CDN 交互 HTML 仪表盘 (5 维 SVG 雷达 + 模型×配方 Δ 热力表 + 4×微距切片 + 误差热力图)<br/>+ 360° Light-Sweep 扫光 MP4 + ARKit52 表情驱动 MP4 + Traceboard .tbevt"]
        POL --> OUT
    end

    R_IN --> REC
    SPLIT -- "80% 输入帧" --> REC
    REC -- "FacialPBRPack + MaterialIR v2 + .glb" --> AX1 & AX2 & AX3
    GT3D -. "UV GT Maps" .-> AX1
    R_EVAL -. "Novel View × Light GT" .-> AX2
    SPLIT -. "20% Holdout 实拍帧" .-> AX2
    AX1 & AX2 & AX3 --> POL
```

---

## §3 评测数据集设计（Track A 20 例 + Track B 8–12 例）

### 3.1 Track A：分级高精 3D Ground-Truth 头部真值库 (`gt_face_hires_v2`, 20 例)

所有 GT 资产严格通过 `ALLOWED_FACE_TEX_BENCH_SPDX`（`CC0-1.0 / MIT / Apache-2.0 / BSD / CC-BY-4.0`）与 `SimHash64` 防污染审计，大文件归档至 `gdrive:dervgen/data/benchmarks/face_tex_bench_v2/`：

| Tier | 数量 | 资产构成 | 核心挑战与评估重点 | 默认适用套件 |
|---|:---:|---|---|---|
| **`F1` 程序化多肤色基线** | **4** (`FT01–FT04`) | Fitzpatrick `I / III / IV / VI` 程序化 3D 头模（含雀斑、痣、唇纹、眉形、毛孔微法线与已知动态皱纹真值） | 100% 离线零网络确定性生成；检验跨肤色去光照无偏性（防止深肤色被错误漂白或浅肤色过曝） | `fast`, `cpu-replay`, `gpu-nightly`, `gpu-weekly-all` |
| **`F2` 高精商用写实 3D 人头** | **6** (`FT05–FT10`) | 商用开放许可高精 4K PBR 人头扫描/雕塑（如 Blender Studio CC0 Human Head、CC-BY 写实扫描人头、MPFB2 写实男女青年/老年高龄深皱纹/不同族群特征） | 检验真实皮肤毛孔 PSD、眼睑/鼻翼真实自阴影消除、老年静态皱纹与胡茬保留、以及 `fulgur` vs `caelum-core` 双轨重打光一致性 | `cpu-replay`, `gpu-nightly`, `gpu-weekly-all` |
| **`F3` 极端光照与遮挡压力集** | **5** (`FT11–FT15`) | ① `10:1` 强侧硬光；② 暖黄/霓虹色偏环境光；③ 油性高反光 T 区；④ 粗框反光眼镜 + 刘海遮挡；⑤ $60^\circ$ 极侧单图 + 480p 压缩转头视频 | 检验 19 类语义遮挡剔除率（`>=95%`）、高光分离、盲区对称/神经 UV 补全无缝度与低清视频多帧亚像素超分增益 | `cpu-replay`, `gpu-weekly-all` |
| **`F4` 动态皱纹、眼眸微距与跨拓扑集** | **5** (`FT16–FT20`) | ① 60 帧抬眉/皱眉视频；② 60 帧大笑/眯眼视频；③ 强窗户亮斑眼眸微距；④ `dervgen_head_v1 ↔ mpfb2_head`；⑤ `flame_2023 ↔ metahuman_compat` | 检验视频表情差分 `ARKit52` 动态皱纹法线相关性、虹膜角膜去高光残余及跨拓扑切空间法线旋正误差 | `cpu-replay`, `gpu-nightly`, `gpu-weekly-all` |

### 3.2 Track A 确定性相机阵与隔离光场协议 (`Anti-Leakage Protocol`)

为确保评测绝对公平、无数据泄露（`NEG-FT08`）：
1. **输入相机阵（提供给被测管线）**：
   - `Rig-1V-Front`：正面 `0°` 单图（$512^2$ / $1024^2$）；
   - `Rig-5V-Arc`：水平 `[-40°, -20°, 0°, +20°, +40°]` 五视角；
   - `Rig-Orbit-60F-Expr`：60 帧水平 $[-60^\circ, +60^\circ]$ × 俯仰 $[-15^\circ, +15^\circ]$ 转头 + 4 种峰值表情动画序列。
2. **输入光场组（测试去光照鲁棒性）**：
   - `Light-LeftKey`（左前方 $50^\circ$ 硬主光 + 弱环境光，高光比 `6:1`）；
   - `Light-RightKey`（右前方 $50^\circ$ 镜像硬主光——与 `Light-LeftKey` 成对用于测量 **`light_flip_albedo_delta_e00`**！）；
   - `Light-WarmIndoor`（3200K 暖色顶侧光，检验白平衡还原）；
   - `Light-HarshOil`（正面近距强点光，激发额头/鼻梁强皮脂高光）。
3. **严格物理隔离的评测新视角与新光场（存放于独立 `views_eval/` 目录，严禁传入管线）**：
   - **`Rig-Eval-Novel-8V`**：与任意输入视角最小球面夹角 `>= 15°`（覆盖上下仰俯 $\pm 22^\circ$ 及 $\pm 55^\circ$ 侧脸，专门检验盲区补全和耳/下颌接缝）；
   - **`Light-Eval-4Suite`**：
     - `Eval-Studio-3Point`：标准 6500K 影棚三点布光（检验综合 Lookdev 还原）；
     - `Eval-Opposite-Hard`：与输入主光相反方向的强侧光（**最残酷的阴影残留照妖镜**）；
     - `Eval-Overcast-HDRI`：漫反射自然光球（检验纯漫反射色度准确度）；
     - `Eval-Rim-Backlight-SSS`：高强背后轮廓光（专门激活并检验 `thickness_map` 耳廓/鼻翼/眼睑 SSS 透光与 `fuzz_mask_map` 毳毛边缘散射！）。

### 3.3 Track B：真实拍摄无 UV 真值集 (`real_capture_v1`, 8–12 例)

| 子类 | 数量 | 采集形式 | 客观评测协议 |
|---|:---:|---|---|
| **B1 · 影棚双侧光配对肖像** | 4 | 同一真人在固定相机下分别拍摄左主光与右主光高清肖像（获授权/开放数据集） | 独立重建两份 `FacialPBRPack` → 强测 **`light_flip_albedo_delta_e00`** + **`FaceJevCritic`** |
| **B2 · 多视角/手机转头视频** | 4 | 8–15 秒真实人物平滑转头 + 抬眉/大笑视频（含自然环境光与局部遮挡） | 按角度自动留出 20%（夹角 `>= 15°`）作 **Holdout 评测帧** → 渲染重投影测 **Holdout SSIM / LPIPS / ArcFace ID** + 动态皱纹驱动视频人工/VLM 审核 |
| **B3 · 真实遮挡与眼镜实拍** | 2–4 | 戴眼镜/刘海/室外强日照单图与视频 | 检验遮挡剔除洁净度、`occluder_bleed` VLM 探针与可见区身份保真 |

---

## §4 二维消融实验矩阵 (`Model Lane × Stage Recipe`)

参照 `ReconBench-v1` 的声明式配方引擎（`benchmarks/face_tex_bench/recipes_v2.yaml`），将评测组织为 **`Model Lane × Stage Recipe`** 二维矩阵，自动输出每步相对 `R0_raw_uv_bake` 的净增益 $\Delta$：

### 4.1 纵向阶段消融配方 (`R0 – R5`)

| 配方 ID | 启用阶段组合 | 消融归因目标（预期可观测 $\Delta$） |
|---|---|---|
| **`R0_raw_uv_bake`** | `ingest → fit → uv_bake (hard_stitch)`（无去光照、无补全、平坦默认 PBR） | 暴露硬拼接接缝与烘死阴影底线（预期 `light_flip_delta_e00 > 10`） |
| **`R1_laplacian_delight`** | `R0` + 拉普拉斯金字塔融合 + 去光照（SH2 或 `IC-Light`/`DiffusionRenderer`） | 量化 **接缝梯度降幅**（`>= 40%`）与 **`light_flip_delta_e00` 降幅**（`12+ → < 3.5`） |
| **`R2_masked_complete`** | `R1` + 19 类语义遮挡剔除 + 双侧对称/Poisson 或神经 UV 补全（锁死可见区） | 量化 **新视角侧脸/遮挡区 `relight_ssim` 提升** 与 **`NEG-FT03` 可见区零漂移** |
| **`R3_full_pbr_2k`** | `R2` + 全 10 通道皮肤 PBR（毛孔微法线/Toksvig/置换/SSS 厚度/毳毛）+ 眼眸去高光 | 量化 **背面光 SSS 一致性**、**毛孔 PSD** 与 **虹膜去亮斑率** |
| **`R4_video_sr_wrinkles`** | `R3` + 视频多帧亚像素 UV 超分 + 表情差分 `ARKit52` 动态皱纹 | 量化 **视频相对单图的 `pore_psd` / `relight_psnr` / `wrinkle_roi_corr` 净增益** |
| **`R5_cross_topo_glb`** | `R4` + `UVTransferLUT` 迁移至 `mpfb2_head` / `metahuman_compat` + `16px` Gutter + `.glb` 挂接 | 验证 **端到端引擎交付零损耗**（`transfer_normal_err_deg <= 1.5°`、`glb_roundtrip == 1.0`） |

### 4.2 横向模型轨对比 (`Model Lanes`)

| 模型轨 ID | 核心组件组合 | 商用许可 | 运行硬件 | 定位 |
|---|---|:---:|---|---|
| **`cpu_classical`** | CPU 启发式解析 + `landmark_pca_ba` + 拉普拉斯 UV + Huber SH2 + 对称/Poisson + 经典 PBR | ✅ `Apache-2.0` | CPU (`ubuntu24`) | PR `<20s` 快检 & 零卡商用兜底基线 |
| **`gpu_commercial`** | `MediaPipe 478` + `SegFormer` + 多帧 BA + `IC-Light/DiffusionRenderer` + `ControlNet-UV` + `OpenSkin PBR` | ✅ `Apache-2.0/MIT` | Colab L4 / T4 | **生产默认商用主力轨** |
| **`gpu_sota_research`** | `SCRFD+FaRL` + `MICA/SMIRK` + `VHAP-FLAME 2023` + `FFHQ-UV/Relightify` + `HiFi3D++` + `ArcFace` | ❌ Research | Colab L4 / A100 | 学术 SOTA 上限标杆与数据蒸馏教师 |
| **`external_competitors`** | 可插拔适配器：`DECA` / `EMOCA v2` / `HRN` / `NextFace`（按需挂载） | 各自协议 | Colab L4 / A100 | 行业横向排行榜对标 |

---

## §5 指标体系、五支柱评分与 `FaceJevCritic` VLM 探针

### 5.1 双域指标全表与权重分配

综合得分 `composite_score ∈ [0, 100]` 保持 5 大支柱结构，并在 `v2` 中正式纳入 **UV 空间全通道真值误差**、**3D 重渲染 FLIP/LPIPS** 与 **`FaceJevCritic` 10 探针**：

| 支柱 | 权重 | 核心量化指标（Track A / Track B 通用与专属） | 硬门禁底线 (`gpu_commercial` / `cpu_classical`) |
|---|:---:|---|---|
| **P1 · 光度与身份保真 (`Photometric & ID`)** | **25%** | `relight_psnr_db`、`relight_ssim`、`relight_lpips_vgg`、`relight_flip`（`@aether//metrics`）、`face_roi_delta_e00`、`arcface_id_cos`（512-D 跨视角跨光照余弦）；Track A 额外计 `uv_albedo_visible_delta_e00` 与 `uv_albedo_occluded_delta_e00` | `relight_ssim >= 0.88`（CPU `0.80`）；`arcface_id_cos >= 0.85`（CPU 描述子 `0.78`） |
| **P2 · 去光照纯净度与换光不变性 (`Delighting & Relight`)** | **25%** | **`light_flip_albedo_delta_e00`**（左强光 vs 右强光输入重建 Albedo 色差）、`opposite_light_relight_ssim`、`specular_leak_ratio`、`sss_rim_backlight_ssim`（背面轮廓光检验 `thickness_map`） | **`light_flip_albedo_delta_e00 <= 3.0`**（CPU `<= 4.5`）；`specular_leak_ratio <= 0.015` |
| **P3 · 物理合理性与微细节 (`Physical & Micro-Detail`)** | **20%** | `albedo_phys_range_pass`、`normal_unit_err`、`uv_normal_err_deg`、`pore_psd_score` / `pore_psd_kl_div`、`tzone_roughness_contrast`、`uv_roughness_mae`、`eye_glint_residual` | `albedo_phys_range_pass >= 0.99`；`normal_unit_err <= 0.005`；`eye_glint_residual <= 0.01` |
| **P4 · UV 覆盖、接缝、跨拓扑与动态皱纹 (`UV & Wrinkles`)** | **15%** | `uv_valid_coverage`、`uv_seam_discontinuity_ratio`、`visible_protect_delta_e00`（`NEG-FT03`）、`transfer_normal_err_deg`、`wrinkle_roi_corr`（4 区域平均）、`gutter_16px_clean` | `uv_valid_coverage >= 0.99`；`visible_protect_delta_e00 <= 1.5`；`transfer_normal_err_deg <= 1.5°` |
| **P5 · 感知洁净度与引擎就绪度 (`FaceJev & Readiness`)** | **15%** | **`face_jev_cleanliness_score`**（10 项人脸 VLM 缺陷探针洁净度，无 vLLM 时按可用子项重归一）、`material_ir_v2_contract_pass`、`glb_roundtrip_pass`、`cross_renderer_fulgur_caelum_ssim`、`total_pipeline_sec` / `peak_vram_gb` | `material_ir_v2_contract_pass == 1.0`；`glb_roundtrip_pass == 1.0`；`peak_vram_gb <= 14 GB` |

### 5.2 `FaceJevCritic` 10 项人脸专属 VLM 缺陷探针（复用 `foundary` `Qwen2.5-VL`）

输入 **6 图联排诊断板**（原图 + 重建 Albedo UV + 正面/45° 新光源重渲染 + 4× 鼻翼/眼角微距切片），要求 VLM 输出强类型结构化 JSON（每项 `0 = 无缺陷 / 0.5 = 轻微 / 1.0 = 严重` + 缺陷定位框）：

1. `baked_shadow_or_highlight`（鼻翼/眼窝/额头残留烘焙阴影或死白油光）
2. `plastic_wax_skin`（皮肤过度平滑呈蜡像/塑料感、缺失毛孔微结构）
3. `identity_drift`（重渲染与输入主体五官比例、痣/雀斑、神态明显失真）
4. `uv_seam_or_stretch`（耳后、下颌线、发际线或 UV 接缝出现色差断层/拉伸）
5. `occluder_bleed`（眼镜框、刘海、手部或衣物边缘渗色到皮肤 Albedo）
6. `double_feature_ghosting`（多视角配准偏移引发双眉、重影眼线或重影唇线）
7. `eye_catchlight_baked`（虹膜贴图残留死白环境反光点）
8. `neck_skin_mismatch`（头颈边界存在明显色温或明度断层）
9. `wrinkle_noise_artifact`（表情驱动时皱纹法线出现条纹伪影或解剖错位）
10. `ear_nostril_collapse`（耳廓、鼻孔或嘴角出现黑洞或糊块）

> **防作弊硬约束 (`NEG-FT09`)**：与 `ReconBench-v1 NEG-RB05` 一致，`face_jev_cleanliness_score = 1.0` **绝不可覆盖** 任意物理/几何硬门禁（`NaN/Inf`、非单位法线、`light_flip_delta_e00 > 4.5`、`visible_protect_delta_e00 > 1.5` 或 `MaterialIR v2` 校验失败）。

---

## §6 富媒体诊断可视化与视频报告规范

对标 `ReconBench-v1` 的图文+视频报告体验，完整评测产物目录 `<out_dir>/` 统一输出：

1. **零 CDN 交互式 HTML 仪表盘 (`report.html`)**：
   - **总览区**：5 维 SVG 叠加雷达图（支持同图叠加对比 `R0` / `cpu_classical` / `gpu_commercial` / `gpu_sota_research`）；
   - **二维消融热力表**：`Model × Recipe (R0..R5)` 矩阵，自动标注相对 `R0` 与相对 `baseline_v2.json` 的绿升/红降 $\Delta$ 徽章；
   - **分 Tier / 分肤色（Fitzpatrick I–VI）公平性诊断表**：自动检查各肤色组得分标准差（防止算法只在浅肤色上表现好而深肤色塌陷！）；
   - **逐资产诊断图库**（支持按 Tier / Gate Pass-Fail 筛选）：
     - **6 栏高清对比 PNG**：`Input | GT Relight | R0 Raw Bake | CPU Classical | GPU Commercial | GPU SOTA`；
     - **UV 误差热力图 PNG**：`Albedo ΔE00 热图 (蓝 0 → 绿 4 → 红 >=10)` + `Normal 角度误差热图 (0° → 25°)` + `可见/盲区边界叠加图`；
     - **4× 微距细节切片 PNG**：固定裁切鼻翼毛孔区、右眼角鱼尾纹区与左眼虹膜区的 4× 放大对比；
   - **内嵌 HTML5 `<video>` 播放器**：直接播放下方两类 MP4 评测视频。
2. **两类 H.264 `yuv420p` 24 fps 诊断视频 (`videos/`)**：
   - **`<id>_light_sweep_360.mp4`**（360° 环绕扫光四栏同步视频：`GT | R0 Raw | GPU Commercial | GPU SOTA`）——主光源绕头部水平旋转 $360^\circ$，1 秒即可暴露烘焙阴影、死板高光与缺失 SSS；
   - **`<id>_expr_turntable.mp4`**（`ARKit52` 抬眉→皱眉→大笑→眯眼 + $\pm 45^\circ$ 转头视频）——直接检验动态皱纹法线贴合度与耳/颈 UV 接缝。
3. **机读归档**：`scorecards_v2.json`、`ablation_deltas.json`、`face_jev_audit.json` 与 Traceboard `traceboard/*.tbevt`。

---

## §7 四档自动化调度、防作弊红线与 Colab GPU SOP

### 7.1 四档执行矩阵

| 档位 (`--mode`) | 触发频次与节点 | 覆盖范围 | 耗时预算 | 退出码 |
|---|---|---|---|---|
| **`fast`** (`just face-tex-bench-v2-fast`) | 每个 PR（`ubuntu24` CPU） | `F1` 4 肤色真 3D 渲染往返 × `cpu_classical`（`R0` vs `R5` 消融）+ `NEG-FT01~09` 门禁 | **`< 25s` CPU** | `0` / `40` |
| **`cpu-replay`** (`just face-tex-bench-v2-replay`) | 每日 `02:45 CST`（`ubuntu24` CPU） | Track A 20 例 + Track B 8 例 × `cpu_classical` (`R0..R5`) + 误差热力图 + HTML/动画报告 | `< 4 min` CPU | `0` / `20` / `40` / `60` |
| **`gpu-nightly`** | 每日 `03:45 CST`（Colab L4/T4） | 6 例跨层代表（含 2 例 Track B 实拍）× `cpu_classical, gpu_commercial` × `fulgur` 扫光视频 | `< 15 min` GPU | `0` / `20` / `30` / `40` / `60` |
| **`gpu-weekly-all`** (`just face-tex-bench-v2-weekly`) | 每周日 `05:30 CST`（Colab L4/A100） | Track A 20 例 + Track B 8 例 × 全模型轨 × `R0–R5` × `fulgur/caelum` 双渲染 + `FaceJevCritic` VLM + 全套 MP4 报告 | `< 45 min` GPU | `0` / `20` / `30` / `40` / `60` |

### 7.2 完整 9 条防作弊红线 (`NEG-FT01 ~ NEG-FT09`)

在 `SYN-RFC-0072` 既有 `NEG-FT01 ~ NEG-FT07`（商业许可隔离、GPU Fail-Closed、可见区硬锁 $\Delta E_{00} \le 1.5$、物理范围与法线单位长、无人脸/混人拦截、跨拓扑法线旋正、Colab `finally` 清理停机）基础上，新增 2 条评测专用红线：
- **`NEG-FT08`（评测视角与光场物理隔离锁）**：`Rig-Eval-Novel-8V` 与输入相机阵最小夹角强制 `>= 15°`，`Light-Eval-4Suite` 与输入光场完全隔离，且存放于独立目录，单测强断言管线上下文零接触评测路径。
- **`NEG-FT09`（VLM 不可覆盖硬门禁 + 肤色公平性护栏）**：`FaceJevCritic` 高分不可覆盖物理/换光硬门禁；Fitzpatrick `I–VI` 跨肤色组 `light_flip_delta_e00` 最大最小极差不得超过 `2.5`，防止对深肤色系统性退化。

---

## §8 实施落地现状 (`FaceTexBench-v1 → v2` · Phase E1–E4 已完成)

> **当前落地状态 (`PR #394, #396, #397, #398` ✅ 已全量合入 `main`)**：Phase E1–E4 全部代码、28 例双轨清单（Track A 20 + Track B 8）、二维消融引擎、`FaceJevCritic` 10 探针（含启发式规则回退）与 `ubuntu24` `cpu_classical` 标定基线（[baseline_v2.json](../benchmarks/face_tex_bench/baseline_v2.json)）已合入并收录于操作指南 [face-tex-bench-testing-guide.md](face-tex-bench-testing-guide.md)（Colab L4/A100 多模型实卡对比由周度 GPU 作业按需运行）。

| 阶段 | 里程碑目标 | 实际交付 PR 与核心落点 | 落地与验收状态 |
|---|---|---|---|
| **Phase E1** | **真 3D 往返输入渲染工厂与隔离校验** | `PR #394`：`face_tex_rig.py` + `face_tex_bench.py` 走完整 `FaceTexturePipeline` Stage 1→5 端到端往返 + `NEG-FT08` 视角夹角隔离 | ✅ **已合入**（`tests/test_face_tex_*.py` 通过） |
| **Phase E2** | **二维消融引擎与双轨数据集 (`Track A 20 + Track B 8`)** | `PR #396`：`benchmarks/face_tex_bench/manifest_v2.json`、`recipes_v2.yaml`、`python/synapse/bench/face_tex_ablation.py`、`scripts/fetch_face_tex_bench_assets.py`、`NEG-FT09` 肤色极差守护 | ✅ **已合入**（`tests/test_face_tex_ablation_v2.py` 全绿） |
| **Phase E3** | **`FaceJevCritic` + 热力图 + `360° Light-Sweep` 视频与 HTML v2** | `PR #397`：`python/synapse/inspect/face_jev_critic.py`、`face_tex_report.py`（UV 热力图、4× 微距切片、360° 扫光/表情 MP4 与离线 HTML v2） | ✅ **已合入**（`tests/test_face_jev_and_report_v2.py` 全绿） |
| **Phase E4** | **CLI、标定 `baseline_v2.json`、操作指南与 Skill 封板** | `PR #398`：`scripts/run_face_tex_bench.py` (`--version v2`)、`just face-tex-bench-v2-*`、`baseline_v2.json`、`face-tex-bench-testing-guide.md` 与 `synapse-face-tex-bench` Skill | ✅ **已合入**（`ubuntu24` `cpu_classical` `R0..R5` 实测标定；Colab 多卡 SOTA 按周跑） |
