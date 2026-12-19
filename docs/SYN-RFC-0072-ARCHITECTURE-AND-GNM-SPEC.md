---
type: Reference
title: "SYN-RFC-0072 详细规约：UV/MaterialIR、5-Tier DAG、指标与 GNM-v3 附录"
description: "SYN-RFC-0072 (FaceTexRecon-v1) §4–§7 与 §10 GNM-v3 完整细节（自 59.2 KB 主 RFC 无损拆出）。"
tags: [synapse, rfc, reference, spec]
status: active
last_revised: "2026-12-19"
stale_after: "2027-06-19T00:00:00Z"
---
# SYN-RFC-0072 详细规约：UV/MaterialIR、5-Tier DAG、指标与 GNM-v3 附录

> **主规范回链**: [SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md)（本文件自原超 30 KB RFC 无损拆出，保留全部参数矩阵与细表。）

## §4 规范人脸 UV 空间与跨拓扑重心迁移契约 (`CanonicalUVSpec` & `UVTransferLUT`)

### 4.1 为什么必须建立内部规范 UV 与跨拓扑迁移层？

不同算法和引擎使用的头部拓扑各不相同：
- 学术 SOTA 拟合器（`MICA`/`SMIRK`/`DECA`/`VHAP`）普遍绑定 **`FLAME 2023`**（5,023 顶点，非商用许可）；
- 商用开源人偶（`MPFB2`/`MakeHuman`）与 `synapse` `ComposableHuman` 使用 **`CC0/Apache-2.0`** 商业拓扑；
- 影视与游戏管线可能要求输出到 **`MetaHuman`** 或项目自定义头部资产（`--target-mesh custom_head.glb`）。

本 RFC 确立 **`CanonicalUVSpec` + `UVTransferLUT` 架构**：

1. **内置 4 种标准 UV 空间契约**：
   - **`dervgen_head_v1`（默认，100% 商用合规 `Apache-2.0 / CC0`）**：标准单 Tile `0..1` 展平人脸圆柱-等角投影 UV（面部核心五官占 UV 面积 `>= 58%`，确保 2K 贴图下毛孔有效密度达 `~18 px/mm`），附带预烘焙的 **12 区解剖语义掩码图**（额头 T 区、鼻梁鼻翼、左右脸颊、眼眶/眼睑、上下唇、眉毛、下颌、左右耳、颈部、头皮/发际线过渡区）及默认 **SSS 光学厚度基底**与 **毳毛密度基底**。
   - **`flame_2023`（研究 SOTA 内部工作空间）**：精确对齐 FLAME 5,023 顶点 UV 参数化，无缝对接 `VHAP`/`SMIRK`/`FFHQ-UV`。
   - **`mpfb2_head`（开源写实人偶空间，`CC0`）**：直连 `MakeHuman / MPFB2` 头部 UV。
   - **`metahuman_compat`（行业兼容目标空间）**：对齐行业主流面部 UDIM 1001 布局，支持导出 UDIM 命名序列（`head_albedo.1001.exr`）。
2. **精确跨拓扑迁移算子 (`UVTransferLUT`)**：
   - 对于源拓扑 $S$ 与目标拓扑 $T$（预先对齐至统一规范头部空间），对目标 UV 网格中的每个纹素 $(u_T, v_T)$：
     1. 定位所在目标三角形与重心坐标 $\rightarrow$ 计算对应 3D 表面点 $\mathbf{p}_T$；
     2. 经 `@aether//geo` `kd_tree_closest_points`（纯 Python 回退至向量化 KD-Tree/三角形投影）在源网格 $S$ 上找到最近面片与重心坐标 $\rightarrow$ 反算源 UV 坐标 $(u_S, v_S)$ 与切空间局部旋转角 $\Delta\theta_{\text{tangent}}$；
     3. 缓存为轻量化 `.npz` 查找表（`src_u`, `src_v`, `valid_mask`, `tangent_rot_cos`, `tangent_rot_sin`）；
   - **标量/颜色贴图**（Albedo/Roughness/AO/Displacement/Thickness/Fuzz）直接做双线性/双三次重采样；
   - **切空间向量贴图**（`normal` / `micro_normal` / `wrinkle_maps`）严格按 `tangent_rot_cos/sin` **同步旋转 $(n_x, n_y)$ 分量并重新单位化**，彻底杜绝跨 UV 迁移时法线朝向错乱！

---

## §5 全套 OpenPBR / `RFC 0091 MaterialIR v2` 人脸贴图包契约 (`FacialPBRPack`)

### 5.1 贴图通道与 `aether/asset_ir/material_ir.h` 1:1 映射规范

所有重建产物封装为强类型 `FacialPBRPack`（支持 `1024×1024`、`2048×2048` 默认、`4096×4096` 电影级三档分辨率），与 `aether/asset_ir/include/aether/asset_ir/material_ir.h` 保持字段级 1:1 严格一致：

| 序号 | 通道键名 (`FacialPBRPack`) | `MaterialIR v2` 对应字段 | 材质类别 | 色彩空间 / 格式 | 物理数值域与契约约束 | 典型提取与合成来源 |
|:---:|---|---|---|---|---|---|
| **1** | `albedo` | `base_color_map` | `kSkin (1)` | Linear ACEScg (`.exr` 16F) / sRGB (`.png` 8/16-bit) | 皮肤有效区线性亮度 $\in [0.04, 0.85]$；无烘焙硬阴影与油光高光 | 多视角光度融合 → SH2+色团/神经去光照 → 盲区 UV 补全 |
| **2** | `normal` | `normal_map` | `kSkin (1)` | Linear RGB (16-bit PNG / 16F EXR) | MikkTSpace OpenGL `+Y` 切空间单位向量（$\|\mathbf{n}\| = 1 \pm 10^{-3}$）；导出支持 `--normal-convention dx` 翻转 Y | 3D 拟合几何细化 + 光度法线估计（Photometric Stereo / 神经法线） |
| **3** | `micro_normal` | `coat_normal_map` | `kSkin (1)` | Linear RGB (16-bit PNG / 16F EXR) | 高频皮肤毛孔/皮纹/唇纹微法线（`RFC 0091 Dual-Normal`）；同步计算 **Toksvig 方差** 回写 `specular_aa_strength` | 2K/4K 高频毛孔提取器（频域高通 + 解剖分区毛孔合成 / 神经微法线） |
| **4** | `roughness` | `metallic_roughness_map` (G 通道，B=0) | `kSkin (1)` | Linear R8/R16 | 皮肤区 $\in [0.22, 0.88]$（T 区/唇部偏润 `0.28–0.38`，面颊 `0.42–0.52`，眉须 `0.65–0.85`）；经 Toksvig 防闪烁补偿 | 多视角镜面方差 + 解剖分区先验 + 神经粗糙度估计 |
| **5** | `specular` | `specular` / `specular_dual_lobe_mix` 调制图 | `kSkin (1)` | Linear R8/R16 | 皮肤区 $\in [0.25, 0.75]$（F0 $\approx 0.028\text{–}0.045$，对应 IOR `1.38–1.42` 皮脂反射） | 高光分离残差 + T 区皮脂分布先验 |
| **6** | `ao_cavity` | `ao_map` | `kSkin (1)` | Linear R8/R16 | $[0.0, 1.0]$；鼻孔、上下眼睑沟、唇角、耳甲腔微遮蔽，无宏观阴影泄露 | 拟合网格短距射线 AO + 微孔隙曲率 Cavity 融合 |
| **7** | `displacement` | `displacement_map` | `kSkin (1)` | Linear R16 / 16F EXR（`bias=0.5`） | 中心化微米级高度图（`displacement_scale` 默认 `2.5 mm`），对齐 `RFC 0102 TessellationDispSpec` | 由宏法线与微毛孔法线经泊松积分（Frankot-Chellappa）或神经高度场重建 |
| **8** | `thickness` | `thickness_map` | `kSkin (1)` | Linear R8/R16 | $[0.0, 1.0]$；耳廓/鼻翼/眼睑/嘴唇薄透（高透光），颅骨/额头厚实；驱动 `subsurface=1.0` 与 `subsurface_radius` | 基于拟合 3D 头部反转法线射线厚度烘焙 + 解剖厚度先验修正 |
| **9** | `fuzz_mask` | `fuzz_mask_map` | `kSkin (1)` | Linear R8 | $[0.0, 1.0]$；面颊/下颌/人中毳毛（Peach Fuzz）高，眼睑/嘴唇/鼻孔严格为 `0` | 解剖分区语义掩码 + 边缘掠射绒毛观测调制 |
| **10** | `wrinkle_maps` | `wrinkle_map` (+ `wrinkle_tension_weight`) | `kSkin (1)` | 区域动态法线/凹凸包 (`brow_raise`, `brow_frown`, `eye_squint`, `nasolabial_smile`) | 中性切空间增量法线，按 `ARKit52` 权重实时混合驱动动态皱纹 | 视频 `Expression Bank` vs `Neutral Bank` UV 空间高频差分（单图降级为年龄/解剖先验） |
| **11** | `iris_detail` *(可选 Eye 子包)* | `iris_detail_map` (`kEye`) | `kEye (2)` | Linear ACEScg / sRGB (512–1024px) | 去除角膜环境高光斑点（De-glint）后的极坐标虹膜反照率 + 角膜缘暗环（`eye_iris_depth`, `eye_limbus_darkening`, `eye_cornea_ior=1.376`） | 眼部 ROI 裁剪 → 巩膜/虹膜/瞳孔分割 → 亮斑检测与极坐标对称修补 |

### 5.2 导出格式与下游零阻力对接

每次运行 `FaceTexturePipeline` 输出标准化产物目录（并附 `face_tex_manifest.json` 含全部 SHA256 与溯源参数）：
1. **引擎原生 `material_ir_v2.json`**：直接兼容 `@aether//asset_ir`、`fulgur`、`caelum-core`、`asset-forge`；
2. **双格式贴图**：默认输出 `PNG`（8/16-bit，供实时引擎与 Web/Electron 快速预览）+ 可选 `--export-exr` 输出线性 ACEScg `16F OpenEXR`（供 `caelum-core` 离线路径追踪 Lookdev）；
3. **`ComposableHuman` 无缝挂接 (`--attach-glb <human.glb>`)**：自动识别 `body_skin` 头部材质槽位与 `eye` 槽位，写入更新后的贴图与 `MaterialCategory` / `Toksvig` / `wrinkle_tension_weight` 元数据；
4. **严格 UV Gutter 扩边（Margin Dilation）**：所有贴图导出前统一执行 **16px Pull-Push 边缘扩边**，消除 Mipmap 采样时的 UV 接缝黑边。

---

## §6 模块架构、`synapse` 5-Tier Import DAG 与接口契约

### 6.1 5-Tier Import DAG 合规布局（零新增顶级包）

严格遵守 [`tools/import_dag_guard.py`](../tools/import_dag_guard.py) 无环分层约束：

- **Tier 1 (`models` / `metrics`)**：
  - [`python/synapse/models/profiles.py`](../python/synapse/models/profiles.py)：扩展注册人脸专项模型档案（`mediapipe_face_landmarker`, `segformer_face_parsing`, `vhap_flame_fit`, `smirk_flame_fit`, `iclight_face_delight`, `controlnet_uv_inpaint`, `hifi3d_pbr_skin`, `arcface_r100`），每条显式声明 `license_id`、`commercial_allowed`、`min_vram_gb`、`nvme_gb`。
  - `` `python/synapse/metrics/face_texture.py` ``：人脸贴图专属量化评测指标（重打光不变性、皮肤物理反照率范围、UV 接缝梯度不连续性、毛孔高频径向功率谱 PSD、眼部去高光残余、ArcFace/色度身份相似度、ROI 加权 PSNR/SSIM/LPIPS/$\Delta E_{00}$）。
- **Tier 2 (`recon/face_tex/`)**：
  - `` `python/synapse/recon/face_tex/__init__.py` ``：对外薄门面导出。
  - `` `python/synapse/recon/face_tex/schemas.py` ``：Pydantic v2 强类型配置与数据契约（`FaceTexConfig`, `CanonicalUVSpec`, `FaceKeyframe`, `FaceFitState`, `FacialPBRPack`, `DynamicWrinkleBank`, `EyeTextureSubPack`, `FaceTexResult`）。
  - `` `python/synapse/recon/face_tex/topology.py` ``：内置 `dervgen_head_v1` / `flame_2023` / `mpfb2_head` / `metahuman_compat` 规范头模与解剖语义掩码，以及 `UVTransferLUT` 稀疏重心跨拓扑贴图迁移核（含法线切空间旋正）。
  - `` `python/synapse/recon/face_tex/ingest.py` ``：三模态输入加载（复用 `recon/io.py`）、人脸检测与 478/68 关键点、19 类语义解析、Yaw×Pitch 姿态分桶、`Neutral Bank` / `Expression Bank` 关键帧优选、ArcFace 离群剔除、D65/ACEScg 颜色校准。
  - `` `python/synapse/recon/face_tex/fitting.py` ``：可插拔 `FaceFittingBackend` 协议——内置纯 CPU 商用基线（`landmark_pca_ba` 多帧身份锁定 BA）与 GPU SOTA 适配轨（`mediapipe_ba`, `mica_smirk`, `vhap_flame`，支持 `dervgen_serving` 与函数内懒加载 PyTorch）。
  - `` `python/synapse/recon/face_tex/uv_bake.py` ``：Z-Buffer 自遮挡、掠射角 $\cos^\alpha\theta$ 与解析掩码加权多视角 UV 投影、多频段拉普拉斯金字塔（复用 `render_core/pyramid.py`）无缝拼接、视频多帧亚像素 UV 超分融合。
  - `` `python/synapse/recon/face_tex/delight_pbr.py` ``：分析轨（皮肤色团约束 SH2 去光照 + 高光分离 + 双侧对称/Poisson UV 补全 + 解剖先验 PBR + Frankot-Chellappa 置换 + Toksvig 方差）与神经增强轨（`IC-Light` / `DiffusionRenderer` / `ControlNet-UV` / `HiFi3D++` / `ID2PBR` 适配）+ 视频表情差分动态皱纹提取 + 眼眸虹膜去高光提取。
  - `` `python/synapse/recon/face_tex/packager.py` ``：16px Pull-Push UV 扩边、物理数值域与法线单位长校验、`MaterialIR v2` JSON / OpenEXR 16F / `.glb` 导出与 `ComposableHuman` 头部挂接。
  - `` `python/synapse/recon/face_tex/pipeline.py` ``：`FaceTexturePipeline` 端到端编排器，支持 3 条配方轨（`cpu_classical`, `gpu_commercial`, `gpu_sota_research`）、逐阶段计时、Traceboard 埋点与确定性错误码。
- **Tier 3 (`bench`)**：
  - `` `python/synapse/bench/face_tex_bench.py` ``：`FaceTexBench-v1` 清单、多光照重打光往返评测引擎、Hard Gate 与 Baseline Delta Gate。
  - `` `python/synapse/bench/face_tex_report.py` ``：自包含 HTML 仪表盘（5 维 SVG 雷达图 + 10 通道 UV 贴图预览矩阵 + 3 光源重打光对比图带 + 配方消融热力表 + Traceboard `.tbevt` 导出）。
- **Tier 4 (`cli` / `pipeline` / `dervgen_serving` / `scripts`)**：
  - [`python/synapse/cli/_recon.py`](../python/synapse/cli/_recon.py)：新增 `synapse recon face-texture` 子命令（完整 `--json` 纯 JSON 输出与 `0/10/20/30/40/60` 退出码契约）。
  - [`python/synapse/pipeline/stages/recon.py`](../python/synapse/pipeline/stages/recon.py)：注册无状态 `face_texture_recon` JobBundle Stage。
  - [`python/dervgen_serving/studio_adapters.py`](../python/dervgen_serving/studio_adapters.py)：注册受 `VRAMBudgetManager` LRU 托管的 GPU 推理端点（`face_parsing`, `face_flame_fit`, `face_uv_inpaint`, `face_pbr_decompose`, `face_delight_iclight`），缺失真实权重时严格 Fail-Closed 抛出 `BackendUnavailableError(30)`。
  - `` `scripts/run_face_tex_bench.py` `` 与 `` `scripts/run_face_tex_bench_nightly_gpu.py` `` 及 [`justfile`](../justfile) 快捷目标。

### 6.2 CLI 接口示例

```bash
# 1. 从单张高清肖像重建 2K 商业合规人脸 PBR 贴图包 (默认 dervgen_head_v1 UV)
synapse recon face-texture \
  --input portrait.png \
  --mode single_image \
  --recipe gpu_commercial \
  --commercial-only \
  --resolution 2048 \
  --output out/face_tex_01 \
  --json

# 2. 从多视角组图或人物转头/表情视频重建 4K 贴图 + 动态皱纹 + 挂接至数字人 GLB
synapse recon face-texture \
  --input actor_turnaround_expr.mp4 \
  --mode video \
  --recipe gpu_commercial \
  --uv-space dervgen_head_v1 \
  --resolution 4096 \
  --extract-wrinkles \
  --extract-eye \
  --export-exr \
  --attach-glb out/composable_human.glb \
  --output out/actor_face_4k \
  --json

# 3. 跨拓扑 UV 迁移 (如从内部 flame_2023 迁移至目标 metahuman_compat 或自定义头模)
synapse recon face-texture \
  --input multi_views_dir/ \
  --mode multi_view \
  --recipe gpu_sota_research \
  --uv-space metahuman_compat \
  --output out/face_mh \
  --json
```

---

## §7 `FaceTexBench-v1` 量化评测、重打光不变性与回归门禁

参照 `SYN-RFC-0071` (`ReconBench-v1`) 与 `MotionBench-v1` 范式，为避免“肉眼凭感觉验收”与“烘死光照假好看”，本 RFC 同步建立 **`FaceTexBench-v1`** 自动化评测体系。

### 7.1 分级评测用例集 (`Tier F1 – F4`，16 套标准用例)

| Tier | 规模 | 用例构成 | 核心检验目标 | 许可 |
|---|:---:|---|---|---|
| **`F1` 程序化合成 GT 基准 (`fast` 套件核心)** | 4 | 4 套不同肤色（Fitzpatrick I–VI 跨度）与程序化雀斑/痣/毛孔/皱纹的规范头模，由 `fulgur` / `SoftwareRasterizer` 在**强侧光、顶光、暖色室内光、中性影棚光**下渲染出单图、5 视角与 36 帧转头+表情视频 | 拥有 **100% 已知 GT Albedo / Normal / Roughness / Wrinkle**，可精确计算像素级 `albedo_delta_e00`、`normal_err_deg` 与 **反方向换光不变性**；支持 `< 20s` 纯 CPU PR 快检 | `Apache-2.0`（仓库内置程序化） |
| **`F2` 多光照影棚光场对照 (`cpu-replay` / GPU)** | 4 | 开源商用许可扫描人头（CC0/CC-BY-4.0 高精扫描，如 Digital Emily 同类开放许可资产或 `MPFB2` 高精 PBR 头模），渲染强对比单侧光输入 + 3 组新光源重打光真值 | 检验复杂毛孔、眼睑/鼻翼真实自阴影消除与 `fulgur` vs `caelum-core` 双轨重打光一致性 | `CC0` / `CC-BY-4.0` |
| **`F3` 真实遮挡与极端条件压力集** | 4 | 戴眼镜反光、刘海半遮额头、侧脸 $60^\circ$ 单图、低清压缩视频（480p） | 检验 19 类人脸解析遮挡剔除、UV 盲区补全无缝度与多帧亚像素超分增益 | `CC0` / `CC-BY-4.0` / 程序化合成 |
| **`F4` 动态表情与跨拓扑迁移验证集** | 4 | 含明确抬眉/皱眉/大笑/眯眼动作的 60 帧视频 + 跨拓扑迁移（`dervgen_head_v1` ↔ `flame_2023` ↔ `mpfb2_head`） | 检验 `ARKit52` 动态皱纹法线信噪比、眼眸去高光效果与跨拓扑法线切空间旋正精度 | `Apache-2.0` / `CC0` |

### 7.2 五大评测支柱 (`0..100`) 与核心量化指标

| 支柱 | 权重 | 核心量化指标 | 方向 | 典型达标线 (`gpu_commercial` / `cpu_classical` 基线) |
|---|:---:|---|:---:|---|
| **P1 · 光度与身份保真 (`Photometric & ID`)** | **25%** | 原视角重渲染 `recon_psnr_db` / `recon_ssim` / `face_roi_delta_e00`；身份余弦 `id_cosine_sim`（ArcFace / 特征嵌入） | ↑ / ↓ | `recon_ssim >= 0.90`（CPU `>= 0.82`）；`id_cosine_sim >= 0.85`（CPU `>= 0.75`） |
| **P2 · 去光照纯净度与换光不变性 (`Delighting & Relight Invariance`)** | **25%** | 同一主体在**左强光输入 vs 右强光输入**下重建 Albedo 之间的色差 **`light_flip_albedo_delta_e00`**；新 3 点光源重打光 `relight_ssim`；高光残留率 `specular_leak_ratio` | ↓ / ↑ | **`light_flip_albedo_delta_e00 <= 3.5`**（核心反作弊指标！烘死阴影会直接 `> 10`）；`relight_ssim >= 0.88` |
| **P3 · 物理合理性与微观细节 (`Physical Plausibility & Micro-Detail`)** | **20%** | 皮肤 Albedo 物理范围合规率 `albedo_phys_range_pass`；切空间法线单位长误差 `normal_unit_err`；毛孔高频径向 PSD 匹配度 `pore_psd_score`；T 区 vs 面颊粗糙度对比度 `tzone_roughness_contrast`；眼部角膜高光残留 `eye_glint_residual` | ↑ / ↓ | `albedo_phys_range_pass >= 0.99`；`normal_unit_err <= 1e-3`；`tzone_roughness_contrast > 0.03` |
| **P4 · UV 覆盖、接缝连续性与动态皱纹 (`UV Seam, Coverage & Wrinkles`)** | **15%** | 有效人脸 UV 覆盖率 `uv_valid_coverage`；UV 岛边界/拼接接缝梯度跳变比 `uv_seam_discontinuity_ratio`；16px Gutter 合规；跨拓扑法线旋正误差 `transfer_normal_err_deg`；视频动态皱纹相关系数 `wrinkle_corr` | ↑ / ↓ | `uv_valid_coverage >= 0.995`（补全后）；`uv_seam_discontinuity_ratio <= 1.35`；`transfer_normal_err_deg <= 1.5°` |
| **P5 · 引擎就绪度与工程效率 (`Engine Readiness & Perf`)** | **15%** | `material_ir_v2_contract_pass`（字段/类型/色彩空间全过）；`.glb` 挂接往返校验；单图/视频端到端耗时与峰值显存 `peak_vram_gb` | ↑ / ↓ | `material_ir_v2_contract_pass == 1.0`；2K 单图 GPU `< 25s`、`peak_vram_gb <= 14 GB` |

### 7.3 四档运行模式与确定性退出码

- **`fast`**（`just face-tex-bench-v2-fast`）：每个 PR 在 `ubuntu24` 跑快检回归（含换光不变性与跨拓扑法线旋正检验），**`< 20s` CPU**；
- **`cpu-replay`**（`just face-tex-bench-v2-replay`）：每日在 `ubuntu24` 跑全量回放与消融，`< 3 min` CPU；
- **`gpu-nightly`**（Colab T4/L4）：每日在代表用例上跑 `gpu_commercial` 全栈（`MediaPipe + SegFormer + IC-Light/DiffusionRenderer + ControlNet-UV + Skin PBR`），`< 15 min` GPU；
- **`gpu-weekly-all`**（Colab L4/A100）：每周跑全量 16 例 × `cpu_classical` / `gpu_commercial` / `gpu_sota_research` 三轨横向对比与 `fulgur`/`caelum-core` 双渲染重打光。
- **退出码严格复用 `synapse` 契约**：`0` 通过、`10` 参数/许可违规、`20` 输入/资产缺失或 SHA256 失配、`30` GPU 推理服务不可达、`40` Hard/Delta 质量门禁失败、`60` 防作弊/污染拦截。

---


---

## §10 Google GNM (`gnm-v3`) 商用 SOTA 人头拓扑与口腔眼眸增量扩展 (`v1.3 Addendum`)

### 10.1 增补动机与生态协同

在 `v1.0/v1.1` 基线中，高精 SOTA 3DMM 拟合轨（`vhap_flame_fit` / `smirk_flame_fit` / `flame_2023`）受限于 `FLAME-NonCommercial` 协议，而商用轨 `dervgen_head_v1` 底层采用 8+8 维程序化椭球雕琢模板，在真实人类统计先验、齿列舌头与双层眼球解剖上存在结构性短板。Google 开源的 **GNM (`google/GNM` · `google/gnm-v3`)** 以 **Apache-2.0** 协议提供了真实 3D 扫描学习的高精一体化头部模型（`17,821` 顶点 / `17,662` 四边面 / `35,324` 三角面、`253` 维身份、`383` 维去串扰表情、`4` 关节与 `46` 个语义顶点组）。

依据 `all-overview/rfcs/GOVERNANCE.md §10` Tier Q1 单仓实验隔离原则，本增补规约将 `gnm_v3` 首先作为 **`synapse` 内部商用合规一级规范空间与拟合基底** 落地并验证（详细工程设计与数学公式见 [DESIGN_GNM_HEAD_INTEGRATION.md](DESIGN_GNM_HEAD_INTEGRATION.md)）：

1. **新增商用规范 UV 空间 `gnm_v3`（`CANONICAL_UV_SPECS["gnm_v3"]`）与声明式 Recipe 解耦**：
   - `license_id="Apache-2.0"`、`commercial_allowed=True`、主皮肤 UDIM Tile `1001`；同步引入声明式 `FaceTexRecipeSpec` 与商用轨 `cpu_gnm` / `gpu_commercial_gnm`，消除历史硬编码三分支。
   - **UDIM `1001–1007` 解剖分区与零跨仓 `MaterialIR v2` 映射**：`1001` 皮肤（`Skin(1)`，`12,466` 原始顶点 / `24,820` 三角面）、`1002/1003` 左眼内/外角膜（`Eye(2)`）、`1004/1005` 右眼内/外角膜（`Eye(2)`）、`1006` 上下齿龈（`GenericDielectric(0)` + `extras.anatomical_part`）、`1007` 舌头（`Skin(1)` 湿润黏膜 + `extras.anatomical_part`）。导出多 Primitive glTF 2.0 `.glb` 时逐 Tile 执行 `u_local = u - (tile - 1001)` 归零，零修改 `aether/asset_ir/material_ir.h`。
   - **UV 接缝无损拆角、V 轴 SSOT 与质心对齐**：按 `(orig_vertex, round(u_local, 6), round(v_local, 6))` 拆角得到 `12,608` 皮肤渲染顶点（`+142` 拆分顶点 / `24,820` 三角面）；全链路统一内部 `v` 轴（`row = v * (H-1)`）与 glTF/PNG 导出翻行互逆契约；默认施加 `(0.0, 0.275, 0.025) m` 颅骨居中偏移对齐五官原点。
2. **纯 NumPy 无重依赖运行时、官方 68 点重心锚点与活跃子空间 BA**：
   - 保持 `pyproject.toml` 核心依赖 `[numpy, pydantic]` 不变，以纯 NumPy + `float32` BLAS 实现线性身份/表情基 + `(36, 53463)` 姿态修正项 + 4 关节 LBS（与官方 `gnm_numpy.GNM` 数值等价 `<= 1e-6`），并内置 Apache-2.0 官方 `gnm_head_sparse_68.txt`（**0-based** 68 点 3-顶点重心坐标）。
   - 多帧 BA 实施**活跃子空间冻结**（冻结 68 点无梯度的齿/舌/瞳孔/眼球关节）+ **相机/头骨规范自由度锁** + 精确透视雅可比；利用 GNM 46 解剖顶点组精准光栅化 12 区 UV 掩码（显式对齐观察者左右 `-X`/`+X` chirality），并同步标定离线先验坐标。
3. **无偏量化评测与净室 Fail-Closed 红线 (`NEG-FT10`)**：
   - 严格落实 `§9.2` `NEG-FT10`（权重不入 Git、零 `allow_pickle=True`、本地/CAS 缺失或 SHA256 失配退 `20`、`face_gnm_fit` 服务/GPU 缺失退 `30`、禁混入 FFHQ `CC BY-NC-SA` 贴图）。
   - `FaceTexBench-v2` 新增跨拓扑 `UVTransferLUT` 对齐、`fitted_silhouette_iou` 拟合网格轮廓评测及 `--gt-topology gnm_v3` 真形态对比轨，消除椭球自测偏差。
4. **分阶段原子落地与评审溯源**：PR #415 源码评审见 [REVIEW-PR415-GNM-HEAD-INTEGRATION.md](archive/audits/REVIEW-PR415-GNM-HEAD-INTEGRATION.md)；详细设计与 7 张原子 PR（`PR-GNM01 ~ PR-GNM07`）及 Tier Q1 跨仓晋升条件见 [DESIGN_GNM_HEAD_INTEGRATION.md](DESIGN_GNM_HEAD_INTEGRATION.md) 与 [PLAN-GNM-HEAD-INTEGRATION.md](archive/plans/PLAN-GNM-HEAD-INTEGRATION.md)。

---

## §3 总体架构、端到端数据流与三模态路由

### 3.1 端到端系统架构图

```mermaid
flowchart TB
    subgraph S0["输入层: 三模态统一接入 (Single Image / Multi-View / Video)"]
        IN1["单图 (.png/.jpg/.exr)"]
        IN2["多视角图片集 (目录 / 带可选相机 JSON)"]
        IN3["单目人物视频 (.mp4/.mov/.npy)"]
    end

    subgraph S1["Stage 1: 摄取、语义解析与关键帧优选 (face_tex/ingest.py)"]
        DET["人脸检测 + 478/68 关键点 + 19类语义解析 (排除眼镜/头发/手部)"]
        KF["姿态分桶 (Yaw×Pitch) + 清晰度/遮挡/中性度评分<br/>分流: Neutral Bank (基础贴图) + Expression Bank (动态皱纹)"]
        CAL["D65 肤色白平衡 + Linear ACEScg 转换 + 512-D ArcFace 身份锚"]
        DET --> KF --> CAL
    end

    subgraph S2["Stage 2: 3D 参数化头部拟合 (face_tex/fitting.py)"]
        FIT["多帧身份锁定联合 BA (共享 β_id, 逐帧姿态/表情/相机/SH2)<br/>商用轨: MediaPipe+PCA 3DMM (dervgen_head_v1)<br/>SOTA轨: MICA/SMIRK + VHAP-FLAME 2023"]
    end

    subgraph S3["Stage 3: 可见性加权光度 UV 投影与融合 (face_tex/uv_bake.py)"]
        PROJ["Z-Buffer 自遮挡 + cos^α(θ) 掠射衰减 + 解析掩码 + 过曝高光抑制"]
        BLEND["多频段拉普拉斯金字塔无缝拼接 (render_core.pyramid)<br/>+ 视频多帧亚像素 UV 超分 -> Raw Baked UV + Visibility Mask"]
        PROJ --> BLEND
    end

    subgraph S4["Stage 4: 去光照、遮挡补全与 10+1 通道 PBR 分解 (face_tex/delight_pbr.py)"]
        DEL["皮肤去光照: SH2 + 色团高光分离 / IC-Light / DiffusionRenderer"]
        INP["盲区 UV 补全 (严格约束在 1 - M_vis):<br/>双侧对称+Poisson (CPU) / ControlNet-UV / FFHQ-UV (GPU)"]
        PBR["皮肤全 PBR 分解: Albedo / Normal / Micro-Normal(Pore) / Roughness(Toksvig)<br/>Specular / AO-Cavity / Displacement / SSS Thickness / Fuzz Mask"]
        WRK["视频表情差分动态皱纹 (Expression Bank vs Neutral -> ARKit52 Tension Maps)<br/>+ 眼眸极坐标去高光虹膜提取 (EyeTextureSubPack)"]
        DEL --> INP --> PBR
        INP --> WRK
    end

    subgraph S5["Stage 5: 跨拓扑迁移、物理封装与双轨消费 (face_tex/packager.py)"]
        XFER["UVTransferLUT 稀疏重心迁移 (dervgen_head_v1 <-> flame_2023 <-> mpfb2 <-> metahuman)"]
        PACK["16px UV Gutter 扩边 + 肤色物理范围钳制 + MikkTSpace 校验<br/>输出: MaterialIR v2 JSON + 16F EXR + ComposableHuman .glb"]
        XFER --> PACK
    end

    subgraph S6["评测与门禁: FaceTexBench-v1 (bench/face_tex_bench.py)"]
        BENCH["fulgur / caelum 多光源重打光回环 + 5 支柱评分 + Hard/Delta Gate<br/>退出码 0 / 10 / 20 / 30 / 40 / 60"]
    end

    IN1 & IN2 & IN3 --> DET
    CAL --> FIT --> PROJ
    BLEND --> DEL
    PBR & WRK --> XFER
    PACK --> BENCH
```

### 3.2 三种输入模态的差异化执行策略

| 执行维度 | `single_image`（单张照片） | `multi_view`（多视角组图，如 2–12 张） | `video`（单目视频，如 30–600 帧） |
|---|---|---|---|
| **关键帧筛选** | 直接单帧入队；校验人脸有效像素 `>= 128×128` 与清晰度底线 | 逐帧解析 + ArcFace 身份一致性校验（剔除不同人/误检帧，余弦 `< 0.45` 拒收） | 自动按 Yaw `[-75°, +75°]` × Pitch `[-30°, +30°]` 网格分桶：抽取最多 $K_{\text{neu}} \le 12$ 帧高清晰度中性帧入 **`Neutral Bank`**，并抽取最多 $K_{\text{exp}} \le 8$ 帧峰值表情帧入 **`Expression Bank`** |
| **3D 头部拟合** | 单帧关键点+光度回归（`SMIRK/MICA` 或 `MediaPipe+PCA`） | 跨视角锁定同一身份向量 $\beta_{\text{id}}$ 联合 BA（支持已知相机外参透传或无标定联合求解） | 同多视角，锁定全局 $\beta_{\text{id}}$，逐帧平滑求解刚体头部姿态 $[R_t\|t_t]$、表情 $\psi_t$ 与光照 $\gamma_t$（加时序二阶平滑正则） |
| **UV 可见覆盖率** | 约 `38%–52%`（正面五官清晰，侧脸/耳后/下颌盲区高） | 约 `75%–92%`（多角度覆盖左右颊、鼻翼、耳廓与下颌） | 约 `80%–96%`（随人物转头覆盖全头皮以外面部区域，且支持多帧亚像素超分） |
| **UV 补全权重** | **高依赖**：先利用人脸双侧对称性镜像补全单侧遮挡，再由 `UV Inpaint` 补全耳后/颈部/发际线 | **低依赖**：仅修补极小盲区（耳后/鼻底/发际线边缘） | **极低依赖**：仅修补发际线/耳后，可见区域近乎 100% 源自真实拍摄像素 |
| **动态皱纹产出** | 基于年龄/皮肤纹理先验生成静态参考皱纹权重（标记 `wrinkle_source="prior"`） | 若多图中包含不同表情帧则提取差分，否则走先验 | **原生实测提取**：对齐 `Expression Bank` 与 `Neutral Bank` 至同一 UV 空间，抽取抬眉/皱眉/笑纹/眼角鱼尾纹高频法线与凹凸差分图（标记 `wrinkle_source="video_differential"`） |

---

---

## §2 成熟技术选型矩阵与商用许可双轨策略

为兼顾**开箱即用的生产画质**、**商业化法律安全 (`R-LIC-01`)** 与 **CI 零卡可测性**，本 RFC 在每个流水线阶段均选用业界已大规模验证的成熟技术，并划分为 **3 条清晰配方轨 (`Recipe Lanes`)**：

- **`cpu_classical`（默认 CI / 零 GPU 商用轨）**：纯 CPU 向量化实现，零重型权重依赖，全部 `Apache-2.0 / MIT / CC0`，用于快速原型、端到端管线回归与离线无卡环境；
- **`gpu_commercial`（生产默认商用 GPU 轨）**：全部组件严格通过 `commercial_allowed = True`（`Apache-2.0 / MIT / BSD / CC0`）审核，可直接用于商业项目交付与 `foundary` 生产容器部署；
- **`gpu_sota_research`（学术 SOTA 对照与内部标杆轨）**：挂载 `FLAME 2023`、`VHAP`、`MICA/SMIRK`、`FFHQ-UV`、`InsightFace` 等业界顶级学术模型，用于生成内部质量上限标杆、数据蒸馏与消融对照（开启 `--commercial-only` 时硬拦截）。

### 2.1 五阶段成熟技术选型总表

| 流水线阶段 | 核心职责 | `cpu_classical`（零 GPU 确定性轨） | `gpu_commercial`（生产商用 GPU 轨） | `gpu_sota_research`（研究 SOTA 上限轨） |
|---|---|---|---|---|
| **Stage 1 · 检测、关键点与 19 类人脸解析** | 人脸裁剪、姿态估计、478/68 关键点、眼镜/头发/手部遮挡剔除、关键帧优选 | 几何/色度皮肤掩码 + 合成/外部传入关键点 + 拉普拉斯清晰度 & Yaw/Pitch 分桶 | **MediaPipe Face Landmarker** (`Apache-2.0`, 478 3D 关键点 + 52 ARKit 系数) + **SegFormer-B2 Face Parsing** (`Apache-2.0` 架构/商用权重) | **InsightFace SCRFD + 2D106** + **FaRL / BiSeNet-CelebAMask-HQ** + **ArcFace R100**（身份离群过滤） |
| **Stage 2 · 3D 参数化头部拟合与 UV 对应** | 求解相机内/外参、头姿、共享身份形变 $\beta_{\text{id}}$ 与逐帧表情 $\psi_t$ | PnP + 轻量 PCA 3DMM 关键点最小二乘拟合（`dervgen_head_v1` `CC0/Apache-2.0` 模板，多帧锁定 $\beta_{\text{id}}$） | **MediaPipe 478 + 多帧关键点/轮廓联合 BA**（`dervgen_head_v1` / `mpfb2_head` `CC0` 模板 + 可选 `ARKit52` 基底，纯商用） | **单图**：`MICA`（度量身份）+ `SMIRK` / `EMOCA v2`（精准表情）；<br>**多图/视频**：**VHAP 风格多帧联合 FLAME 2023 光度 + 关键点 BA**（锁定全局 $\beta_{\text{id}}$） |
| **Stage 3 · 多视角/视频光度 UV 烘焙融合** | 像素反投至规范 UV、剔除自遮挡与掠射拉伸、无缝拼接、视频多帧超分 | Z-Buffer 深度测试 + $\cos^\alpha\theta$ 权重 + 解析遮挡掩码 + **拉普拉斯金字塔多频段 UV 融合**（复用 `render_core.pyramid`） | 同左 + 向量化 GPU/NumPy **多帧亚像素 UV 超分对齐（2K/4K）** + 局部色度增益对齐（Poisson / Gain Compensation） | 同左 + 可微光栅精调 UV 对应（消除微米级表情配准错位，复用 `fulgur` / PyTorch 可微光栅） |
| **Stage 4A · 皮肤去光照与 UV 遮挡补全** | 去除硬阴影/油光高光/环境偏色；补全耳后、下颌、被刘海/眼镜遮挡 UV 区域 | **皮肤色团约束 2 阶 SH 去光照**（扩展 `synapse.recon.delight`）+ 高光色度分离 + **双侧镜面对称 + Poisson/Telea UV 补全** | **`IC-Light` / `NVIDIA DiffusionRenderer`**（`synapse` 既有适配）条件去光照 + **SDXL / FLUX ControlNet-UV Inpaint**（仅在不可见掩码区补全，可见区 100% 保真） | **`Relightify` / `FFHQ-UV` / `OSTeC`** UV 空间去光照与身份保持补全 + `DiffusionRenderer` 联合反演 |
| **Stage 4B · 微观毛孔与全套 PBR/动态皱纹分解** | 产出 10 通道皮肤 PBR（含毛孔微法线、粗糙度、高光、凹凸、SSS 厚度、毳毛）+ 表情皱纹 + 眼眸虹膜 | 解剖 UV 先验图（T 区油光、耳/眼睑 SSS 厚度、毳毛区）+ 频域高频残差提取微法线/AO + **Toksvig 方差** + 视频 Neutral/Peak 差分动态皱纹 + 极坐标虹膜去高光 | **商用皮肤 Albedo-to-PBR 轻量网络 / ControlNet-Normal-Roughness-Skin** + 高频毛孔微法线超分（2K/4K）+ 视频表情差分动态皱纹 + 眼部去角膜反光 | **`HiFi3D++` / `HRN` / `ID2PBR` / `AvatarMe++`** 级联 4K 皮肤反射率与微观毛孔法线/置换合成 |
| **Stage 5 · 后处理、跨拓扑迁移与引擎打包** | 物理范围钳制、接缝修复、跨 UV 迁移、引擎资产导出 | 16px Gutter 扩边 + 接缝平滑 + `UVTransferLUT` 重心迁移 + ACEScg 校准 + `MaterialIR v2` JSON / `.glb` / 16F `.exr` | 同左（100% 确定性物理后处理，保证 `fulgur` 与 `caelum-core` 双轨零差异） | 同左 + 可选 `fulgur` / `caelum-core` 离屏多光源重打光质检回环 |

> [!NOTE]
> **为什么选择“参数化规范 UV 烘焙 + 局部掩码神经补全 + 解剖/神经混合 PBR 分解”而非端到端直接用通用文生图生成整张 UV？**
> 1. **100% 像素级身份保真**：输入照片/视频里清晰可见的皮肤区域（五官、痣、雀斑、眉形、唇纹）直接由光度投影与精确去光照保留，绝不让扩散模型“重画一张陌生人的脸”；扩散/神经补全严格通过 **Visibility Mask $M_{\text{vis}}(u,v)$** 仅作用于被遮挡/不可见 UV 区域（如耳后、发际线遮挡处、单图侧脸盲区）及边界过渡带！
> 2. **天然兼容动画绑定**：规范 UV 空间与 `ARKit52` 表情基、解剖分区先验图（T-zone、眼睑、耳廓、唇线）严格对齐，生成的贴图可直接挂接到 `ComposableHuman`、`asset-forge`、`fulgur` 和 `caelum-core` 驱动表演，无需美术手工重绘 UV。

---
