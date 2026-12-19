---
type: Reference
title: "SYN-RFC-0071 详细规约：GT 模型分级、渲染协议、消融管线与评测矩阵"
description: "SYN-RFC-0071 (ReconBench-v1) §4–§8 完整规约（自 56.8 KB 主 RFC 无损拆出）。"
tags: [synapse, rfc, reference, spec]
status: active
last_revised: "2026-12-19"
stale_after: "2027-06-19T00:00:00Z"
---
# SYN-RFC-0071 详细规约：GT 模型分级、渲染协议、消融管线与评测矩阵

> **主规范回链**: [SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md)（本文件自原超 30 KB RFC 无损拆出，保留全部参数矩阵与细表。）

## §4 分级高质量 3D Ground-Truth 模型集合规范 (`Tier A – Tier F`)

### 4.1 复杂度分层设计（24 个核心标准模型，从简单到复杂，重点覆盖人体）

所有模型均以**右手 Y-Up、贴地 `Y_min = 0`、规范化边界球半径 `R = 1.0 m`（人体按真实米制身高 `1.65–1.80 m` 记录 `metric_height_m` 并在评估时支持双模式）**入库，同时保存原始高精三角/四边面 `.fmesh.bin`（v2 `PolyMeshIR`）与标准 `.glb`。

| Tier 编号 | 复杂度层级 | 模型数量 | 典型资产构成与几何挑战 | 关键检验目标 | 许可层级 |
|---|---|:---:|---|---|---|
| **`Tier A`** (`tier_a_primitives`) | L1 · 基础解析几何与组合体 | **4** (`R01–R04`) | `R01` 倒角立方体（锐棱）、`R02` 环面（亏格 $g=1$ 穿洞）、`R03` 组合布尔机械块（凹槽与阶梯）、`R04` 程序化参数化人偶（`humanoid_53`） | 检验基础尺度、穿洞拓扑保持（避免环面被糊死）、90° 锐棱保真；**支持 100% 离线程序化确定性生成（`fast` 套件核心）** | `Apache-2.0`（仓库内置程序化） |
| **`Tier B`** (`tier_b_hardsurface`) | L2 · 工业硬表面与日用道具 | **4** (`R05–R08`) | `R05` 马克杯/带手柄器皿（手柄细柱与空心内腔）、`R06` 机械齿轮/相机（密集精细结构与对称孔洞）、`R07` 复古椅子（细腿骨架与大比例负空间）、`R08` 复杂交通工具/头盔（曲率平滑与硬折线并存） | 检验细结构断裂、空腔/负空间误填充、硬边圆化与倒影几何变形（来源：GSO / Poly Haven / ABC MIT / Thingi10K MIT） | `Tier-C` (`CC0` / `CC-BY-4.0` / `MIT`) |
| **`Tier C`** (`tier_c_thin_and_topo`) | L3 · 薄壁、开放表面与高亏格结构 | **3** (`R09–R11`) | `R09` 盆栽植物/宽叶片（`kOpenSurfaceAllowed` 薄片）、`R10` 镂空花瓶/铁艺灯笼（高亏格多孔）、`R11` 飘逸披风/布料褶皱（单层薄布深褶） | 检验重建与后处理对**开放表面边界的保护**（禁误封口）、高亏格漏孔和薄片双面粘连 | `Tier-C` (`CC0` / `CC-BY-4.0`) |
| **`Tier D`** (`tier_d_organic_sculpt`) | L4 · 高细节有机生物与雕刻 | **3** (`R12–R14`) | `R12` 经典石膏雕像/半身像（高频皱纹与浮雕）、`R13` 四足动物（尾巴/耳朵/四肢细长拓扑）、`R14` 复杂幻想生物/龙雕（多附肢与鳞片高频细节） | 检验高频表面细节保留（`HD95`、`Normal Consistency`）、多附肢自遮挡与背面脑补合理性 | `Tier-C` (`CC0` / `CC-BY-4.0` / `MIT`) |
| **`Tier E`** (`tier_e_humanoid`) | L5 · 人体全谱系（从裸模白模到复杂动态服饰数字人） | **7** (`R15–R21`) | `R15` 标准 A-Pose 裸体人偶（MPFB2 / MakeHuman `CC0` 全身比例基线）；<br>`R16` T-Pose 写实人体（面部五官与耳廓保真）；<br>`R17` **五指张开手部高精局部/全身模型**（检验手指粘连与指缝拓扑）；<br>`R18` 动态动作姿态人体（非对称肢体遮挡，如跨步/举臂）；<br>`R19` 日常着装数字人（`Soldier.glb` / `Michelle.glb` 同源可商用资产，衣服褶皱与发丝轮廓）；<br>`R20` 宽松长裙/大衣数字人（裙摆空腔与肢体遮挡）；<br>`R21` 带道具交互人体（手持长杆/背包，测试接触区域粘连与比例畸变） | **人体专项核心战区**：校验全局/分部位（头部、双手、双足、躯干）加权 Chamfer、双侧对称性误差、四肢长度比例误差、五指分离度、`RFC 0044` 白模底线（$\ge 1500$ 顶点+铰接四肢）及可选 `UniRig` 绑定后弯曲形变健康度 | `Tier-C` (`CC0` / `MIT` / `Apache-2.0` / `CC-BY-4.0`) |
| **`Tier F`** (`tier_f_adversarial`) | L6 · 对抗压力与跨渲染器一致性 | **3** (`R22–R24`) | `R22` 强自遮挡螺旋/嵌套壳体（测试内壳剔除与深度歧义）；<br>`R23` 细长高纵横比物体（长剑/天线，测试采样稀疏断裂）；<br>`R24` 双渲染器一致性金标资产（`fulgur` vs `caelum-core` 跨渲染器白模对比基准） | 验证极端几何、跨渲染器一致性（`cross_renderer_iou >= 0.95`）及反作弊红线 | `Apache-2.0` / `CC0` |

### 4.2 许可隔离、去污染锁与算存分离

1. **SPDX 许可与商业安全闸 (`NEG-RB01`)**：
   - `Tier A–F` 全部 24 个 GT 模型必须通过 [prepare_benchmark_assets.py](../scripts/prepare_benchmark_assets.py) 的 `ALLOWED_TIER_GIT_SPDX`（`{"CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause", "CC-BY-4.0"}`）校验；
   - 被评测的 3D 重建模型自身按 `STUDIO_MODEL_PROFILES[model_id].commercial_allowed` 显式标记 `commercial_tier`（`commercial` vs `research_only`），排行榜支持 `--commercial-only` 一键过滤。
2. **`SimHash64` 评测集零泄露锁 (`NEG-RB02`)**：
   - 每个 GT 资产在入库清单时由 `@aether//geo` `compute_geometry_simhash64` 计算 64-bit 姿态不变几何指纹并写入 `manifest_v1.json`；
   - 评测经过后训练/LoRA 微调的自研模型时，复用 [jev_eval_bench.py](../python/synapse/bench/jev_eval_bench.py) 的 `audit_simhash_zero_collision`（汉明距离 `< 6` 强制抛 `RewardHackingError`，退出码 `60`），防止刷榜作弊。
3. **算存分离与 SHA256 完整性校验**：
   - 资产清单 `benchmarks/recon_bench/manifest_v1.json` 纳入 Git 版本控制（`< 64 KB`），记录每个模型的 `gt_mesh_sha256`、`views_manifest_sha256`、`orbit_video_sha256` 与 `simhash64`；
   - 原始高精 GT 模型、多视角图像包、60 帧环绕视频与 CPU 回放包托管于 `gdrive:dervgen/data/benchmarks/recon_bench_v1/`，本地开发与 Colab 节点通过 `rclone` 按需拉取并逐文件校验 SHA256（缺失或不匹配严格返回退出码 `20`）。

---

## §5 确定性 3D 白模多视角与环绕视频渲染协议 (`Whitebox Rendering Protocol`)

### 5.1 为什么默认使用「白模（Clay / Whitebox）」渲染？

1. **因果解耦**：白模采用统一的中性漫反射灰陶材质（Albedo = `0.72` 线性灰度，Roughness = `0.78`，Metallic = `0.0`，无贴图/无镜面假高光），彻底消除纹理高频图案与复杂材质反射对 3D 重建的干扰，直接度量模型从**纯剪影 + 明暗法线（Shape-from-Shading）+ 多视角几何视差**恢复真实 3D 形体的硬实力；
2. **契合业务闭环**：DervGen 管线（`RFC 0044` / `RFC 0099`）的核心链路正是“白模渲染/概念草图 → 3D 几何重建 → 拓扑优化 → 材质重绘/PBR 烘焙”；
3. **保留多模态扩展轨**：除默认 **`clay_matte`**（中性 D65 三点工作室软光白模）外，渲染器同时支持：
   - **`clay_normal`**（视空间/世界空间法线着色白模，用于测法线条件先验或与 `fulgur --diag-mode clay_normal` 对齐）；
   - **`textured_pbr`**（保留原资产 PBR 材质，用于对照评测“白模 vs 带贴图”对 `TRELLIS.2` / `Hunyuan3D` 重建精度的影响，作为专项消融开关 `--shading-mode`）。

### 5.2 标准相机阵列与视频协议 (`Camera Rig Presets`)

所有相机遵循统一右手 `Y-Up` 约定（与 `E2E_CAMERA_RIG_V1` 及 `MotionBench` 一致），焦距 `FOV = 40°`（默认），球面半径 `r = 2.2 × R_bsphere`（自动适配物体边界球，确保前景占画幅 70%–82% 零裁切），分辨率默认 `512×512`（可选 `1024×1024`），输出透明背景 RGBA PNG（Alpha 精确对应 FGPP 轮廓掩码）+ 中性灰底 RGB PNG（`#808080`）+ 同步 `camera_rig.json`（内外参 4×4 `w2c`、内参 `K`、FOV、相机坐标系标记）：

| 预设 ID | 视图/帧数 | 相机排布规范 | 适用重建模型族 |
|---|:---:|---|---|
| **`rig_1v_front`** | 1 图 | 正面偏转 `0°`（或 3/4 正面 `+25°`），仰角 `+15°` | 单图 3D 重建基线（`TripoSG`、`TRELLIS`、`InstantMesh` 单图模式） |
| **`rig_4v_ortho`** | 4 图 | 方位角 `0°, 90°, 180°, 270°`，仰角 `+15°` | 4 视图快速重建（`TRELLIS.2`、`Hunyuan3D`、`InstantMesh` MV） |
| **`rig_6v_hex`** | 6 图 | 方位角每 `60°` 均布，交替仰角 `+20° / -10°` | 六视角多仰角覆盖（对齐 `Zero123++` / `InstantMesh` 6-view 分布） |
| **`rig_8v_studio`** *(默认多视角)* | 8 图 | 方位角每 `45°` 均布，仰角 `+15°`（与 `E2E_CAMERA_RIG_V1` 100% 对齐） | 通用多视角重建主力档与 `Visual-JEV` 输入对齐 |
| **`rig_12v_multielev`** | 12 图 | 3 层仰角（`-10°`, `+15°`, `+45°`）× 4 方位角（含头顶/腋下/下颌覆盖） | **人体 (`Tier E`) 与复杂遮挡 (`Tier C/D/F`) 推荐档** |
| **`rig_orbit_60f`** *(默认环绕视频)* | 60 帧 (`30 fps`, 2.0s) | `360°` 平滑环绕 + 正弦微俯仰 `15° + 10°·sin(2θ)`，编码为无损/高码率 `H.264 MP4` | 视频转 3D 模型（`DUSt3R+SAM2`、`ReconPipeline`、视频基础模型重建） |
| **`rig_eval_novel_12v`** *(隔离评估视角)* | 12 图 | 黄金螺旋（Fibonacci Sphere）未见新视角（与输入视角最小夹角 $\ge 15°$） | **仅用于 Stage 4 重渲染新视角视觉一致性对比，严禁输入给重建模型 (`NEG-RB03`)** |

### 5.3 双渲染器与纯 CPU 快检回退契约

- **`fulgur`（默认真值渲染器）**：调用 `fulgur asset-viewer --headless --require-rhi --camera-path-json <rig.json> --diag-mode clay_normal|pbr`，同步输出多视角 RGBA PNG、线性深度与世界法线（FGPP 子集）；
- **`caelum`（离线路径追踪参考）**：通过 `caelum-core` 无头路径追踪导出物理软阴影与全局光照白模，用于消除实时光栅阴影偏差并执行 `--renderer both` 双渲染器一致性验证（要求同视角 `cross_renderer_iou >= 0.95`）；
- **纯 NumPy `SoftwareRasterizer`（仅限 `--mode fast` 离线单测）**：复用 `synapse.render_core.SoftwareRasterizer` 为 `Tier A` 程序化模型提供毫秒级零 GPU 渲染，但标记 `renderer_fidelity = "preview_sw"`，**严禁冒充 GPU/路径追踪真值进入 `gpu-nightly` / `gpu-weekly-all` 正式榜单**。

---

## §6 可插拔「前处理 → 3D 重建 → 后处理」管线与消融引擎

为了系统量化评估**不同重建模型 + 各类经典算法与神经模型前/后处理组合**的真实效果，本 RFC 定义标准化的三段式可插拔协议与声明式消融配方。

### 6.1 统一中间数据契约 (`ReconStageContext`)

```python
@dataclass
class ReconStageContext:
    asset_id: str
    views_rgba: list[np.ndarray]          # [N, H, W, 4] uint8/float32
    camera_rig: dict[str, Any]            # K, w2c[N, 4, 4], convention="opengl_y_up"
    video_path: Path | None = None        # 可选环绕视频路径
    aux_depths: list[np.ndarray] | None = None
    aux_normals: list[np.ndarray] | None = None
    mesh_path: Path | None = None         # 重建/后处理产出的 .glb / .fmesh.bin
    mesh_vertices: np.ndarray | None = None
    mesh_faces: np.ndarray | None = None
    stage_timings_sec: dict[str, float] = field(default_factory=dict)
    stage_metadata: dict[str, Any] = field(default_factory=dict)
```

### 6.2 可插拔前处理阶段注册表 (`PreprocessStage` · `synapse.recon.preprocess`)

| 类别 | Stage ID | 算法 / 模型说明 | 典型作用与消融假设 | 依赖层级 |
|---|---|---|---|---|
| **经典 CV** | `alpha_crop_center` | 基于 Alpha/前景掩码裁切并按 85% 安全边距正方形居中填充 | 消除不同视角物体占比抖动，稳定单图/多图 LRM 与 DiT 尺度 | 纯 NumPy（基础） |
| **经典 CV** | `bg_chroma_flood` | 无 Alpha 场景下的边缘洪泛/GrabCut 背景抠图与毛刺腐蚀 | 评测无 GT 掩码时的经典抠图鲁棒性 | `[image]` (`cv2`) |
| **经典 CV** | `d65_exposure_norm` | 白平衡与直方图分位数曝光归一化 | 对抗跨渲染器（`fulgur` vs `caelum`）亮度偏移 | 纯 NumPy |
| **经典 CV** | `clahe_clay_enhance` | LAB 亮度通道受限自适应直方图均衡（CLAHE） | 强化白模微弱法线明暗起伏，检验是否改善高频雕刻细节恢复 | `[image]` (`cv2`) |
| **经典 CV** | `bilateral_denoise` | 保边双边滤波 | 抑制路径追踪低 SPP 噪点或视频压缩块效应 | `[image]` (`cv2`) |
| **经典 CV** | `video_sharp_keyframe` | 基于拉普拉斯方差与相机角距均匀性的环绕视频关键帧筛选（60f → 8/12 帧） | 为多视角重建模型自动从环绕视频抽取最优清晰正交帧 | 纯 NumPy / `[image]` |
| **经典 CV** | `pose_noise_inject` | 可控相机外参扰动注入（仅用于抗噪压力消融） | 量化重建模型对估计相机误差的敏感度 | 纯 NumPy |
| **神经模型** | `rembg_birefnet` / `sam2_mask` | BiRefNet / SAM2 语义前景分割（经 `dervgen_serving` 或本地懒加载） | 对比真实抠图模型与 GT Alpha 掩码的精度落差 | `[gpu]` / Serving |
| **神经模型** | `mv_expand_zero123` / `mv_adapter` | 单图输入扩展为 6/8 视角一致性白模图（`MV-Adapter` / `Zero123++`） | 量化“单图直出 3D” vs “单图 → 多视角扩散 → 多视角 3D 重建”的净提升 | `[gpu]` / Serving |
| **神经模型** | `sr_upscale_2x` | 2× 轻量超分前处理（针对低分辨率 256px 退化输入消融） | 验证超分前处理对细结构（手指/锐棱）的挽救效果 | `[gpu]` / Serving |
| **神经模型** | `intrinsic_delight_pre` | 图像空间本征去光照（`synapse.recon.delight`） | 用于 `textured_pbr` 对照轨去除强阴影干扰 | `synapse.recon` |

### 6.3 统一 3D 重建模型适配器注册表 (`ReconModelAdapter` · `synapse.recon.bench_adapters`)

| Adapter ID | 输入模态 | 底层实现 | 商用许可 (`commercial_allowed`) | 运行环境 |
|---|---|---|---|---|
| **`replay`** | 预生成归档 | 读取 Drive/本地回放目录中已锚定的重建 `.glb`/`.npz` | `True` | CPU（`fast` / `cpu-replay`） |
| **`visual_hull_sdf`** | 多视角 RGBA + `camera_rig` | 纯 CPU 多视角剪影雕刻（Visual Hull）+ Marching Cubes 经典 3D 重建基线 | `True` (`Apache-2.0`) | CPU（零 GPU 可跑真几何重建！） |
| **`instantmesh`** | `single_image` / `multi_view` | `dervgen_serving` `instantmesh`（LRM） | `True` (`Apache-2.0`) | Colab T4/L4 GPU |
| **`triposg`** | `single_image` | `dervgen_serving` `triposg`（SDF-DiT） | `True` (`MIT`) | Colab T4/L4 GPU |
| **`trellis`** | `single_image` | `dervgen_serving` `trellis`（v1 Base） | `True` (`MIT`) | Colab T4/L4 GPU |
| **`trellis2`** | `single_image` / `multi_view` | `dervgen_serving` `trellis2`（O-Voxel Native） | `True` (`MIT`) | Colab L4/A100 GPU |
| **`hunyuan3d`** | `single_image` / `multi_view` | `dervgen_serving` `hunyuan3d`（Shape+Paint） | `False` (`Tier-R`) | Colab L4/A100 GPU |
| **`dust3r_sam2`** | `multi_view` / `video_orbit` | `dervgen_serving` `dust3r_sam2`（视频/多视角稠密点云+泊松建网） | `False` (`Tier-R`) | Colab T4/L4 GPU |
| **`synapse_recon`** | `video_orbit` / `multi_view` | 仓库原生 `synapse.recon.ReconPipeline` | `True` (`Apache-2.0`) | CPU / GPU |
| **`composable_human`** | `single_image` / `video_orbit` | `dervgen_serving` `composable_human`（`RFC 0093` 人体专用） | `False` (`Tier-R`) | Colab L4 GPU（`Tier E` 专项） |

### 6.4 可插拔后处理阶段注册表 (`PostprocessStage` · `synapse.recon.postprocess_pipeline`)

严格遵守 `RFC 0100` / `R-PY-01`，所有网格拓扑与几何重算优先调用 `@aether//geo`（`aether_geo` `cp312`），绝不编写纯 Python 逐顶点/逐面循环：

| 类别 | Stage ID | 算法 / 模型说明 | 对应上游契约 |
|---|---|---|---|
| **经典几何 (`@aether//geo`)** | `pca_canonicalize_ground` | PCA 规范轴向对正 + `Y_min = 0` 贴地 + 尺度归一化 | `RFC 0100` Stage 1 |
| **经典几何 (`@aether//geo`)** | `sanitize_cull_shells` | 焊接 + 碎屑清除 + 26 向 BVH 隐蔽内壳剔除 + 绕向统一 + 拓扑策略感知补洞/水密 SDF 包络 | `RFC 0100` Stage 2 (`kStrict` / `kOpenSurfaceAllowed`) |
| **经典几何 (`@aether//geo`)** | `taubin_isotropic_remesh` | Taubin $\lambda\|\mu$ 保体积去阶梯波纹 + HalfEdge 各向同性重网格化 | `RFC 0100` Stage 3a |
| **经典几何 (`@aether//geo`)** | `cross_field_quad_retopo` | 纯 C++20 交叉场四边面重拓扑（`PolyMeshIR`） | `RFC 0100` Stage 3b |
| **经典几何 (`@aether//geo`)** | `guided_anatomy_quad_retopo` | 注入人体手臂/腿部/五指/面容解剖先验环的引导四边重拓扑（`Tier E` 专用） | `RFC 0100` `topology_guide.h` |
| **经典几何 (`@aether//geo`)** | `qem_simplify_normals` | 属性锁边 QEM 简化 + 按二面角裂分硬法线 + 正交切线重构 | `RFC 0100` Stage 4 |
| **经典几何 (`@aether//geo`)** | `meshopt_preset:<name>` | 一键调用 `RFC 0100` 完整 5 档封装（`game_ready` / `sculpt_quad` / `print_watertight` / `foliage_open` / `lookdev_high`） | `dervgen_serving/postprocess.py` |
| **经典几何 (`@aether//geo`)** | `bilateral_symmetry_snap` | 可选 X 轴双侧镜像对称校准（用于硬表面与 A/T-Pose 人体） | `RFC 0100` Stage 1 |
| **神经/混合** | `uv_space_delight` | 烘焙后 UV 空间本征去高光阴影（用于 `textured_pbr` 轨） | `apply_uv_space_delight` |
| **神经/混合** | `hybrid_h1_best_of_n` | `N=4` 参数组并行优化 + L0–L2 过滤 + `QuadJevCritic` 重排选优 | `RFC 0105` `Judge-Solver H1` |
| **神经/混合** | `hybrid_h3_macro_surgery` | `QuadDiag` 热点 → `macro_camera` → `QuadJevCritic` 复核 → C++ 可撤销局部手术（带 `HD95` 回滚保护） | `RFC 0105/0106` `Judge-Solver H3` |
| **神经/混合** | `unirig_deform_audit` | 对 `Tier E` 人体模型执行自动绑骨 + 肘/膝 90° 弯曲形变健康审计（只读评分） | `RFC 0099/0105` `UniRig` |

### 6.5 声明式消融配方 (`benchmarks/recon_bench/recipes_v1.yaml`)

基准内置 6 组标准消融配方，支持任意 `--models M1,M2 --recipes R1,R2` 笛卡尔积执行并自动计算相对 `raw_baseline` 的逐项 $\Delta$ 增益：
1. `raw_baseline`：`pre=[]` → `model` → `post=[]`（裸模型原始能力下限）；
2. `pre_classical`：`pre=[alpha_crop_center, d65_exposure_norm, clahe_clay_enhance]` → `model` → `post=[]`；
3. `post_meshopt_game`：`pre=[alpha_crop_center]` → `model` → `post=[meshopt_preset:game_ready]`；
4. `post_meshopt_quad`：`pre=[alpha_crop_center]` → `model` → `post=[meshopt_preset:sculpt_quad]`；
5. `full_classical`：`pre=[alpha_crop_center, d65_exposure_norm, video_sharp_keyframe]` → `model` → `post=[sanitize_cull_shells, guided_anatomy_quad_retopo, qem_simplify_normals]`；
6. `full_hybrid_jev`：`pre=[sam2_mask, alpha_crop_center, mv_expand_zero123]` → `model` → `post=[meshopt_preset:sculpt_quad, hybrid_h3_macro_surgery]`。

---

## §7 双维对比与独立质量评测体系 (`Dual-Axis Evaluation Protocol`)

### 7.1 Step 0：确定性 3D 规范配准 (`python/synapse/inspect/mesh_align_3d.py`)

为彻底解决神经 3D 重建模型输出坐标原点、朝向与尺度不统一的问题，在计算任何几何对比指标前强制执行两阶段规范配准：
1. **阶段 A — 粗配准 (`Coarse Global Alignment`)**：
   - 将 GT 与预测网格按面积加权均匀采样 $N = 10,000$ 表面点（`sample_mesh_surface`），先做质心对齐与 RMS 半径归一；
   - 在 `24` 组八面体主轴旋转群（正交旋转，含 $90°$ 步进偏航/滚转/俯仰）上并行搜索初始朝向（针对对称物体辅以 `synapse.inspect.align` 轮廓 IoU 消歧），取双边 Chamfer 最小 Top-3 候选；
2. **阶段 B — 精配准 (`Multi-Start ICP`)**：
   - 从 Top-3 候选启动点到点 / 点到面迭代最近点（ICP，带 trimmed 90% 抗离群点截断），分别求解：
     - **`SE(3)` 刚体变换** $(R, t)$（用于度量真实尺度的 `metric_scale_abs_err` 与 `se3_chamfer_mm`）；
     - **`Sim(3)` 相似变换** $(s, R, t)$（用于度量尺度无关纯形体还原度的 `sim3_chamfer_mm`、`accuracy_mm`、`completeness_mm`、`hd95_bbox_pct`、`f_score_1pct`、`volumetric_iou_3d`）。
   - **双轨输出铁律**：仿照 `MotionBench-v1` 同时报告 `MPJPE` 与 `PA-MPJPE`，评分卡**同时记录 `metric_scale_abs_err` 与 `sim3_*` 指标**，防止“仅靠任意缩放掩盖尺度崩坏”。

### 7.2 Axis 1：GT vs 重建模型有参考对比指标 (`Δ-Fidelity`)

| 子维度 | 指标键名 (`TRACKED_RECON_METRICS`) | 优化方向 | 数学定义与实现底座 |
|---|---|:---:|---|
| **3D 几何精度与完备性** | `sim3_chamfer_mm` | ↓ | `Sim(3)` 对齐后对称双边 Chamfer 均值（`aether_geo` / [roundtrip.py](../python/synapse/metrics/roundtrip.py)，同步记录 PointNet `sum` 口径） |
| | `accuracy_p2s_mm` | ↓ | 预测点到 GT 表面的单向均距（`Pred → GT`），暴露“凭空长出的伪影/浮壳” |
| | `completeness_p2s_mm` | ↓ | GT 点到预测表面的单向均距（`GT → Pred`），暴露“缺失的手指/背面塌陷/细腿丢失” |
| | `hd95_bbox_pct` | ↓ | 第 95 百分位双边 Hausdorff 距离占 GT 边界框对角线百分比（抗单点毛刺且锁定局部最大几何漂移） |
| | `f_score_1pct` / `f_score_2pct` | ↑ | 容差 $\tau = 1\%$ 与 $2\%$ BBox 对角线处的 Precision–Recall 调和均值 |
| | `normal_consistency_cos` | ↑ | 最近邻匹配表面点间的法线余弦相似度均值（直接反映光滑曲面与锐棱法线质量） |
| | `volumetric_iou_3d` | ↑ | $64^3$ 规范体素网格内的占用体素 3D 交并比（对水密实心网格检验体积保真） |
| | `metric_scale_abs_err` | ↓ | 预测尺度相对 GT 的绝对比例偏差 $|s - 1|$ |
| **未见新视角视觉一致性** *(12 个隔离 Fibonacci 视角重渲染)* | `novel_silhouette_iou` | ↑ | 未见新视角下预测与 GT 白模剪影平均 IoU |
| | `novel_depth_l1_norm` | ↓ | 前景交集区域归一化线性深度 L1 误差 |
| | `novel_normal_err_deg` | ↓ | 未见新视角渲染法线图平均夹角误差（°） |
| | `novel_ssim` / `novel_psnr_db` | ↑ | 同光照白模重渲染 SSIM（`11×11`）与 PSNR（dB） |
| | `novel_dino_cos_sim` | ↑ | DINOv2 多视角语义特征余弦相似度（可选 `[gpu]` 指标） |
| | `cross_renderer_iou` | ↑ | `--renderer both` 时 `fulgur` vs `caelum-core` 渲染一致性 IoU |
| **人体与细节专项** *(`Tier E` 必算)* | `roi_head_hand_foot_chamfer_mm` | ↓ | 按 GT 解剖语义分区（头/双手/双足）计算的局部加权 Chamfer，防止大面积躯干掩盖五指/面部崩坏 |
| | `bilateral_symmetry_err_mm` | ↓ | 对称体（A/T-Pose 人体与对称硬表面）沿主对称面镜像翻转后的 Chamfer 偏差 |
| | `limb_proportion_err_pct` | ↓ | 躯干/上下肢包络比例相对 GT 的最大百分比偏差 |
| | `whitebox_coarseness_pass` | ↑ | `RFC 0044` 白模底线门禁（顶点数 $\ge 1500$ + 铰接四肢可分性，`validate_whitebox_coarseness_floor`） |

### 7.3 Axis 2：无参考独立生成 3D 质量评估 (`Intrinsic Quality`)

完全复用 `synapse.inspect` 与 `RFC 0100/0105/0106` 既有指标，即使脱离 GT 也能独立判定产出模型是否达到资产入库/生产可用标准：

| 子维度 | 指标键名 | 优化方向 | 说明与实现底座 |
|---|---|:---:|---|
| **Tier-0 拓扑硬健康** | `is_manifold` / `non_manifold_edges` | ↑ / ↓ | 流形完整性（`validate_mesh_geometry` + `@aether//geo`） |
| | `is_watertight` | ↑ | 闭合水密性（对 `kOpenSurfaceAllowed` 薄片自动豁免并转检 `open_boundary_preserved`） |
| | `self_intersecting_ratio` | ↓ | 自穿插三角对占比 |
| | `floating_island_ratio` | ↓ | 孤立浮游碎壳面数占比 |
| | `sliver_face_ratio` | ↓ | 长宽比 $> 20:1$ 的狭长畸变面占比 |
| | `interior_shell_ratio` | ↓ | 26 向可见性判定的隐蔽内部空壳面数占比（检出 Goodhart 空壳废面） |
| **表面平滑与四边布线** | `surface_roughness_var` | ↓ | 表面高频锯齿/体素阶梯粗糙度方差（`synapse.recon.geometry`） |
| | `quad_score_composite` | ↑ | `RFC 0105` `QuadScore`（启用四边面重拓扑配方时必算，涵盖 `quad_ratio` / `v4_ratio` / `Js_p10` / 螺旋与关节极点） |
| | `acmr_vcache` | ↓ | `meshoptimizer` 顶点缓存未命中率（实时引擎就绪度） |
| **Visual-JEV 感知缺陷** *(可选 GPU/vLLM)* | `jev_cleanliness_score` | ↑ | $1 - \max_k P_{\text{defect},k}$ 或加权清洁度，基于 13 探针校准 `QuadJevCritic`（严守 `NEG-105-08`：仅作附加感知轴，绝不覆写 Tier-0 拓扑硬门禁） |
| **工程效率与契约** | `total_pipeline_sec` / `peak_vram_gb` | ↓ | 端到端耗时（拆分为 `pre_sec` / `recon_sec` / `post_sec`）与峰值显存 |
| | `glb_export_contract_pass` | ↑ | 输出 `.glb` 严格通过有限顶点、非空面片与 `@aether//io` 往返解析检查 |

### 7.4 5 大支柱归一化雷达分 (`0..100`) 与 Hard Gate + Baseline Delta Gate

仿照 `MotionBench-v1` 的 `MotionBenchGatePolicy` 与 `compare_scorecard_to_baseline`：
1. **5 大支柱综合得分 (`composite_score ∈ [0, 100]`)**：
   - **P1 · `3D Geometry` (30%)**：`sim3_chamfer_mm`、`accuracy_p2s_mm`、`completeness_p2s_mm`、`hd95_bbox_pct`、`f_score_1pct`、`normal_consistency_cos`、`volumetric_iou_3d`；
   - **P2 · `Multi-View Fidelity` (20%)**：`novel_silhouette_iou`、`novel_depth_l1_norm`、`novel_normal_err_deg`、`novel_ssim`、`cross_renderer_iou`；
   - **P3 · `Topology & Mesh Health` (20%)**：`is_manifold`、`is_watertight`/`open_boundary_preserved`、`self_intersecting_ratio`、`floating_island_ratio`、`sliver_face_ratio`、`surface_roughness_var`、`quad_score_composite`；
   - **P4 · `Anatomy & Detail` (15%)**：`roi_head_hand_foot_chamfer_mm`、`bilateral_symmetry_err_mm`、`limb_proportion_err_pct`、`whitebox_coarseness_pass`（非人体模型按高频曲率与细节保真权重重归一化）；
   - **P5 · `Visual-JEV & Readiness` (15%)**：`jev_cleanliness_score`（无 vLLM 时按可用子项重归一）、`glb_export_contract_pass`、`acmr_vcache`。
2. **双层回归门禁 (`ReconBenchGatePolicy`)**：
   - **Hard Gate（绝对底线）**：按资产 Tier 分级设置阈值（例如 `Tier A` 要求 `sim3_chamfer_mm <= 8.0`、`novel_silhouette_iou >= 0.90`；`Tier E` 人体要求 `whitebox_coarseness_pass == 1.0`、`roi_head_hand_foot_chamfer_mm <= 22.0`；经 `MeshOpt-Pipe` 后处理配方强制 `non_manifold_edges == 0`、`floating_island_ratio <= 0.005`）；
   - **Baseline Delta Gate（防静默退化）**：与 `benchmarks/recon_bench/baseline_v1.json` 逐指标比对，任何追踪指标劣化超过容差 `delta_tolerance`（如 `sim3_chamfer_mm` 恶化 `> +1.5 mm`、`f_score_1pct` 下降 `> 0.02`、`composite_score` 下降 `> 2.0`）立即返回 **`ExitCode = 40` (`QualityGateError`)**。

---

## §8 四档运行模式、5-Tier DAG 与调度集成

### 8.1 四档执行矩阵（100% 对齐 `MotionBench-v1`）

| 档位 (`--mode`) | 触发频次与节点 | 覆盖规模 | 典型执行命令 | 耗时预算 | 退出码契约 |
|---|---|---|---|---|---|
| **`fast`** | 每个 PR（`ubuntu24` / 本地冒烟） | 4 个核心模型（`R01, R02, R04, R15`）× `replay` & `visual_hull_sdf` × 经典后处理消融 | `just recon-bench-fast` | **`< 30s` CPU** | `0` / `40` |
| **`cpu-replay`** | 每日 `02:30 CST`（`ubuntu24`） | 全量 24 模型 × 回放模型集 × 全套 `@aether//geo` 经典后处理消融 + HTML/Traceboard | `just recon-bench-replay --output-dir out/daily_cpu` | `< 4 min` CPU | `0` / `20` / `40` / `60` |
| **`gpu-nightly`** | 每日 `03:30 CST`（Colab T4/L4） | 6 个跨层代表模型（每 Tier 1 例，含 2 例人体 `R15, R17`）× 2 个主力商用模型（`triposg`, `trellis2`）× `raw` vs `post_meshopt_game` | `python3 scripts/run_recon_bench_nightly_gpu.py --suite nightly-6 --renderer fulgur --json` | `< 18 min` GPU | `0` / `20` / `30` / `40` / `60` |
| **`gpu-weekly-all`** | 每周日 `05:00 CST`（Colab L4/A100） | 全量 24 模型 × 全模型族 × 6 组消融配方 + 可选 `QuadJevCritic` + `fulgur/caelum` 双渲染对比 | `python3 scripts/run_recon_bench_nightly_gpu.py --suite weekly-all --renderer fulgur --json` | `< 90 min` GPU | `0` / `20` / `30` / `40` / `60` |

> **Colab 安全与成本铁律**：`run_recon_bench_nightly_gpu.py` 复用 `run_motion_bench_nightly_gpu.py` 的全部安全护栏——`--skip-if-unchanged` 防空转、`VRAMBudgetManager` 单卡 LRU 槽位轮换、`--max-wall-minutes` 硬超时、以及 `try ... finally` 强制删除 `/content/.rclone_drive.conf`、执行 `colab --auth=adc stop -s <session>` 并输出 `usage`。

### 8.2 `synapse` 5-Tier Import DAG 严格合规

所有新增模块严格遵循 [tools/import_dag_guard.py](../tools/import_dag_guard.py) 的无环分层拓扑（无需新增顶级包）：
- **Tier 1 (`metrics`)**：`python/synapse/metrics/recon_fidelity.py`（仅依赖 `errors`、`bridge`、`metrics/{roundtrip,profiles,image_quality,perceptual}`）；
- **Tier 2 (`inspect` / `recon`)**：
  - `python/synapse/inspect/mesh_align_3d.py`（`Sim(3)`/`SE(3)` 配准，依赖 `inspect/align`、`metrics/roundtrip`、`bridge`）；
  - `python/synapse/recon/preprocess.py`（前处理注册表）；
  - `python/synapse/recon/bench_adapters.py`（统一模型适配器与 `visual_hull_sdf` CPU 几何基线）；
  - `python/synapse/recon/postprocess_pipeline.py`（后处理注册表与 `ReconPipelineRecipe` 消融编排）；
- **Tier 3 (`bench`)**：
  - `python/synapse/bench/recon_bench.py`（清单、门禁、评分卡、基线对比）；
  - `python/synapse/bench/recon_report.py`（HTML 仪表盘 + Traceboard `.tbevt` 导出）；
- **Tier 4 (`cli` / `pipeline`)**：
  - `synapse bench recon` 子命令（`cli/_bench.py`）；
  - `JobBundleWorker` `recon_bench_eval` 无状态 Stage（`pipeline/stages/`）；
  - `scripts/{fetch_recon_bench_assets,build_recon_bench_dataset,run_recon_bench,run_recon_bench_nightly_gpu}.py`。

---


