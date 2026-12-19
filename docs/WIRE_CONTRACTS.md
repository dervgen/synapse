---
type: Standard
title: "Synapse Wire Contracts & Interop Specifications (SSOT)"
description: "本文件为 Synapse 与上游渲染引擎（`fulgur`, `caelum-core`）、下游调度农场（`render-farm`）及基础库（`@aether`）交互的跨语言唯一事实源（Canonical Wire SSOT）。"
tags: [synapse, wire_contract, fgpp]
status: active
last_revised: 2026-12-19
stale_after: 2027-11-19T00:00:00Z
---
# Synapse Wire Contracts & Interop Specifications (SSOT)

> 本文件为 Synapse 与上游渲染引擎（`fulgur`, `caelum-core`）、下游调度农场（`render-farm`）及基础库（`@aether`）交互的**跨语言唯一事实源（Canonical Wire SSOT）**。
>
> **对齐版本**：FGPP v1.0 — `@aether//fgpp`（`aether/fgpp/include/aether/fgpp/fgpp_types.h`）

---

## 1. FGPP v1.0 15-通道 OpenEXR 线格式规约

FGPP（Feature Guidance Package Protocol）是 3D CG 渲染引擎导出供神经视频生成适配器消费的标准中间载体。

### 1.1 标量通道表与内存排布（34 字节/像素）

| ASCII 排序通道名 | 物理语义 | 数据类型 | 像素范围 / 单位 | 内存字节 | 默认填充 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `BaseColor.B` | 漫反射/表面基色蓝分量 | `HALF` (float16) | $[0.0, 1.0]$ | 2 B | 0.0 |
| `BaseColor.G` | 漫反射/表面基色绿分量 | `HALF` (float16) | $[0.0, 1.0]$ | 2 B | 0.0 |
| `BaseColor.R` | 漫反射/表面基色红分量 | `HALF` (float16) | $[0.0, 1.0]$ | 2 B | 0.0 |
| `CameraLinearDepth.Z` | 相机空间正向米制线性深度 | `FLOAT` (float32) | $(0.0, z_{\text{far}}]$（米） | 4 B | $+\infty$ |
| `Cryptomatte.ID` | 实例分割多实体唯一哈希 ID | `UINT32` | $[0, 2^{32}-1]$ | 4 B | 0 |
| `DirectRadiance.B` | 未色调映射直接光蓝分量 | `HALF` (float16) | $[0.0, 65504.0]$ | 2 B | 0.0 |
| `DirectRadiance.G` | 未色调映射直接光绿分量 | `HALF` (float16) | $[0.0, 65504.0]$ | 2 B | 0.0 |
| `DirectRadiance.R` | 未色调映射直接光红分量 | `HALF` (float16) | $[0.0, 65504.0]$ | 2 B | 0.0 |
| `MotionVector.X` | 屏幕空间光流/运动增量 X | `HALF` (float16) | $[-W, +W]$（像素） | 2 B | 0.0 |
| `MotionVector.Y` | 屏幕空间光流/运动增量 Y | `HALF` (float16) | $[-H, +H]$（像素） | 2 B | 0.0 |
| `RoughnessMetallic.G` | 金属度 (Metallic) | `HALF` (float16) | $[0.0, 1.0]$ | 2 B | 0.0 |
| `RoughnessMetallic.R` | 表面微平面粗糙度 (Roughness) | `HALF` (float16) | $[0.04, 1.0]$ | 2 B | 0.5 |
| `WorldNormal.X` | 世界空间单位法线 X 分量 | `HALF` (float16) | $[-1.0, 1.0]$ | 2 B | 0.0 |
| `WorldNormal.Y` | 世界空间单位法线 Y 分量 | `HALF` (float16) | $[-1.0, 1.0]$ | 2 B | 0.0 |
| `WorldNormal.Z` | 世界空间单位法线 Z 分量 | `HALF` (float16) | $[-1.0, 1.0]$ | 2 B | 1.0 |

> **合计**：13×HALF (26 B) + 1×FLOAT (4 B) + 1×UINT32 (4 B) = **15 通道 / 34 B/px**

> **关键铁律**：
> 1. `Cryptomatte.ID` 必须以无符号 32 位整型存储，**严禁使用任何有损插值或双线性滤波**。
> 2. `WorldNormal.XYZ` 必须满足归一化条件：$\|\mathbf{N}\|_2 = 1.0 \pm 10^{-3}$。
> 3. `CameraLinearDepth.Z` 必须为物理米制正值，背景天球填充为 $+\infty$ 或 `z_far`。

### 1.2 相机矩阵约定与元数据契约 (`metadata.json`)

相机矩阵在 `metadata.json` 中统一使用**列主序 16 浮点数组（Column-Major Flat Array）**，包含：
- `projection_matrix`: $4 \times 4$ 投影矩阵（OpenGL 约定 NDC $Z \in [-1, 1]$ 或 Vulkan 约定 $Z \in [0, 1]$）。
- `view_matrix`: $4 \times 4$ 视图外参矩阵。
- 偏心主点恢复关系：
  $$\begin{aligned}
  c_x &= \frac{1.0 - p_{02}}{2} \cdot W \\
  c_y &= \frac{1.0 + p_{12}}{2} \cdot H
  \end{aligned}$$
- 旋转子矩阵 $\mathbf{R} \in \mathrm{SO}(3)$ 必须满足：$\det(\mathbf{R}) = 1.0 \pm 10^{-4}$，且 $\mathbf{R}^T \mathbf{R} = \mathbf{I}$。

---

## 2. RFC 0039 自洽任务包（JobBundle）契约

### 2.1 任务包目录拓扑与文件清单

```text
<job_dir>/
  ├── bundle_manifest.json    # RFC 0039 阶段编排与硬件预算声明 (synapse.job_bundle.v1.0)
  ├── fgpp/                   # 输入多通道 FGPP 序列
  │   ├── frame_000000.exr
  │   ├── frame_000001.exr
  │   └── metadata.json
  ├── checkpoints/            # LoRA 适配器权重与 Manifest
  │   ├── lora_manifest.json
  │   └── weights.safetensors
  └── output/                 # 单次运行产物与评测日志
      ├── generated.mp4
      └── report.json
```

> 全仓 JSON Schema 契约统一收口于 `schemas/`（共 8 份：`fgpp.v1.0`、`bundle.v1.0`、`job_bundle.v1.0`、`inspection.v2.1.0`、`lora.v1.0`、`refine_session.v1.0`、`style_profile.v2.1.0`、`asset_recon_spec.v1`）。

### 2.2 统一确定性退出状态码

| 状态码 | 常量名 | 触发语义 | Agent 修复指引 |
| :---: | :--- | :--- | :--- |
| `0` | `OK` | 阶段顺利完成并产出有效非退化张量 | 无需干预 |
| `10` | `CONTRACT_ERROR` | 命令行参数格式错误、SPDX 商业合规违规或 Schema 契约校验失败 | 检查输入 JSON 格式并依据错误定位修正 |
| `20` | `RESOURCE_MISSING` | 输入场景、网格、FGPP EXR 丢失或 SHA256 不匹配 | 检查资产挂载路径并执行前置资产同步 |
| `30` | `BACKEND_UNAVAILABLE` | GPU 显存不足（OOM）、驱动不可达或缺少深度学习框架 | 降级分辨率/批量大小或切换至 CPU 验证模式 |
| `40` | `CIRCUIT_BREAKER` | HITL 15 分钟熔断或质量门禁不达标（如 PSNR/SSIM 不足或人体结构崩溃） | 调优引导权重或触发人工 HITL 精修工作流 |
| `42` | `ANTI_DISTILLATION_VIOLATION` | 防蒸馏红线触发（NB3 传入 `training_allowed=True` 或侧车 `.meta.json` 含 `training_allowed=False` / `gemini-nano-banana-3`） | 保持 `training_allowed=False` 并严禁将闭源 API 产物纳入 4 大训练/蒸馏入库管线 |
| `43` | `UNANCHORED_MOVING_CAMERA_EDIT` | 多帧运动镜头请求无 3D 逆投射的逐帧 2D `hard_mask_recomposite_2d` 修图，或运动镜头 `camera_reproject_decal_3d`/`uv_bake_patch_3d` 缺失 `camera_view_proj` | 改用 `camera_reproject_decal_3d` 或 `uv_bake_patch_3d` 并提供显式 16 浮点列主序 `camera_view_proj` 矩阵 |
| `50` | `NOT_IMPLEMENTED` | 请求的特性、算子或阶段尚未实现（严禁假冒 0 退出） | 审查待实现桩函数或确认环境依赖 |
| `60` | `REWARD_HACKING` | Reward HackingDetector 检出 Goodhart/NaN/退化或连续违例熔断 | 启用 Rule R5 增权 L0+L2，检查奖励曲线与 KL |
| `61` | `EMPTY_ADVANTAGE_GROUP` | Flow-GRPO Rollout 组全空或全零方差退化组无法更新 | 扩大采样多样度、`group_size` 或检查硬门禁 |
| `62` | `PHYSICS_SOLVER_FAILURE` | 物理仿真器（ZMP / MuJoCo）发散、NaN 或求解超限 | 缩小仿真步长 `dt` 或检查骨骼初始姿态穿模 |

---

## 3. ACEScg 线性色彩主链与 C1 二次双射软肩（Quadratic Soft-Knee）

### 3.1 色彩空间拓扑

全系统图像与色彩运算严格在 **ACEScg (AP1 Linear)** 色彩空间内进行，严禁混入 sRGB Gamma 压缩空间进行线性代数或卷积运算：
$$\text{sRGB Input} \xrightarrow{\text{sRGB-to-ACEScg}} \text{ACEScg Linear (Work Space)} \xrightarrow{\text{ACEScg-to-sRGB}} \text{sRGB Output}$$

### 3.2 C1 二次双射软肩压缩算子 $T(y)$（实现 SSOT：`synapse.style.aces_color`）

取代旧有饱和度衰减严重的 `tanh` 算子，采用解析严格可逆的 C1 二次双射软肩压缩（默认拐点 $t_{\text{knee}} = 0.8$，压缩强度 $a = 1.0$）：
$$T(y) = \begin{cases}
y, & y \le t_{\text{knee}} \\
t_{\text{knee}} + \frac{2v}{1 + \sqrt{1 + 4 a v}}, & v = y - t_{\text{knee}} > 0
\end{cases}$$
精确解析逆映射 $T^{-1}(x)$（用于还原线性亮度）：
$$T^{-1}(x) = \begin{cases}
x, & x \le t_{\text{knee}} \\
t_{\text{knee}} + u + a u^2, & u = x - t_{\text{knee}} > 0
\end{cases}$$
该算子确保全正域严格单调递增、在拐点处 $C^1$ 连续（$T'(t_{\text{knee}}) = 1$）、无高光截断且可精确无损逆推还原线性辐射亮度。

### 3.3 StyleProfile v2.1.0 (`StyleDescriptor`) 字段规约

`synapse.style.descriptor.StyleDescriptor`（对应 `schemas/style_profile.v2.1.0.schema.json`）定义以下跨引擎光学与风格描述字段：

| 字段名 | 类型 | 默认值 / 范围 | 语义说明 |
| :--- | :--- | :--- | :--- |
| `schema_version` | `str` | `"2.1.0"` | Wire 协议语义版本号（与 `@aether//style` `kCurrentSchemaVersion` 对齐） |
| `working_colorspace` | `str` | `"ACEScg"` | 工作色彩空间标识（必须为 `ACEScg`） |
| `color_temp_kelvin` | `float` | `6500.0` (`[1000, 40000]`) | 相关色温（开尔文） |
| `tint` | `float` | `0.0` (`[-1.0, 1.0]`) | 绿-品红偏色补偿 |
| `exposure_ev` | `float` | `0.0` (`[-10.0, 10.0]`) | 曝光补偿（EV 档位） |
| `contrast` | `float` | `1.0` (`[0.0, 2.0]`) | 线性对比度倍率 |
| `saturation` | `float` | `1.0` (`[0.0, 2.0]`) | 色度饱和度倍率 |
| `key_light_dir_world` | `list[float]` (3) | `[0.0, 1.0, 0.0]` | 世界空间主光单位方向向量 |
| `key_light_rgb` | `list[float]` (3) | `[1.0, 1.0, 1.0]` | 主光线性 RGB 辐射色 |
| `ambient_ratio` | `float` | `0.2` (`[0.0, 1.0]`) | 环境光与主光能量比 |
| `grain_sigma` | `float` | `0.0` (`>= 0.0`) | 胶片颗粒噪声标准差 |
| `vignette_strength` | `float` | `0.0` (`[0.0, 1.0]`) | 镜头暗角强度 |
| `tone_curve_lut_1d` | `list[float] \| None` | `None` | 可选 1D 色调映射 LUT |

---

## 4. 共享内存（SHM）与 Seqlock 无锁协议

> **归档说明 (`PR-M96-01`)**：独立桌面端检查器 `tools/data-inspector/` 已正式退役归档（详见 [RETIREMENT-DATA-INSPECTOR.md](archive/RETIREMENT-DATA-INSPECTOR.md)），本节仅作为历史 SHM 三缓冲 Seqlock 协议参考保留；现行交互式 3D 视口由 `grand-studio`（已依 RFC 0152 整合原 `asset-forge`）承载，离线检查由零 CDN 自包含 HTML 仪表盘（`synapse view`）承载。

### 4.1 SHM 结构体对齐（64 字节三缓冲头 `InspectorShmHeader`）

```text
Offset 0x00: uint32_t              magic         (0x494E5350 = "INSP")
Offset 0x04: uint32_t              version       (协议版本 = 1)
Offset 0x08: uint32_t              width         (帧宽度，1..8192)
Offset 0x0C: uint32_t              height        (帧高度，1..8192)
Offset 0x10: atomic<uint32_t>      writeIdx      (最新已完成帧缓冲区索引 0..2)
Offset 0x14: uint32_t              bufferCount   (环形缓冲区数量 = 3)
Offset 0x18: atomic<uint64_t>      frameReady    (Seqlock 序号：偶数=就绪，奇数=写中)
Offset 0x20: atomic<float>         fps           (当前渲染帧率)
Offset 0x24: atomic<float>         deltaTime     (上一帧耗时，秒)
Offset 0x28: atomic<uint8_t>       debugView     (当前调试视图模式)
Offset 0x29: uint8_t[3]            _pad0         (对齐填充)
Offset 0x2C: atomic<uint32_t>      generation    (Resize 世代计数，resizeViewport 时单调递增)
Offset 0x30: uint8_t[16]           reserved      (填充至 64 字节)
Offset 0x40: uint8_t[3 * W * H * 4] pixel_data   (3 块 RGBA8 环形帧缓冲区，每块 = W * H * 4)
```

### 4.2 读者无锁校验伪代码

```cpp
uint64_t seq1, seq2;
uint32_t idx;
do {
    seq1 = shm->frameReady.load(std::memory_order_acquire);
    while (seq1 & 1u) { // 正在写入中，短暂让出 CPU
        std::this_thread::yield();
        seq1 = shm->frameReady.load(std::memory_order_acquire);
    }
    idx = shm->writeIdx.load(std::memory_order_acquire) % shm->bufferCount;
    std::memcpy(local_buffer, pixel_base + idx * frame_size, frame_size);
    seq2 = shm->frameReady.load(std::memory_order_acquire);
} while (seq1 != seq2);
```

---

## 5. RFC 0146 `SceneLayerNb3Bridge` 与 `.meta.json` 防蒸馏侧车契约 (`v8.3.1`)

### 5.1 3D 场景层 ↔ Nano Banana 3 双向桥接 (`python/synapse/adapters/scene_layer_nb3_bridge.py`)

`SceneLayerNb3Bridge`（协同内部图像核 `python/synapse/adapters/_nb3_image_ops.py`）承载云端 HTTP 平面（`execution_plane = "cloud_http"`, `gpu_slots_allocated = 0`）的无状态双向 3D 场景层桥接：

- **4 种编辑模式 (`EditMode`)**：
  - 正向 3D 层局部编辑：`hard_mask_recomposite_2d`、`camera_reproject_decal_3d`（输出 `ProjectiveDecalLayerIR` JSON）、`uv_bake_patch_3d`（输出 UV 补丁贴花 IR）；
  - 逆向 2D 概念图分层：`multiplane_2_5d_blocking`（针孔相机校准 `2.5D` 由远及近多平面遮罩卡清单 + 可插拔 `settler_fn` 前景 3D 提升钩子）。
- **像素保真与几何输入硬契约**：
  - **掩膜二值化阈值**：精确 3D Cryptomatte 掩膜严格采用 `mask_u8[..., 0] > 127`（`NB3_HARD_MASK_THRESHOLD = 127`）；
  - **对称 EXIF 归一化**：目标 RGBA 与 Cryptomatte 掩膜分别经 `load_exif_normalized_rgba` / `load_exif_normalized_mask` 对称解析 PNG `eXIf` Orientation (`1..8`)，损坏 EXIF 触发 Fail-Closed `ExitCode 10`；
  - **Lanczos-3 4K/8K 重采样与标准宽高比量化**：输入超 2K 或 4K/8K 超分回锁均经 `resize_rgba_lanczos`（掩膜经 `resize_mask_nearest`）与 `quantize_nb3_aspect_ratio` 量化至 10 档 NB3 标准宽高比（`1:1`、`16:9`、`9:16`、`4:3`、`3:4`、`3:2`、`2:3`、`5:4`、`4:5`、`21:9`）；
  - **零未遮罩像素漂移硬锁 (`NEG-241-08`)**：落盘前经 `np.where(mask > 127, edited, orig)` 与 `verify_unmasked_zero_drift` 校验 `max_abs_diff == 0` 且 `unmasked_drift_delta_e00 == 0.0`；
  - **运动镜头 3D 锚定门禁 (`NEG-241-07b` / `ExitCode 43`)**：`frame_count > 1 and camera_is_moving` 拒绝 `hard_mask_recomposite_2d`；且 `camera_is_moving` 下调用 `camera_reproject_decal_3d` 或 `uv_bake_patch_3d` 若缺失有效 16 浮点列主序 `camera_view_proj` 同样触发 `ExitCode 43`。
- **强制 `.meta.json` 防蒸馏侧车**：每次输出 PNG 均同步写出 `<artifact>.meta.json`，锁定 `source_provider = "gemini-nano-banana-3"`、`training_allowed = false`、`gpu_slots_allocated = 0`、`artifact_sha256` 与 `anti_distillation_rule = "NEG-241-07a/NEG-EV03/NEG-BP03"`；请求传入 `training_allowed=True` 无条件触发 `ExitCode 42`。

### 5.2 四管线 `.meta.json` 防蒸馏侧车硬锁 (`synapse.models.spdx` · `v8.3.1`)

`python/synapse/models/spdx.py` 提供同级 `.meta.json` 自动发现与机械拒收 API（`discover_sidecar_meta_paths`、`assert_sidecar_training_allowed`、`assert_asset_sidecar_training_allowed`、`assert_anti_distillation_policy`、`assert_commercial_training_license`），并在 `v8.3.1` 全量接入 4 条训练/入库管线（检出 `training_allowed=false` 或 `gemini-nano-banana-3` 即 Fail-Closed 退 `ExitCode 42`）：

| 训练 / 语料入库管线 | 模块路径 | 防蒸馏侧车校验接线 |
| :--- | :--- | :--- |
| **外部 3D 语料入库** | `python/synapse/training/dataset_ingestion.py` | 校验样本清单与同级 `.meta.json` 侧车（`ExitCode 42`） |
| **Visual-JEV 缺陷样本工厂** | `python/synapse/training/jev_defect_factory.py` | 样本资产路径自动发现 `.meta.json` 并阻断闭源 API 产物（`ExitCode 42`） |
| **Quad 语料入库器** | `python/synapse/training/quad_corpus_ingestor.py` | 语料条目及资产同级 `.meta.json` 强制过 `spdx` 防蒸馏守卫（`ExitCode 42`） |
| **QuadForge 训练轨道** | `python/synapse/training/quadforge_tracks.py` | 轨道输入样本/资产自动扫描同级 `.meta.json` 侧车并拒绝入训（`ExitCode 42`） |

---

## 6. `v9.1` 增量契约（RFC 0155 服务合同、`.flst` v1 地形、10 份 JSON Schema 与有界软肩）

### 6.1 RFC 0155 `dervgen.synapse_service.v1` HTTP 契约

- `POST /v1/synapse/jobs`：仅接受已注册同步执行器（蓝图编译/验证、适配器分发）；未实装异步 `kind` 诚实返回 HTTP `501`（`exit_code=50`），禁止永久 `"queued"` 内存假收据。
- `POST /v1/reverse/extract`：对缺失 `inline_corpus_text` 且无法安全拉取的 `corpus_uri` 返回 HTTP `501`（`exit_code=50`）；路径参数一律受 `cas_dir` 沙箱锚定（逃逸返 `400`/`exit_code=10`，缺失合法清单返 `404`/`exit_code=20`）。
- 启用 `--service <svc>` 单服务隔离时，所有非归属路由（`/v1/synapse/*`、`/v1/reverse/*`、`/v1/clip/*`、`/v1/dinov2/*`）Fail-Closed 拒绝。

### 6.2 `.flst` v1 地形二进制规范与 `synapse.terrain_ir.v1`

- 魔数 `b"FLST"`、版本号 `1`、共享 `(N+1) x (N+1)` Halo 瓦片切片（高度层 `TERRAIN_PAGE_LAYER_HEIGHT = 0`，Splat 层 `TERRAIN_PAGE_LAYER_SPLAT = 1`）。
- `TerrainIR` JSON 强制携带 `"schema_version": "synapse.terrain_ir.v1"` 与 `"generator_backend": "procedural_fbm_baseline"`（诚实标注程序化 FBM 基线）。

### 6.3 全部 10 份权威 JSON Schema (`schemas/*.schema.json`)

| Schema 文件名 | `schema_version` / 协议标识 | 核心职责 |
| :--- | :--- | :--- |
| `asset_recon_spec.v1.schema.json` | `dervgen.asset_recon_spec.v1` | 多品类 3D 重建请求契约 |
| `bundle.v1.0.schema.json` | `synapse.bundle.v1.0` | 数据包 Bundle 清单 |
| `fgpp.v1.0.schema.json` | `fgpp.v1.0` | 15 通道 EXR 线格式 |
| `inspection.v2.1.0.schema.json` | `2.1.0` | 3D 资产质检报告 |
| `job_bundle.v1.0.schema.json` | `synapse.job_bundle.v1.0` | 43 阶段无状态作业清单 |
| `lora.v1.0.schema.json` | `synapse.lora.v1.0` | LoRA 适配器 Manifest |
| `refine_session.v1.0.schema.json` | `synapse.refine_session.v1.0` | 局部解剖精修会话 |
| `reverse_outline.v1.schema.json` | `synapse.reverse_outline.v1` | RFC 0104 反向大纲提取包 (`reverse_outline.v1`) |
| `style_profile.v2.1.0.schema.json` | `2.1.0` | `StyleDescriptor`（对齐 `@aether//style`） |
| `terrain_ir.v1.schema.json` | `synapse.terrain_ir.v1` | 确定性 `TerrainIR` / `.flst` 地形清单 (`terrain_ir.v1`) |

### 6.4 ACEScg 软肩双实现对照（主推有界有理双射）

- **主推（`PLAN-0239` / `R239-F08`）**：`soft_knee_bounded_forward_tonemap` / `soft_knee_bounded_inverse_tonemap`（严格 $[0, 1)$ 有界 $C^1$ 有理双射 $T_{\text{bounded}}(y) = 1 - \frac{(1 - t_{\text{knee}})^2}{(1 - t_{\text{knee}}) + (y - t_{\text{knee}})}$）；
- **历史兼容（`synapse.video_legacy`）**：原无界二次软肩仅保留用于历史视频适配器数值兼容，新 3D 管线一律使用有界有理双射版本。
