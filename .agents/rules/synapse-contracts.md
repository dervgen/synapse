---
trigger: glob
globs: "python/**/*.py"
description: "Synapse RFC 0146 NB3 3D scene-layer bridge anti-distillation rules and CLI deterministic exit-code contracts."
---

# Synapse NB3 桥接与 CLI 退出码契约

## 1. RFC 0146 NB3 3D 场景层桥接与防蒸馏红线 (`NEG-241-07a` / `07b` / `08`)
- `python/synapse/adapters/scene_layer_nb3_bridge.py`（`SceneLayerNb3Bridge`）执行 3D 场景层 ↔ Nano Banana 3 双向桥接（`camera_reproject_decal_3d` / `uv_bake_patch_3d` / `hard_mask_recomposite_2d` / `multiplane_2_5d_blocking`）：
  - 强制 `> 127` 掩膜阈值、对称 EXIF 归一化、Lanczos-3 4K/8K 重采样与 NB3 标准宽高比量化；
  - 未遮罩像素严格锁定 `max_abs_diff == 0` / `ΔE00 == 0.0`；
  - 运动镜头请求无 3D 逆投射的逐帧 2D 重合成，或 `camera_reproject_decal_3d` / `uv_bake_patch_3d` 缺失有效 16 浮点 `camera_view_proj` 矩阵时，必须拒绝并退出 **`43`**；
  - 强制写出 `.meta.json` 防蒸馏侧车，全部 4 条训练入库管线（`dataset_ingestion.py`、`jev_defect_factory.py`、`quad_corpus_ingestor.py`、`quadforge_tracks.py`）经 `synapse.models.spdx` 自动发现同级 `.meta.json` 侧车并机械拒收（退出 **`42`**）。

## 2. CLI-First 与确定性退出码契约
所有子命令必须支持 `--json` 纯 JSON stdout（严禁混入非结构化日志），报错 JSON 须含 `"agent_fix_hint"`：

| 退出码 | 语义 |
|---:|---|
| `0` | 执行成功 |
| `10` | 参数或 FGPP / `StyleProfile` 契约校验失败 |
| `20` | 输入场景、资产或 EXR 文件缺失 / SHA-256 不匹配 |
| `30` | GPU 显存不足或下游推理后端不可达 |
| `40` | 触发 HITL 15 分钟超时工程熔断或质量门禁未达标 |
| `42` | `ANTI_DISTILLATION_VIOLATION`（NB3 `training_allowed=True` 或侧车阻断） |
| `43` | `UNANCHORED_MOVING_CAMERA_EDIT`（运动镜头缺 `camera_view_proj` 或违规 2D 重合成） |
| `50` | 命令或 Stage 尚未实现（禁未实现桩返回 `0`） |
| `60` | `RewardHackingDetector` 检出 Goodhart/NaN/崩溃或连续违例熔断 |
| `61` | `Flow-GRPO` Rollout 组全空或全零方差退化无法更新 |
| `62` | 物理仿真求解器（Y-Up ZMP / MuJoCo）发散或步长超限 |
