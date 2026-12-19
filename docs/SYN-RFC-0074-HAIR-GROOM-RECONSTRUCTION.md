---
type: RFC
rfc_status: Implementing
rfc_id: "SYN-RFC-0074"
title: "SYN-RFC-0074: 面向影视级发丝曲线与实时发片的毛发 3D 重建与评测规范 (HairGroomPack-v1)"
description: "作为「公共骨架 + 品类特化插件」架构的毛发专项插件规范，定义 2D 结构张量发丝方向图提取、发丝曲线束 (StrandCurveBundle / Alembic) 与实时发片 (Hair Cards) 双轨产出、头皮根部吸附与头骨/帽冠 SDF 避让配准、G-HR-01..05 五项一票否决硬门禁及 L1 确定性自愈算子。"
tags: [synapse, rfc, hair_groom, strand_curves, hair_cards, domain_pack, 3d_reconstruction, openpbr, marschner]
status: active
created_date: "2026-12-07"
last_revised: "2026-12-07"
stale_after: "2028-12-07T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, foundary, asset-vault]
---
# SYN-RFC-0074: 面向影视级发丝曲线与实时发片的毛发 3D 重建与评测规范 (`HairGroomPack-v1`)

- **RFC 编号**：`SYN-RFC-0074`（仓内设计规范，挂载于 [DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md](DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md) 公共骨架）
- **状态**：`Implementing (v1.0 — Core Pack、G-HR-01..05 门禁、L1 自愈与 HairBench 8 例基准已落地)`
- **关联规范**：[SYN-RFC-0071](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) · [SYN-RFC-0072](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [SYN-RFC-0073](SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md)
- **落地代码**：[hair_groom.py](../python/synapse/recon/domains/hair_groom.py) · [geometry_ops.py](../python/synapse/recon/domains/geometry_ops.py) · [hair_suite_v1.json](../benchmarks/recon_bench/domains/hair_suite_v1.json)

---

## §1 背景与非水密建模原则

真实毛发由 `50k–150k` 根亚毫米级纤维组成。将其强行塞入通用水密网格重建（SDF / O-Voxel / Poisson）必然导致“实心塑料头盔/粘土块”塌陷。本规范强制规定：

1. **禁止水密实体表达**：`HairGroomPack.validate_spec()` 在 Stage 0 拒绝 `watertight_mesh`，仅接受 `strand_curves`（影视级 3D 曲线束，导出 Alembic `.abc`）与 `hair_cards`（实时引擎分层发片 `.glb` + Flow/Alpha 贴图）。
2. **头皮配准共享**：复用 [SYN-RFC-0072](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) 的 FLAME/标准头模代理作为 `scalp` 与 `head` 碰撞参考，并兼容 `aether::wearables::HatCrownSuppressionSDF` 帽冠压抑边界。

---

## §2 六阶段毛发专属执行流

1. **S0 契约校验**：校验 `representation in ("strand_curves", "hair_cards")` 与 `min_guide_strands >= 4`（非法退出 `10`）。
2. **S1 2D 方向场前处理**：通过 `extract_hair_orientation_map()` 计算每视角 2D 结构张量切线方向图 `(H, W, 2)` 与相干置信度图。
3. **S2–S3 曲线重建与 Marschner 光学注入**：路由至发丝曲线重建后端（如 `HairStep` / `NeuralHaircut` / `Perm` / `GaussianHaircut` 适配器），并注入 Marschner OpenPBR 参数（`melanin`、`melanin_redness`、`ior=1.55`、`roughness_longitudinal`、`roughness_azimuthal`）。
4. **S4 配准与发片烘焙**：若目标为 `hair_cards`，通过 `bake_strands_to_hair_cards()` 将 3D 曲线簇确定性烘焙为根粗梢细的丝带发片网格。
5. **S5 五大硬门禁 (`G-HR-01 ~ G-HR-05`)**：

| 门禁 ID | 检查项 | 硬阈值（一票否决） |
|---|---|---|
| `G-HR-01` | 发根头皮附着率 | 发根距头皮代理 `<= 1.0 mm` 占比 `>= 98%` |
| `G-HR-02` | 头骨 / 面部 / 帽冠穿模率 | 穿入代理内部采样点占比 `<= 0.5%` |
| `G-HR-03` | 3D 方向场一致度 | 切线方向余弦相似度 `>= 0.85` |
| `G-HR-04` | 发丝分布与防块状/防飞丝校验 | 平均发长 `>= 15 mm`、超长异常飞丝 `<= 2%`、根部空间分布有效 |
| `G-HR-05` | Marschner 光学参数合法性 | `ior in [1.45, 1.65]` 且 `melanin in [0, 1]` |

6. **Tier-0 L1 自动修复算子**：
   - `snap_roots_to_scalp`：将漂移发根吸附回最近头皮点，并沿发丝平滑衰减位移；
   - `push_strands_outside_head_sdf`：沿头骨与帽冠 SDF 外法线将穿模采样点外推至安全净空（`2 mm`）；
   - `smooth_and_clip_flyaway_strands`：截断超长孤立飞丝并执行 3 轮锁根拉普拉斯平滑；
   - `inject_marschner_hair_pbr`：补齐物理合规的 Marschner 光学预设。
