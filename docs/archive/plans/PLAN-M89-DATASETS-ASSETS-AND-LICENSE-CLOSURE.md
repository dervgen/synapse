---
type: Implementation
title: "PLAN-M89: 多模态数据集建设、三级算存分离与许可证合规止血实施子计划 (PR-M89-01 ~ PR-M89-06)"
description: "承接 PLAN-M88-M91 v2.0 与 PR #414 评审决议，将 M89 拆解为 Waves W71–W72 共 6 张原子 PR（PR-M89-01 ~ PR-M89-06）：优先止血全仓许可证错标与 SHA-256 冲突，修复 FGPP Track B Beauty GT 与 97f 错位，打通 AssetRegistry 10 外部资产镜像，建设 ReconBench/Domain/FaceTexBench/MotionBench 与训练/质检/OmniMorph 最小实样包。"
tags: [synapse, plan, dataset, benchmark, assets, license, fgpp, recon_bench, face_tex_bench, motion_bench, m89]
status: completed
created_date: "2026-12-09"
last_revised: "2026-12-09"
stale_after: 2027-06-09T00:00:00Z
related_repos: [synapse, fulgur, caelum-core, all-overview]
sources:
  - resource: "plan-pipeline-eval-and-dataset-closure.md"
    title: "PLAN-M88-M91 Master Umbrella Plan (v2.0)"
  - resource: "REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md"
    title: "PR #414 深度源码复核与架构改善报告"
---
# PLAN-M89: 多模态数据集建设、三级算存分离与许可证合规止血实施子计划

- **所属总计划**: [PLAN-M88-M91 (v2.0)](../../plan-pipeline-eval-and-dataset-closure.md) · **评审依据**: [REVIEW-PR414](../../REVIEW-PR414-PIPELINE-EVAL-DATASET-CLOSURE.md)
- **执行波次**: **Wave W71 (`PR-M89-01 ~ 03`) + Wave W72 (`PR-M89-04 ~ 06`)** · 共 **6 张原子 PR**
- **三级存储与算存分离铁律 (`ADR-M88-04` / `R-ENV-03`)**：
  1. **`Tier-Git`（`<= 15 MiB` 全仓上限）**：仅入库纯文本清单、`decontam_simhash.lock.json` 与极轻量开源契约测试夹具（如 `OmniMorph` 最小 `.glb`/PNG、`QuadMesh` 最小 `.fmesh.bin`、`Jev-Eval` 盲测 JSON）；
  2. **`Tier-Mirror`（公网可商用镜像 / HF Mirror / S3）**：托管 `CC0-1.0` / `CC-BY-4.0` / `MIT` / `Apache-2.0` 的 `Synapse-Bench` 10 外部 3D 模型与 `Domain Recon` 开源最小样品，由 SHA-256 清单 + `--verify` 校验；
  3. **`Tier-Drive`（私有 Google Drive `/MyDrive/dervgen/data/`）**：托管大型渲染序列（FGPP 15ch EXR 黄金包、`ReconBench` 24 资产高精度网格与 60f 轨道视频、`MotionBench` 22 视频片段）及全部**非商用/受限授权资产**（Bandai/LAFAN1/SFU/Mixamo/FaceTexBench Track B 真人实拍），**严禁把 `.gitignore` 排除的 Drive 资产误判为 Git 缺失，亦严禁把非商用资产上传至公网 HF**。

---

## 1. 依赖拓扑与并行排程 (Waves W71–W72)

```mermaid
flowchart LR
    classDef w71 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef w72 fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff

    subgraph W71 ["Wave W71: 合规止血、FGPP黄金集修复与10外部资产打通"]
        M89_01["PR-M89-01 (P0优先)<br/>全仓许可错标止血 + SHA256对账<br/>+ decontam_simhash.lock.json"]:::w71
        M89_02["PR-M89-02<br/>Track B Beauty GT + 修复97f错位<br/>+ DatasetConfig 4k+1修复"]:::w71
        M89_03["PR-M89-03<br/>AssetRegistry接线修复<br/>+ 10外部资产镜像与staging"]:::w71
    end

    subgraph W72 ["Wave W72: 3D/人脸/动捕/下游实样建设 (3路正交并行)"]
        M89_04["PR-M89-04<br/>ReconBench 60f轨道视频<br/>+ Domain Recon 4域样品与拉取"]:::w72
        M89_05["PR-M89-05<br/>FaceTexBench-v2真simhash64<br/>+ Track B路径授权分层与--verify"]:::w72
        M89_06["PR-M89-06<br/>MotionBench 21视频SHA256<br/>+ Jev/Quad/DPO/Couture/Morph实样"]:::w72
    end

    M89_01 --> M89_04 & M89_05 & M89_06
```

| PR 编号 | 波次 | 建议分支名 | 前置依赖 | 预估规模 | 核心文件范围 | 执行环境 | 落地状态 |
| :---: | :---: | :--- | :---: | :---: | :--- | :---: | :---: |
| **`PR-M89-01`** | W71 | `fix/m89-01-license-and-manifest-audit` | `main` | ~380 行 | `benchmarks/motion_bench/manifest_v1.json`, `motion_bench.py`, `assets/assets_manifest.json`, `data/manifests/benchmark_assets_manifest.json`, `recipes_domains_v1.yaml`, `jev_defect_factory.py`, `data/manifests/decontam_simhash.lock.json` | `ubuntu24` | ✅ `#420` |
| **`PR-M89-02`** | W71 | `fix/m89-02-fgpp-golden-trackb-and-4k1` | `main` | ~460 行 | `scripts/_prepare_fulgur.py`, `scripts/_prepare_verify.py`, `scripts/prepare_datasets.py`, `bench/dataset_gen.py`, `cli/_generate.py`, `data/manifests/golden_dataset_manifest.json` | `ubuntu24` | ✅ `#440` |
| **`PR-M89-03`** | W71 | `fix/m89-03-asset-registry-and-10-external` | `main` | ~480 行 | `bench/registry.py`, `scripts/prepare_benchmark_assets.py`, `bench/scenarios/*.json` (10 文件), `training/dataset_ingestion.py` | `ubuntu24` + Mirror | ✅ `#439` |
| **`PR-M89-04`** | W72 | `feat/m89-04-recon-orbit-and-domain-assets` | `M89-01` | ~520 行 | `scripts/build_recon_bench_dataset.py`, `scripts/fetch_recon_bench_assets.py`, `benchmarks/recon_bench/manifest_v1.json`, `benchmarks/recon_bench/domains/*.json`, `scripts/fetch_domain_recon_assets.py` (新) | `ubuntu24` + Drive | ✅ `#437` |
| **`PR-M89-05`** | W72 | `feat/m89-05-face-tex-manifest-and-trackb` | `M89-01` | ~460 行 | `benchmarks/face_tex_bench/manifest_v2.json`, `bench/face_tex_bench.py`, `scripts/fetch_face_tex_bench_assets.py`, `scripts/build_face_tex_bench_dataset.py` | `ubuntu24` + Drive | ✅ `#438` |
| **`PR-M89-06`** | W72 | `feat/m89-06-motion-sha-and-downstream-fixtures` | `M89-01` | ~540 行 | `benchmarks/motion_bench/manifest_v1.json`, `scripts/build_motion_bench_dataset.py`, `morph/benchmarks.py`, `benchmarks/jev_eval_bench/` (新), `data/fixtures/` (新, `0.47 MiB <= 15 MiB`) | `ubuntu24` + Drive | ✅ `#436` |

---

## 2. 逐张原子 PR 详细规格

### `PR-M89-01`: 全仓许可证错标止血、清单 SHA-256 对账与 `decontam_simhash.lock.json` 签发（P0 最高优先）
- **根治缺陷**：`R414-P0-05` + `R414-P1-03`（`motion_bench` 7 条 `CC-BY-NC-ND-4.0`/`SFU-Academic` 错标为 `Apache-2.0`、`assets_manifest.json` 违规公网挂 Mixamo 且 3 处 SHA-256 冲突、`recipes_domains_v1.yaml` 缺商用轨、`jev_defect_factory.py` 白名单漏排 `wan4_open`/`vdm_upscaler_8k`、`decontam_simhash.lock.json` 缺失）。
- **核心改动**：
  1. [benchmarks/motion_bench/manifest_v1.json](../../../benchmarks/motion_bench/manifest_v1.json) & [python/synapse/bench/motion_bench.py](../../../python/synapse/bench/motion_bench.py#L67-L155)：
     - 为 `MotionBenchClip` 新增必填字段 `commercial_allowed: bool` 与 `license_spdx: str` 校验；
     - 修正 `A06, C01–C03, E01–E03` 的真实许可证（`CC-BY-NC-ND-4.0` / `SFU-Academic`，`commercial_allowed: false`），并核查 `B01` 与 `Soldier.glb`/`Michelle.glb` 归属（无法确认纯 MIT 时标 `commercial_allowed: false`）；在 `select_clips(commercial_only=True)` 严格过滤非商用片段；
  2. [assets/assets_manifest.json](../../../assets/assets_manifest.json) & [data/manifests/benchmark_assets_manifest.json](../../../data/manifests/benchmark_assets_manifest.json)：
     - 从公网 HF `assets/assets_manifest.json` **下架 `mixamo_dynamics`**（标明迁移至私有 Drive `workenv/google-colab/benchmarks.json` 的 `non_commercial_drive_only` 通道）；
     - 统一对账 `gso_starter`、`vbench_prompts` 与 `objaverse_eval` 的 `archive` vs `vital_file` SHA-256，消除两份清单的 3 处哈希自相矛盾；
  3. [benchmarks/recon_bench/domains/recipes_domains_v1.yaml](../../../benchmarks/recon_bench/domains/recipes_domains_v1.yaml)：为每条 recipe 增加显式 `commercial_allowed` 字段，并为 4 个品类各补 1 条商用安全配方轨（仅用 Apache-2.0/MIT 模型如 `trellis2_4b` / `open_delight` / 经典几何核）；
  4. [python/synapse/training/jev_defect_factory.py](../../../python/synapse/training/jev_defect_factory.py#L85-L90) & [python/synapse/training/quadforge_tracks.py](../../../python/synapse/training/quadforge_tracks.py)：将 `wan4_open`、`vdm_upscaler_8k` 加入 `_NON_RECON_STUDIO_SERVICES`，将 `diffusion_renderer`、`gvhmr_motion`、`hairstep_strand_v1`、`hunyuan3d_part` 加入 `TIER_C_FORBIDDEN_BASE_MODELS`；
  5. 新建 `data/manifests/decontam_simhash.lock.json` 与校验脚本（汇总 `ReconBench-v1` 24 资产及 `FaceTexBench-v2` 已知测试集 SimHash64 指纹，使 `jev_defect_factory.py` 与 `quad_corpus_ingestor.py` 开箱即可执行 `NEG-106-03` 防污染校验）。
- **验收标准 (DoD & `NEG-M89-01`)**：
  - `MotionBenchManifest.select_clips(commercial_only=True)` 返回零 Bandai/LAFAN1/SFU 片段；`assets/assets_manifest.json` 含 zero Mixamo 公网条目且与 `benchmark_assets_manifest.json` 100% 哈希一致；`decontam_simhash.lock.json` 通过 Schema 加载与防污染碰撞测试。
- **验证命令**：`uv run pytest tests/test_motion_bench_schema.py tests/test_benchmark_assets.py tests/test_license_isolation.py tests/test_jev_defect_factory.py tests/test_quad_corpus_ingestor.py -v`

### `PR-M89-02`: 修复 FGPP Track B Beauty GT 与 `97f` 相机帧错位，升级 `DatasetConfig` 为 `4k+1`
- **根治缺陷**：G-D1 + `R414-P1-03`（原 PR 414 颠倒了 Track A/B；实为 Track B 缺 Beauty GT、`_prepare_fulgur.py:658-717` 将 17f 按 `idx % 17` 平铺为 97f 造成相机/像素错位、`DatasetConfig` 默认 60 帧违背 `4k+1` 且静默跳过 EXR 写出）。
- **核心改动**：
  1. [scripts/_prepare_fulgur.py](../../../scripts/_prepare_fulgur.py#L658-L717) & [scripts/prepare_datasets.py](../../../scripts/prepare_datasets.py)：
     - 修复 `_build_long_horizon_97f_from_base`：禁止 `src_idx = idx % 17` 盲目平铺 EXR 与重写不一致的 97 帧相机矩阵，改为按 97 帧实际轨迹逐帧真实渲染导出（第 0..63 帧平滑运镜、第 64 帧真实切镜、第 0/48/96 帧物理锚点），并对 Track B 同时写出配对 `beauty_XXXXXX.exr`（`HALF` RGB，设置 `"has_beauty_gt": true`）；
     - 为 `scripts/prepare_datasets.py` 新增 `--verify` 子命令：检查 `golden_dataset_manifest.json` 全部序列的 `T % 4 == 1`、15 通道 `34 B/px` Exact PixelType、`beauty_XXXXXX.exr` 存在性、`metadata_sha256`、`frame_000000_sha256` 及**跨帧相机-深度几何重投影一致性**（杜绝 `idx % 17` 伪长序列回归）。
  2. [python/synapse/bench/dataset_gen.py](../../../python/synapse/bench/dataset_gen.py#L34) & [python/synapse/cli/_generate.py](../../../python/synapse/cli/_generate.py#L117)：
     - 将 `DatasetConfig.num_frames` 默认值从 `60` 改为 `17`（并强校验 `(num_frames - 1) % 4 == 0`，否则抛 `ContractValidationError(10)`）；
     - 缺 `OpenEXR` 时，默认 `strict_exr=True` 显式抛 `BackendUnavailableError(30)`（附安装指引），仅 `--allow-npz-only` 时写出 4 键 `.npz` 并记录 `"exr_exported": false`。
  3. 同步刷新 [data/manifests/golden_dataset_manifest.json](../../../data/manifests/golden_dataset_manifest.json)（在 `ubuntu24` 实跑 `prepare_datasets.py` 重建 3 套黄金序列上传私有 Drive 并回填最新 SHA-256）。
- **验收标准 (DoD & `NEG-M89-02`)**：
  - `prepare_datasets.py --verify` 确认 Track A/B 均含 15ch EXR + Beauty GT + 合法 `4k+1`；`NEG-M89-02` 断言 `DatasetConfig(num_frames=60)` 退码 `10`、且 `97f` 第 20 帧与第 3 帧像素哈希不再相同。
- **验证命令**：`uv run pytest tests/test_dataset_and_viewer.py tests/test_fgpp_io.py tests/test_fgpp_contract.py -v`

### `PR-M89-03`: 修复 `AssetRegistry` 接线断裂并完成 `Synapse-Bench` 10 外部资产确定性 Staging
- **根治缺陷**：G-D2 + `R414-P1-03`（`registry.py` 丢弃 `asset.url`、`strict_external=True` 禁止下载且只查 `data/external/` 与 `prepare_benchmark_assets.py` 的 `data/benchmarks/` 脱节、10 外部场景缺 URL/SHA256、与 `dataset_ingestion.py` ID 不一致、OmniObject3D/Thingi10K 直链脆弱）。
- **核心改动**：
  1. [python/synapse/bench/registry.py](../../../python/synapse/bench/registry.py#L330-L465)：
     - `resolve_with_metadata()` 透传 `asset.url`；
     - 统一搜索顺序：`[local_root, $SYNAPSE_EXTERNAL_DATASETS_DIR, $DERVGEN_OPEN_DATA, data/external, data/benchmarks/external]`，并清理 `_register_builtins()` 中 3 个不匹配的孤立 ID；
     - 新增受控 ZIP/TAR 解压（复用防 Zip-Slip 校验）与 `strict_external=True` 双语义：本地缓存命中且 SHA-256 一致直接返回，缺失时如开启 `allow_download=True` 从镜像拉取并校验哈希，否则明确抛 `AssetNotFoundError(20)`（含 `agent_fix_hint` 指向 `prepare_benchmark_assets.py`）。
  2. **10 个外部资产稳定镜像源与哈希固化**（`3 GSO + 3 ABO + 2 OmniObject3D + 2 Thingi10K`）：
     - 全部选用**经 SPDX 人工核验的 `CC0-1.0` / `CC-BY-4.0` / `MIT` 资产**，统一转存至 DervGen 稳定公开/内网镜像（规避 OpenXLab 登录墙与 Thingiverse 死链），在 10 个 [bench/scenarios/](../../../python/synapse/bench/scenarios) JSON 中填入规范 `url`、`sha256`、`mirror_urls` 与精准许可声明；
     - 对齐 [training/dataset_ingestion.py](../../../python/synapse/training/dataset_ingestion.py) `EXTERNAL_CORPUS_CATALOG` 与 10 场景 ID 映射表，避免两套资产名分裂。
  3. [scripts/prepare_benchmark_assets.py](../../../scripts/prepare_benchmark_assets.py#L1020-L1085)：实现真实 `--dataset {gso,abo,omniobject3d,thingi10k,all}` 拉取与 `--verify` SHA-256 逐文件校验，落地路径与 `AssetRegistry` 100% 对齐。
- **验收标准 (DoD & `NEG-M89-03`)**：
  - 本地离线测试使用局部 HTTP fixture 镜像验证 `prepare_benchmark_assets.py --dataset all --verify` → `AssetRegistry.resolve_with_metadata(..., strict_external=True)` 10/10 资产零回退至 `fallback_procedural`；篡改 1 字节触发 SHA-256 失败退出 `20`。
- **验证命令**：`uv run pytest tests/test_benchmark_assets.py tests/test_external_corpus_ingestion.py tests/test_bench.py -v`

### `PR-M89-04`: `ReconBench-v1` 60f 轨道视频生成与 `Domain Recon` 4 域真实样包及拉取脚本
- **根治缺陷**：G-D3（`ReconBench` 24/24 资产 `orbit_video_relpath` 为空、`build_recon_bench_dataset.py` 无视频渲染、`fetch_recon_bench_assets.py` 无 `--verify` 且覆写哈希、`Domain Recon` 4 域 32 条零真实样包与拉取脚本）。
- **核心改动**：
  1. [scripts/build_recon_bench_dataset.py](../../../scripts/build_recon_bench_dataset.py) & [scripts/fetch_recon_bench_assets.py](../../../scripts/fetch_recon_bench_assets.py) & [benchmarks/recon_bench/manifest_v1.json](../../../benchmarks/recon_bench/manifest_v1.json)：
     - 在 `build_recon_bench_dataset.py` 实装 `rig_orbit_60f` 环绕视角渲染并经 `ffmpeg`/OpenCV 编码输出 `videos/<id>_orbit_60f.mp4`，计算真实 `orbit_video_sha256` 回填至 `manifest_v1.json`（与 `gt_asset_catalog.json` 保持同步）；
     - 为 `fetch_recon_bench_assets.py` 新增 `--verify`（只读校验不覆写清单哈希！失配退 `20`）与 `--include-views --include-videos` Drive 拉取选项；
  2. 新建 `scripts/fetch_domain_recon_assets.py`（支持 `--source-root` / `--drive-root` / `--verify`）并扩展 [benchmarks/recon_bench/domains/](../../../benchmarks/recon_bench/domains) 4 份 `*_suite_v1.json` Schema，增加 `gt_asset_relpath`、`views_dir_relpath`、`asset_sha256`、`drive_root`；
     - 按 `Tier-Mirror / Tier-Drive` 策略为 4 品类各整理至少 2–4 例开源 CC0/CC-BY 真实样包（Hair：Blender Studio CC0 `.abc` 曲线束；Apparel：CC0 悬垂布料网格；Footwear：CC0 鞋楦+鞋壳配对；Jewelry：CC0 多部件戒托/宝石装配），驱动 `domain_recon_bench` 脱离纯球/柱/环。
- **验收标准 (DoD & `NEG-M89-04`)**：
  - `build_recon_bench_dataset.py --mode fast` 实产非空 `orbit_60f.mp4` 且 `fetch_recon_bench_assets.py --verify` 与 `fetch_domain_recon_assets.py --verify` 在哈希损坏时退出 `20`。
- **验证命令**：`uv run pytest tests/test_recon_bench_catalog.py tests/test_recon_whitebox_renderer.py tests/test_domain_recon_pipeline.py -v`

### `PR-M89-05`: `FaceTexBench-v2` 真实 `simhash64`、Track B 实拍授权分层与 `--verify` 拉取器
- **根治缺陷**：G-D3 + `R414-P1-03`（`manifest_v2.json` 28 条全为顺序假 `simhash64`、`0` 文件路径/哈希、`fetch_face_tex_bench_assets.py` 无任何拉取/校验逻辑、Track B 8 例真人肖像授权未定界）。
- **核心改动**：
  1. **明确 Track B 8 例实拍采集与合法性双轨策略**：
     - 在 [benchmarks/face_tex_bench/manifest_v2.json](../../../benchmarks/face_tex_bench/manifest_v2.json) 与 [python/synapse/bench/face_tex_bench.py](../../../python/synapse/bench/face_tex_bench.py) 新增字段：`capture_relpaths`（左光/右光/Holdout 视角图片或视频列表）、`capture_sha256s`、`consent_release_id`、`eval_only_nc: bool`、`commercial_allowed: bool`；
     - 若采自 DervGen 内部签字授权棚拍（Fitzpatrick I–VI 8 例），托管于私有加密 Drive（`Tier-Drive`）并登记 `consent_release_id`；若短期需用学术公开多光人像库作评测对照，须明确标 `eval_only_nc: true, commercial_allowed: false`，物理阻断流入训练轨；
  2. **清零 28 条假 `simhash64`**：在 [scripts/build_face_tex_bench_dataset.py](../../../scripts/build_face_tex_bench_dataset.py) 计算真实几何/图像感知 `SimHash64` 替换 `0x0000000000001001..b008` 占位符，并同步入 `data/manifests/decontam_simhash.lock.json`；
  3. 改造 [scripts/fetch_face_tex_bench_assets.py](../../../scripts/fetch_face_tex_bench_assets.py)：补齐 `--source-root`、`--drive-root`（`rclone`）与只读 `--verify` 完整性门禁（缺失/哈希不符退 `20`），并兼容 `PLAN-GNM-HEAD-INTEGRATION` (`PR-GNM03`)。
- **验收标准 (DoD & `NEG-M89-05`)**：
  - `manifest_v2.json` 零顺序占位 `simhash64`；`fetch_face_tex_bench_assets.py --verify` 对齐全的 Track A/B 目录返回 `0`，缺 Track B 实拍文件退 `20`。
- **验证命令**：`uv run pytest tests/test_face_tex_bench.py tests/test_face_tex_ablation.py -v`

### `PR-M89-06`: `MotionBench` 21 视频 SHA-256 与 `Jev`/`QuadMesh`/`DPO`/`Couture`/`OmniMorph` 最小实样包
- **根治缺陷**：G-D3/G-D4 + `R414-P1-03`（`MotionBench` 22 条 `video_sha256` 全空、原计划误要求 `D01` 视频；`Jev`/`QuadMesh`/`Local-DPO`/`UI-Distillation`/`Couture` 零样本；`morph/benchmarks.py` 引用 9 个虚构 `vault://` + 21 个虚构 `file:///fixtures/`）。
- **核心改动**：
  1. [benchmarks/motion_bench/manifest_v1.json](../../../benchmarks/motion_bench/manifest_v1.json) & [scripts/build_motion_bench_dataset.py](../../../scripts/build_motion_bench_dataset.py)：
     - 显式将 `D01` (`adv_multi_rig_retarget`) 标为 `modality: "skeleton_only"`（无需视频）；为其余 21 个视频片段经 `build_motion_bench_dataset.py` 回填真实 `video_sha256`（并新增 `--verify` 模式）；将 `google_flow_prompts.yaml` 的 `G01–G04` 登记为 `optional_external_veo_slots`（缺件时明确标注 `external_pending`，不阻断 22 片段核心校验）；
  2. **建设 `Tier-Git` 最小开源契约实样包（总计严控 `<= 15 MiB`，全部 `CC0-1.0`/`Apache-2.0`）**：
     - `benchmarks/jev_eval_bench/blind_eval_bundle_v1.json`：含 5-Split 最小真实盲测样例 + SimHash64 零碰撞；
     - `data/fixtures/omnimorph_v1/`：生成并提交最小合法二进制 `.glb`（glassware / head / character）与渲染参考 PNG，替换 [python/synapse/morph/benchmarks.py](../../../python/synapse/morph/benchmarks.py) 中全部 9 条 `vault://` 与 21 条 `file:///fixtures/` 虚构 URI（保留 `TIER_GIT_MAX_MIB <= 15.0` 单测硬断言）；
     - `data/fixtures/quad_mesh_v1/`（合法 `.fmesh.bin` v2 + quad `.obj`）、`data/fixtures/couture_v1/`（7 品类代表性多部件 `.glb` + 粗糙度贴图）及确定性脚本 `scripts/stage_training_smoke_corpora.py`（生成 `Local-DPO`、`UI-Distillation` v3.0 4-stream JSONL 与 `LoRA` `.tar` 最小合法分片）。
- **验收标准 (DoD & `NEG-M89-06`)**：
  - `data/fixtures/` 总大小 `<= 15 MiB`（单测强断言）；`jev_eval_bench`、`quad_corpus_ingestor`、`ui_causal_distillation`、`morph/benchmarks.py` 与 `couture` 加载器在对应路径下 0 报错完成读取，且 0 虚构 `vault://` / `file:///fixtures/` 残留。
- **验证命令**：`uv run pytest tests/test_motion_bench_runner.py tests/test_jev_eval_bench.py tests/test_quad_corpus_ingestor.py tests/test_ui_causal_distillation.py tests/test_omnimorph_controller_and_benchmarks.py -v`
