---
type: Guide
title: "MotionBench-v1.1: Video-to-3D Motion Matrix Benchmark & Nightly Suite"
description: "MotionBench-v1.1 22-clip Tier A-G benchmark catalog, SO(3)/SE(3) trajectory metrics, and open-source dataset staging guide."
tags: [synapse, benchmark, motion_bench, recon]
status: active
last_revised: "2026-12-09"
stale_after: 2028-12-07T00:00:00Z
---
# MotionBench-v1.1: Video-to-3D Motion Matrix Benchmark & Nightly Suite

Versioned 22-clip benchmark (+ extensible Tier G open-source real-video GT manifests) covering:
- **Tier A (`A01–A06`)**: 3D rendered Ground-Truth skeleton & camera clips (`Soldier.glb` `-Z` 49-bone, `Michelle.glb` `+Z` 65-bone, static & orbit cameras, occlusion, airborne jump).
- **Tier B (`B01–B04`)**: Real-world monocular videos (`tennis.mp4` static, handheld walk, spin dance, lowlight).
- **Tier C (`C01–C04`)**: Classic optical mocap GT clips (Bandai Namco / SFU / LAFAN1 BVH or deterministic classic primitives: jog-turn, squat-reach, punch-kick, dance) + extensible Google Flow / Veo 3 slots (`google_flow_prompts.yaml`).
- **Tier D (`D01–D02`)**: Multi-rig adversarial retargeting (`-Z`, `+Z`, `+X`, non-unit scale) & dual-renderer parity (`fulgur` default vs `caelum-core`, `cross_renderer_iou >= 0.95`).
- **Tier E (`E01–E03`)**: High-dynamic / complex single-person choreography (boxing combo, wushu 360° spinning kick, Tai Chi Cloud Hands).
- **Tier F (`F01–F03`)**: 2P/3P multi-person interaction scenes evaluated with `evaluate_multi_person_fidelity` (IDSW = 0, track completeness, inter-person penetration).
- **Tier G (`G01+`, external staging)**: Open-source real/synthetic video GT datasets (**EMDB, AIST++, AMASS, BEDLAM, 3DPW**) staged into pickle-free canonical Y-up SMPL-22 via `scripts/stage_open_motion_benchmark.py`.

## Core Motion Matrix & World Trajectory Metrics

- **World Trajectory (GVHMR / WHAM / EMDB standard)**: `wa_mpjpe_mm` (chunk rigid SE(3)-aligned, no scale), `w_mpjpe_first_mm` (first-2-frame aligned world drift), `rte_pct` (path-normalized root translation error %).
- **SO(3) / SE(3) Motion Matrices**: `local_joint_geodesic_err_deg` (joints `1..J-1`, yaw-invariant), `root_rot_err_deg` (world-offset-invariant root tracking), `global_bone_geodesic_err_deg` (FK-accumulated chain error), `angular_vel_err_deg_s` (frame-to-frame relative rotation error).
- **Dynamics & Closed-Loop Parity**: `foot_sliding_cm`, `swing_lift_preservation` (measured pre-IK vs post-IK), `rms_jerk_mps3`, `reprojection_pck_05` / `reprojection_rmse_px`, `cross_renderer_iou`, `retarget_facing_cos`.

## Staging Open-Source Real-Video Benchmarks (EMDB / AIST++ / AMASS / BEDLAM / 3DPW)

```bash
# Convert extracted EMDB / AIST++ / AMASS / BEDLAM / 3DPW files into pickle-free Tier G bundle
python scripts/stage_open_motion_benchmark.py \
  --dataset emdb \
  --input-dir /path/to/emdb_raw \
  --output-dir /path/to/eval/motion_bench_emdb \
  --json

# Run MotionBench against the staged Tier G manifest
PYTHONPATH=python python scripts/run_motion_bench.py \
  --manifest /path/to/eval/motion_bench_emdb/manifest_emdb.json \
  --data-dir /path/to/eval/motion_bench_emdb \
  --mode cpu-replay \
  --output-dir out/emdb_eval \
  --json
```

> Non-commercial academic datasets (`commercial_allowed=False`) are strictly isolated from commercial training paths by `stage_open_motion_benchmark.py` (Exit 10 on policy violation).

## Generating Classic Skeleton GT Dataset

```bash
# Default renderer: fulgur (real-time Vulkan/D3D12)
python scripts/build_motion_bench_dataset.py \
  --output-dir /path/to/motion_bench_v1 \
  --renderer fulgur \
  --hero-rigs-dir h:/dervgen/fulgur/samples/assets/models

# Optional offline path-traced GT videos via caelum-core (or both)
python scripts/build_motion_bench_dataset.py \
  --output-dir /content/motion_bench_v1 \
  --renderer caelum \
  --bvh-dir /path/to/cmu_bvh
```

Large MP4/GLB/NPZ artifacts are archived on Google Drive (`gdrive:dervgen/data/datasets/mocap_library_v1/` & `gdrive:dervgen/data/benchmarks/motion_bench_v1/`) — never commit large binary assets to Git.

## 大规模动捕库与评测子集选择策略 (`eval_subset_v1.json`)

Google Drive 上的全量库 (`gdrive:dervgen/data/datasets/mocap_library_v1/`) 收录 **73,568 条**（约 **199.87 小时**）真实光学与 MoSh++ 动作序列，用于**训练集构建、长尾难例检索与按需分片懒加载**（客户端默认只同步 `6.33 MB` 的 `library_index.json.gz`）。**常规与算法迭代评估严禁遍历全量 7.3 万条**，统一采用仓库内固化的分层抽样基准子集 [eval_subset_v1.json](eval_subset_v1.json)：

### 分层选择策略 (`MocapLibraryIndex.sample_stratified`)

1. **质量与几何门禁过滤（Quality Floor）**：
   - 时长范围：`45 <= frame_count <= 1800`（1.5s–60s @ 30fps），过滤过短微动作；
   - 站立高度范围：`0.95m <= head_foot_height_m <= 2.20m`，排除极限爬行/躺卧噪声；
   - 所有样本在入库阶段已完成 Y-up 公制对齐、地面归零与 T-pose 相对局部四元数提取。
2. **动态速度分层（Dynamics Tertiles）**：
   - 按峰值肢体合速度 `peak_wrist_speed_mps + peak_ankle_speed_mps` 划分为 `low` (`<3.0 m/s`)、`medium` (`3.0..7.0 m/s`) 与 `high` (`>=7.0 m/s`) 三档，避免评测集被单一慢速或极限动作垄断。
3. **1P / 2P 与 11 大家族配额轮询（`seed = 20261209`, `total = 40`）**：
   - `motionx` (**7**): `kungfu` / `humman` / `perform` / `animation` / `haa500` / `music` / `idea400`
   - `amass` (**6**): 覆盖多个光学子库（`KIT` / `GRAB` / `BMLmovi` / `ACCAD` 等）
   - `interhuman` (**4**, **2P**) + `interx` (**4**, **2P**): 8 条双人真实交互序列（占总评估集 `20%`，含共享世界地面与自然语言 caption）
   - `cmu` (**4**) · `style100` (**4**) · `aistpp` (**3**) · `beat2` (**3**) · `bandai` (**2**) · `sfu` (**2**) · `lafan1` (**1**)
4. **双层固定评估切片**：
   - **`nightly-8`**（8 条）：含 `2P` 双人交互（`interhuman` + `interx`）与核心 `1P` 动作，适合每日 Nightly 1–3 分钟快速回归；
   - **`eval-40`**（40 条）：覆盖全部 11 个数据源家族、9 类动作语义与 3 档动态速度，适合算法版本横向对比（约 10–20 分钟）。

```bash
# 重新生成（或基于最新库索引自定义抽样）固定评估子集
PYTHONPATH=python python3 scripts/build_mocap_eval_subset.py --total 40 --nightly 8 --seed 20261209 --json
```

```python
from synapse.recon.mocap_library import MocapLibraryClient

client = MocapLibraryClient()  # 传入 entry= 按需直拉分片，无需下载 6.33 MB library_index.json.gz
eval_clips = client.resolve_eval_subset(
    "benchmarks/motion_bench/eval_subset_v1.json",
    eval_tier="eval-40",
    commercial_only=False,  # 设为 True 可仅保留 7 条 CC-BY-4.0 商用序列
)
two_p = next(e for e in eval_clips if e.person_count >= 2)
multi = client.load_multi_person_clip(two_p.clip_id, max_frames=90, peak_window=True, entry=two_p)
```

### 基于子集的端到端执行与商用合规过滤

`eval_subset_v1.json` 已通过 `--eval-subset` 直接接通数据集构建脚本、评估运行器与 `justfile`：

```bash
# 按需拉取 nightly-8 分片（跳过 6.33 MB 全局索引下载）并执行 CPU 闭环评估
just motion-bench-subset

# 评测全部 40 条（或追加 --commercial-only 仅过滤 7 条 CC-BY-4.0 商用序列）
just motion-bench-subset --eval-tier eval-40
PYTHONPATH=python python scripts/run_motion_bench.py \
  --eval-subset benchmarks/motion_bench/eval_subset_v1.json \
  --eval-tier eval-40 \
  --mode cpu-replay \
  --commercial-only \
  --json

# 按需将 subset 渲染为带 SHA256 与 GLB/USDA 的可验证数据集（fulgur / caelum / cpu_preview）
PYTHONPATH=python python scripts/build_motion_bench_dataset.py \
  --eval-subset benchmarks/motion_bench/eval_subset_v1.json \
  --eval-tier nightly-8 \
  --output-dir out/motion_bench_subset \
  --allow-cpu-preview \
  --json
```

> 商用许可隔离契约：`COMMERCIAL_MOCAP_LICENSES` 与 `COMMERCIAL_MOTION_SPDX_ALLOWLIST` 严格对齐（`CC-BY-4.0` / `CC0-1.0` / `Apache-2.0` / `MIT` / `BSD-2-Clause` / `BSD-3-Clause`），当前 `eval_subset_v1.json` 中 `aistpp` 与 `style100`（7 条）标记为 `commercial_allowed=true`，非商用学术序列（33 条，如 `CMU`、`AMASS`、`InterHuman`、`Inter-X`、`Motion-X` 等）在 `--commercial-only` 下自动剔除。

## Unified Scheduler Entrypoints (Stateless / Deterministic Exit Codes)

No cron/systemd timers are installed automatically; wire these commands into your unified scheduler:

| Tier | Suggested Cadence | Command | Exit Codes |
|---|---|---|---|
| **PR Fast Gate (`<30s` CPU)** | Every PR | `just motion-bench-fast` | `0` pass / `40` gate fail |
| **Daily CPU Replay (21 replay clips)** | Daily `02:00 CST` (`ubuntu24`) | `just motion-bench-replay --output-dir out/daily_cpu` | `0` / `20` / `40` |
| **Subset Nightly (`nightly-8` GDrive)** | Daily `02:30 CST` | `just motion-bench-subset` | `0` / `20` / `40` |
| **Daily GPU Smoke (4 core clips)** | Daily `03:00 CST` (Colab T4) | `python3 scripts/run_motion_bench_nightly_gpu.py --suite nightly-4 --renderer fulgur --json` | `0` / `20` / `30` / `40` |
| **Sunday Full GPU Matrix (All 22 clips)** | Sunday `04:00 CST` (Colab GPU) | `python3 scripts/run_motion_bench_nightly_gpu.py --suite weekly-all --renderer fulgur --backends gvhmr,prompthmr --json` | `0` / `20` / `30` / `40` |

Pass `--renderer caelum` or `--renderer both` on any command to switch from the default `fulgur` renderer to offline `caelum-core` or dual-renderer parity mode.
