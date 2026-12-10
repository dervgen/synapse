---
type: Implementation
title: "M61–M63 跨仓能力复用、上游下沉与去重落地计划 (Horizon 15 Blueprint v2.0)"
description: "基于 synapse (bdd11d4)、aether (f9154482)、caelum-core (89cf1164)、fulgur (44dfc22f) 四仓源码级复审，彻底纠偏归属层、Memory/AOV/Schema 契约与 C-ABI 细节，形成可逐 PR 落地的 M61–M63 (10 逻辑 PR / 16 必选+1 可选跨仓子 PR) 工程实施蓝图。"
tags: [synapse, fulgur, caelum-core, aether, reuse, deduplication, plan]
status: superseded
stale_after: 2027-11-29T00:00:00Z
---
# M61–M63 跨仓能力复用、上游下沉与去重落地计划 (Horizon 15 Blueprint v2.0)

> - **计划版本**: `v2.0`（四仓源码级复审精修版，对应主总纲 [`IMPLEMENTATION_PLAN.md`](../../IMPLEMENTATION_PLAN.md) §4.17）
> - **四仓审计基线**:
>   - `sautille-stroke/synapse` @ `bdd11d4`（post `v6.0.0`，含 Horizon 14、`PR-TD08` 与 `#255–#260`）
>   - `dervgen/aether` @ `f9154482`（`v0.8.0+`，含 `@aether//render_math`、`@aether//io`、`@aether//third_party:meshoptimizer`、`aether_py`）
>   - `dervgen/caelum-core` @ `89cf1164`（含 `FGPPBatchSession`、`FGPPChannelLayout`、`Film::save_fgpp_exr`、`_caelum_core.metrics`、`OcioProcessor`）
>   - `dervgen/fulgur` @ `44dfc22f`（含 `DifferentiableRasterResidualPass`、`FgppPackager`、`PickingPass`、`GaussianSplatPass::setGaussians`、`c_api.h`）
> - **修订日期**: `2026-11-29` · **操作模型标识**: `[gemini4]`
> - **涉及仓库**: `sautille-stroke/synapse` · `dervgen/aether` · `dervgen/caelum-core` · `dervgen/fulgur`
> - **交付规模**: ✅ **已全量合入封板（`Horizon 15` · `M61–M63` · `Wave 54–56` · `10/10 逻辑 PR (PR-RU01 ~ PR-RU10)` / `16 必选 + 1 可选跨仓原子子 PR`）**

> [!IMPORTANT]
> **执行铁律（与 [`AGENTS.md`](../../../AGENTS.md) 对齐）**：
> 1. 所有仓变动严格走独立 Git Worktree（`/tmp/<repo>-wt-<branch>`）→ PR → Squash Merge → 清理 Worktree，严禁直接 push `main`。
> 2. **轻量核心依赖铁律**：`synapse` [`pyproject.toml`](../../../pyproject.toml) 基础依赖必须继续锁定为 `[numpy, pydantic]`，严禁将 `fulgur` 或 `caelum` 变成强制导入依赖；所有上游复用必须走懒加载可选桥接 + 纯 NumPy / Python Oracle 双轨架构，保证零 GPU CI 日常秒级回归且 `import synapse` 零隐式加载重型上游库。
> 3. **防虚假降级（Fail-Closed）铁律**：严格区分「显式 Fallback Oracle」与「生产级真路径」——启用 `--strict-backend` / `--require-real-*` 时上游不可用或未暴露接口必须明确失败（退出码 `30` / `50`），严禁将 `fulgur` 无光栅 `Backend.NULL`、`caelum` 整数 `MaterialId` 或合成球体误标为真实物理渲染产物，亦严禁伪造 `usedSlangKernel=True`。
> 4. **跨仓路径与未创建目标规范**：跨仓路径（如 `` `../fulgur/...` ``、`` `../caelum-core/...` ``、`` `../aether/...` ``）及尚未创建的测试/模块文件统一使用反引号标注，禁止引入 [`check_doc_links.py`](../../../scripts/check_doc_links.py) 断链。
> 5. **跨仓子 PR 顺序与 `hasattr` 渐进探测铁律**：所有跨仓特性必须按「上游 C++ / C-ABI / pybind11 子 PR 先合入并锁黄金符号快照 → 下游 `synapse` 子 PR 经 `hasattr`/特征探测接入」顺序落地，确保旧版本上游扩展在场时 `synapse` 零 `AttributeError`/`ImportError` 崩溃。

---

## 0. `v1.0 → v2.0` 跨仓源码复审核心纠偏台账 (`RV-RU01 ~ RV-RU12`)

`v2.0` 在 `v1.0`（`c5ea235` + `#260`）基础上，对四仓源码、C-ABI 符号表、pybind11 存根、内存结构体布局及 CI/守卫脚本逐行实证，修正以下 **12 项关键设计偏差与隐性缺陷**：

| 纠偏编号 | 严重度 | 影响 PR | 源码实证发现（`repo/file:line`） | `v2.0` 精确修正方案 |
| :---: | :---: | :---: | :--- | :--- |
| **`RV-RU01`** | 🔴 **P0** | `PR-RU01`, `PR-RU07` | `` `../caelum-core/csrc/src/engine/engine_cpu.cc:186-188,330-331` `` 将 `AOVChannelRequest::MaterialId` 映射到 `AOVChannel::RoughnessMetallic`，且 `` `path_tracer_region.cc:427-430` `` 写入的是整数材质索引（`G=0`）而非粗糙度/金属度；同时 `Engine::render()` 缺 `prev_cam` 光流与 MD5 `Cryptomatte.ID`。真正完整写齐 7 组 15ch FGPP 的实现是 `FGPPBatchSession::renderFrame()`（`` `fgpp_batch_session.cc:43-215` ``），但其尚无 Python 绑定，且 miss 像素遗留 `depth=0.0`/`normal=(0,0,0)`、写 4 位文件名 `frame_%04zu.exr`、`"fgpp.v1"` 缺 `resolution`。 | `PR-RU01` 打通 `fgpp.v1`↔`v1.0` 全链兼容（`frame.py`、`io.py` 4/6 位文件名与 EXR `dataWindow` 反填、`cli/_fgpp.py`），**严禁把 `MaterialId` 误作 `RoughnessMetallic`**；M61 优先探 `FGPPBatchSession`，无绑定时用 `Engine` 渲染真 Beauty + 有效 AOV 叠加解析材质/光流/哈希并诚实标记 `provenance="caelum_engine_beauty_hybrid_fgpp"`；`PR-RU07` 补齐 `FGPPBatchSession` pybind11 + miss 像素修复后升格为全真 `"caelum_path_tracer"`。 |
| **`RV-RU02`** | 🔴 **P0** | `PR-RU05` | `` `../aether/render_math/include/aether/render_math/spherical_harmonics.h` `` 与 `` `spherical_harmonics.cc` `` **已在 Layer 0 `@aether` 完整实现** L1/L2 SH（9 项系数顺序与 [`delight.py`](../../../python/synapse/recon/delight.py#L45-L62) 100% 一致）；`` `../fulgur/engine/renderer/include/fulgur/renderer/spherical_harmonics.h` `` 系 `` `fulgur` `PLAN-0105` `` 计划退役的重复副本。 | 取消“从 `fulgur` 迁 C++ 到 `aether`”；改为 `PR-RU05a` 直接在 `@aether//python:aether_geo` 绑定 `@aether//render_math` 向量化 SH，`PR-RU05c` 可选将 `fulgur` 侧转为薄转发头（对齐 `PLAN-0105`），`PR-RU05b` 同步将 `delight.py` 6 位截断常数升级为 `float64` 全精度 `math.sqrt`。 |
| **`RV-RU03`** | 🔴 **P0** | `PR-RU06` | `` `../aether/third_party/meshoptimizer.BUILD` ``（刚由 `aether#670`/`fulgur#592` 对齐）与 `` `../aether/io/include/aether/io/{gltf_loader,obj_loader,fbx_loader,mesh_data}.h` `` **均已在 Layer 0 `@aether` 零 GPU 落地**，而 `fulgur::asset::MeshOptimizer`/`MeshLoader` 耦合 `fulgur::resource::Vertex` 与重型 `libfulgur_c.so`。 | 将 `PR-RU06` 上游目标从 `fulgur` 迁回 Layer 0 **`@aether` (`//python:aether_geo`)**，暴露 `simplify_mesh`（强制配合 `meshopt_optimizeVertexFetchRemap` 紧缩顶点与零面积退化面剔除）与 `load_mesh`（glTF/OBJ/FBX），`synapse` 通过既有 [`aether_bridge.py`](../../../python/synapse/bridge/aether_bridge.py) 直连。 |
| **`RV-RU04`** | 🔴 **P0** | `PR-RU03` | `` `../caelum-core/caelum/metrics.py:1` `` 基础指标本就委托 `@aether//metrics`，且 `` `../aether/python/aether_metrics.pyi:195-305` `` 已直接导出 `compute_flip`、`compute_flip_detailed`、`compute_tiled_psnr`、`generate_heatmap`、`compare_hdr_frames(tonemap="aces_1_3")`、`color.tonemap_image`、`color.linear_to_acescg`/`acescg_to_linear`。经 `caelum` 绕转违反 Layer 0 直连原则。 | `PR-RU03` 拆分三轨：(1) [`aether_bridge.py`](../../../python/synapse/bridge/aether_bridge.py) 直连 `aether_metrics` 暴露 FLIP/Tiled PSNR/Heatmap/HDR-ACES1.3/Tonemap；(2) 可选 `` `caelum_bridge.py` `` 仅承接 `caelum` 独有的 `_caelum_core.metrics`（`compute_hdr_flip`、`decompose_noise_and_bias`、`compute_outlier_clipped_relmse`）与 `OcioProcessor`；(3) `` `fulgur_bridge.py` `` 封装 `FulgurHeadlessAovProvider` 并强制拒绝 `Backend.NULL`。 |
| **`RV-RU05`** | 🔴 **P0** | `PR-RU07` | `` `../fulgur/bindings/c/src/c_api_render_graph.cc:976-1070` `` 中 `fulgur_render_graph_readback_aov_ex` 固定经 `readbackTextureToRgba32f` 输出 `float*`，直接读取 `R32_UINT` `Cryptomatte.ID` 会造成 `>2^24` 位精度破坏；且 `PickingPass` 的 `Editor_PickingEntityId` 为瞬态资源，缺 `FgppCryptomatteKeepAlive` 副作用 Pass 会被 `RenderGraph::compile()` 裁剪（见 `` `sample_app.cc:1304-1310` ``）。 | `fulgur` C-ABI 必须新增 `uint32_t*` 原生回读 `fulgur_render_graph_readback_pin_r32u`、FGPP 导出保活 Pass 与 `fulgur_render_graph_export_fgpp_frame` / `fulgur_fgpp_write_metadata`（复用已 100% 兼容 `fgpp.v1.0` 的 `FgppPackager`）。 |
| **`RV-RU06`** | 🔴 **P0** | `PR-RU08` | `v1.0`（及 `#260`）误写接口名为 `bindExternalGaussians()`，实际 C++ 方法为 `GaussianSplatPass::setGaussians(rhi::BufferHandle, u32)`（`` `gaussian_splat_pass.h:121` ``, `` `311-3dgs/main.cc:304` ``）；且存在两项 P0 内存布局差异：[`gs_quantizer.py`](../../../python/synapse/recon/gs_quantizer.py#L46) 四元数为 `(w,x,y,z)` 而 `GaussianSplatPoint.rotation`（`` `gaussian_splat_pass.h:40` ``）为 `(x,y,z,w)`；[`gs_quantizer.py`](../../../python/synapse/recon/gs_quantizer.py#L48) SH 为 `(N,K,3)` 交错而 `GaussianSplatPoint.sh[12]` 为通道优先 `R[0..15],G[0..15],B[0..15]`；另 `render_3dgs_preview` 缺 `camera` 入参。 | 定义精确 `pack_fulgur_gaussian_splat_points()` 256B 打包器（含 `[1,2,3,0]` 旋转重排与 `(N,16,3)→(N,3,16)` SH 转置）、`graph_assembler_vfx.cc` 外部缓冲注入 Pin、可选 `camera` 参数与基于前景质心/IoU 的定量一致性门禁。 |
| **`RV-RU07`** | 🟠 **P1** | `PR-RU04` | `` `../fulgur/engine/renderer/src/passes/diff_raster_residual_pass.cc:142-243` `` 实为纯 CPU `f64` Lambertian 反向传播（`config.enabled=false` 时返回空输出，`output.usedSlangKernel` 当前恒为 `false`，`compileSlangKernel` 仅编 SPIR-V）。 | C-ABI 与 `FulgurSlangADRendererAdapter` 必须诚实透传 `usedSlangKernel` 与 `execution_device`（`"cpu_cpp_f64"` vs `"slang_gpu_spirv"`），严禁伪造 `usedSlangKernel=True`；同时保留 `renderer_backend="fulgur_slang_ad"` CLI/API 枚举与测试注入协议兼容。 |
| **`RV-RU08`** | 🟠 **P1** | `PR-RU02` | `` `../aether/core/src/hash.cc:98-115` `` 与 `caelum.cryptomatte_name_hash` 返回 **`f32`**（Python `float`），转 `uint32` 必须经 `struct.unpack("<I", struct.pack("<f", f_val))[0]`（严禁 `int(f_val)`）；bit-23 避让保证结果永非 `0`；[`tests/test_render_core.py`](../../../tests/test_render_core.py#L169-L196) 断言旧 MurmurHash3 黄金值需同步迁移；另需注明 `fulgur` `PickingPass` 写 1-based ECS ID。 | 给出 1:1 对齐 `hash.cc` 的纯 Python `hashlib.md5` 实现与 `@aether//python:aether_geo` `cryptomatte_name_hash_u32` 绑定，更新 `test_render_core.py` 黄金用例并保留 `0`-guard。 |
| **`RV-RU09`** | 🟠 **P1** | `PR-RU02/05/06` | [`scripts/build_native.py`](../../../scripts/build_native.py#L101) 与 [`.github/workflows/ci.yml`](../../../.github/workflows/ci.yml#L87-L90) 仅固定构建 `//python:aether_geo` 与 `//python:aether_metrics`；新增独立 `.so` 目标会导致全仓脚本/CI/Colab 失效。 | 将所有新增 Layer-0 绑定（Cryptomatte MD5、L2 SH、`meshoptimizer`、`aether::io` 网格加载）全部挂入叶目标 `//python:aether_geo`，实现 `build_native.py` 与 CI 零配置自动生效。 |
| **`RV-RU10`** | 🟠 **P1** | `PR-RU04~08` | `` `../fulgur/bindings/c/fulgur_c.lds` `` 仅导出 `fulgur_*` 且 `` `../fulgur/tests/bindings/c_abi_symbols.golden.json` `` 锁死 C-ABI 符号快照；[`tools/import_dag_guard.py`](../../../tools/import_dag_guard.py#L79-L81) 仅允许 `bridge/aether_bridge.py` 动态变量 `import_module` 且 `bridge` 属 Tier 0。 | 明确 `M62` 全部拆分为上下游 `a/b(/c)` 子 PR；`fulgur` 严格以 `fulgur_*` 命名并同步更新 `.golden.json`；`caelum_bridge.py`/`fulgur_bridge.py` 仅使用常量字符串懒加载且严格守住 Tier-0 DAG。 |
| **`RV-RU11`** | 🟡 **P2** | `PR-RU09` | `v1.0` 要求全库 `grep` 清零 `fulgur_slang` 字符串会误杀合法枚举 `"fulgur_slang_ad"`（[`cli/_recon.py`](../../../python/synapse/cli/_recon.py#L457)）；同时漏列 [`bridge/__init__.py`](../../../python/synapse/bridge/__init__.py#L1-L5)、[`flywheel_exporter.py`](../../../python/synapse/inspect/flywheel_exporter.py#L257)、[`dual_verifier.py`](../../../python/synapse/rsi/dual_verifier.py#L248)、[`ARCHITECTURE.md`](../../../ARCHITECTURE.md#L128) 等过期 `vg-core` 引用及 `generators/rasterizer.py#L35` `SUNSET_VERSION="6.0.0"` 处置。 | 精准禁止 `import fulgur_slang` / `import_module("fulgur_slang")`，补全过期引用精确位置清单，并明确 `generators/rasterizer.py` 的退场或 `7.0.0` 延期检查决议。 |
| **`RV-RU12`** | 🟡 **P2** | `PR-RU10`, §6-§7 | `v1.0` 门禁缺少量化容差、`import synapse` 冷导入隔离断言、风险矩阵与跨仓可执行验证命令。 | 扩充为 **8 项专项风险表 (`RK-RU01 ~ RK-RU08`)** 与 **6 项可程序化执行门禁 (`G-RU1 ~ G-RU6`)**。 |

---

## 1. 跨仓实盘审计矩阵（四仓基线核验）

经过对 `synapse` (`bdd11d4`)、`` `../aether` `` (`f9154482`)、`` `../caelum-core` `` (`89cf1164`) 与 `` `../fulgur` `` (`44dfc22f`) 源码、C-ABI / pybind11 导出表与测试套件的逐行核查，各能力域划分为四类处置策略：

| 类别 | 领域 / `synapse` 当前实现 | 上游真实实现与位置 | 存在差距 / 阻塞原因 | `v2.0` 处置策略 |
| :--- | :--- | :--- | :--- | :--- |
| **已共用 `@aether` (直连扩展)** | [`image_quality.py`](../../../python/synapse/metrics/image_quality.py), [`aces_color.py`](../../../python/synapse/style/aces_color.py), [`camera_math.py`](../../../python/synapse/render_core/camera_math.py), [`procedural.py`](../../../python/synapse/render_core/procedural.py), [`topology.py`](../../../python/synapse/recon/geometry/topology.py), [`multiview.py`](../../../python/synapse/recon/multiview.py), [`gs_quantizer.py`](../../../python/synapse/recon/gs_quantizer.py) | `` `../aether` `` (`aether_geo`, `aether_metrics`, `aether_animation`, `aether_compress`, `@aether//color`, `@aether//fgpp`, `@aether//style`) | `aether_metrics` 已直接导出 `compute_flip`/`compute_tiled_psnr`/`generate_heatmap`/`compare_hdr_frames`/`color.tonemap_image`/`linear_to_acescg`，`synapse` 尚未全量接线 | **保持 Layer-0 直连 `@aether`，补充 `aether_bridge.py` 封装；不经 `fulgur`/`caelum` 绕转** |
| **立即可直接复用 (M61)** | [`prepare_datasets.py`](../../../scripts/prepare_datasets.py), [`fgpp/frame.py`](../../../python/synapse/fgpp/frame.py), [`rasterizer.py`](../../../python/synapse/render_core/rasterizer.py) (`entity_hash`), [`metrics/`](../../../python/synapse/metrics/image_quality.py), [`style/`](../../../python/synapse/style/aces_color.py) | `` `../caelum-core` `` (`Engine` Beauty + AOV、`FGPPBatchSession` C++、`cryptomatte_name_hash`、`_caelum_core.metrics` MC 噪声分解/HDR-FLIP、`OcioProcessor`) 与 `` `../fulgur` `` (`RenderGraph.readback_aov_ex`) | `caelum` 导出 `fgpp.v1` + 4 位文件名 + row-major；`Engine` `MaterialId` 错映 `RoughnessMetallic`；`fulgur` `Backend.NULL` 为 no-op stub；`entity_hash` 用 MurmurHash3 而非截断 MD5 | **M61 (`PR-RU01 ~ RU03`)**：Schema 全兼容 + 禁用 `MaterialId` 错映；`entity_hash` 对齐截断 MD5 (`f32→u32`)；三轨直连/可选桥并强拒 `Backend.NULL` |
| **已有 C++，缺绑定或 Pin (M62)** | [`mitsuba_optimizer.py`](../../../python/synapse/recon/loop/mitsuba_optimizer.py) (`import fulgur_slang`), [`delight.py`](../../../python/synapse/recon/delight.py), [`decimate.py`](../../../python/synapse/recon/geometry/decimate.py), [`mesh.py`](../../../python/synapse/render_core/mesh.py), [`loader.py`](../../../python/synapse/models/loader.py), Track-A/B 批导出, [`gs_quantizer.py`](../../../python/synapse/recon/gs_quantizer.py) | `@aether//render_math/spherical_harmonics.h`, `@aether//third_party:meshoptimizer`, `@aether//io/{gltf,obj,fbx}_loader.h`, `@aether//core/hash.cc`；`` `../fulgur` `` `DifferentiableRasterResidualPass`, `FgppPackager`, `PickingPass`, `GaussianSplatPass::setGaussians`；`` `../caelum-core` `` `FGPPBatchSession` | `@aether` L2 SH / meshoptimizer / mesh IO / MD5 缺 pybind11 进 `aether_geo`；`fulgur` 缺 `diff_raster`、`readback_pin_r32u`、`FgppPackager` C-ABI 与 `GraphAssembler` 外部 3DGS SSBO Pin；`caelum` 缺 `FGPPBatchSession` pybind11 与 miss 像素规范 | **M62 (`PR-RU04 ~ RU08`)**：上游先落地 `@aether//python:aether_geo`、`fulgur` C-ABI/`_c_types` 与 `caelum::FGPPBatchSession` 绑定，再按 256B/swizzle 契约接线 `synapse` 并保留纯 Python Oracle |
| **结构性边界 (`SYNAPSE-ONLY`)** | [`rasterizer.py`](../../../python/synapse/render_core/rasterizer.py) CPU fallback, [`tracking.py`](../../../python/synapse/recon/tracking.py), [`multiview.py`](../../../python/synapse/recon/multiview.py), [`texture_extractor.py`](../../../python/synapse/recon/loop/texture_extractor.py), [`gltf_splat.py`](../../../python/synapse/recon/gltf_splat.py), [`usd_packager.py`](../../../python/synapse/recon/usd_packager.py), [`pyramid.py`](../../../python/synapse/render_core/pyramid.py), [`morphology.py`](../../../python/synapse/render_core/morphology.py), 业务层 (`adapters/`, `composite/`, `refine/`, `rsi/`, `training/`, `inspect/`, `bench/`) | `fulgur` `Backend.NULL` 无像素输出；`UsdSubsetComposer` 仅管 LIVRPS 覆盖层（无 `UsdSkel`）；`asset-viewer` 无 `.ply`；两引擎均无光流/PnP/TSDF/SPZ/生成适配器 | 职责正交，属于 Layer 2 互操作 SDK 与神经网络控制独占能力 | **M63 (`PR-RU09 ~ RU10`)**：锁定 `SYNAPSE-ONLY` 清单、清除精确行号过期引用、落地 `G-RU1 ~ G-RU6` 双轨门禁 |

---

## 2. M61–M63 分阶段架构、16+1 跨仓子 PR 调度与协同契约

### 2.1 全局跨仓依赖拓扑图 (Dependency DAG)

```mermaid
flowchart LR
    classDef m61 fill:#065f46,stroke:#10b981,color:#ecfdf5
    classDef m62up fill:#312e81,stroke:#6366f1,color:#eef2ff
    classDef m62dn fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef m63 fill:#7c2d12,stroke:#f97316,color:#fff7ed

    subgraph W54 ["Wave 54 - M61: 即插即用直接复用 (synapse)"]
        RU01["PR-RU01: fgpp.v1兼容 + prepare_datasets caelum探针"]:::m61
        RU02["PR-RU02: Cryptomatte entity_hash 对齐截断MD5"]:::m61
        RU03["PR-RU03: aether_metrics直连 + caelum/fulgur可选桥"]:::m61
    end

    subgraph W55 ["Wave 55 - M62: 上游绑定先行 -> synapse双轨去重接线"]
        RU04a["PR-RU04a (fulgur): DiffRaster C-ABI & Python"]:::m62up
        RU04b["PR-RU04b (synapse): 接入 diff_raster, 禁import fulgur_slang"]:::m62dn

        RU05a["PR-RU05a (aether): aether_geo绑定L2 SH与CryptoMD5"]:::m62up
        RU05b["PR-RU05b (synapse): delight.py委托原生SH"]:::m62dn
        RU05c["PR-RU05c (fulgur可选): SH头转发aether (PLAN-0105)"]:::m62up

        RU06a["PR-RU06a (aether): aether_geo绑定meshopt与mesh IO"]:::m62up
        RU06b["PR-RU06b (synapse): decimate/mesh/loader接入原生"]:::m62dn

        RU07a["PR-RU07a (fulgur): R32_UINT回读 + FgppPackager C-ABI"]:::m62up
        RU07b["PR-RU07b (caelum): FGPPBatchSession绑定 + miss/v1.0修补"]:::m62up
        RU07c["PR-RU07c (synapse): 进程内Track-A/B批导出"]:::m62dn

        RU08a["PR-RU08a (fulgur): GraphAssembler外部3DGS SSBO支持"]:::m62up
        RU08b["PR-RU08b (synapse): 256B打包器 + GPU预览后端"]:::m62dn
    end

    subgraph W56 ["Wave 56 - M63: 边界固化, 过期清理与双轨门禁封板"]
        RU09["PR-RU09: 清理精确过期引用与shim, 锁定SYNAPSE-ONLY"]:::m63
        RU10["PR-RU10: 双轨Parity矩阵与G-RU1~G-RU6反作弊门禁"]:::m63
    end

    RU04a --> RU04b
    RU05a --> RU05b
    RU05a --> RU05c
    RU02 --> RU05b
    RU06a --> RU06b
    RU01 & RU02 & RU03 --> RU07c
    RU07a & RU07b --> RU07c
    RU08a --> RU08b
    RU03 --> RU08b
    RU04b & RU05b & RU06b & RU07c & RU08b --> RU09
    RU09 --> RU10
```

### 2.2 16 必选 + 1 可选跨仓原子子 PR 排期矩阵

> 总工程量：**10 逻辑 PR（`PR-RU01 ~ PR-RU10`）**，拆分为 **16 项必选跨仓原子子 PR + 1 项可选清理子 PR（`PR-RU05c`）**（分布：`synapse` 10 个、`aether` 2 个、`fulgur` 3 必选 + 1 可选、`caelum-core` 1 个）。按 Wave 并发推进约 **7–9 个日历工作日**（串行总计约 **17.0 人日**）。

| 子 PR 编号 | 逻辑 PR | 里程碑 / Wave | 目标仓库 | Worktree 分支名 | 前置依赖 | 预估规模 | 工时 | 核心修改范围 |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **`PR-RU01`** | `PR-RU01` | M61 / W54 | `synapse` | `feat/ru01-caelum-track-a-fgpp` | `bdd11d4` | ~340 行 | 1.5d | `fgpp/{frame,io}.py`, `cli/_fgpp.py`, `scripts/prepare_datasets.py`, `` `tests/test_caelum_track_a_compat.py` `` |
| **`PR-RU02`** | `PR-RU02` | M61 / W54 | `synapse` | `fix/ru02-cryptomatte-hash-parity` | `bdd11d4` | ~170 行 | 0.5d | `render_core/rasterizer.py`, `tests/test_render_core.py` |
| **`PR-RU03`** | `PR-RU03` | M61 / W54 | `synapse` | `feat/ru03-upstream-metrics-and-aov-bridges` | `bdd11d4` | ~380 行 | 1.5d | `bridge/aether_bridge.py`, `` `bridge/{caelum,fulgur}_bridge.py` ``, `metrics/`, `style/`, `` `tests/test_upstream_bridges_m61.py` `` |
| **`PR-RU04a`** | `PR-RU04` | M62 / W55 | `fulgur` | `feat/ru04-c-api-diff-raster` | `44dfc22f` | ~280 行 | 1.0d | `bindings/c/{include/fulgur/c_api.h,src/}`, `bindings/python/fulgur/`, `tests/bindings/c_abi_symbols.golden.json` |
| **`PR-RU04b`** | `PR-RU04` | M62 / W55 | `synapse` | `feat/ru04-wire-fulgur-diff-raster` | `RU03`, `RU04a` | ~180 行 | 0.5d | `recon/loop/mitsuba_optimizer.py`, `` `bridge/fulgur_bridge.py` ``, `tests/` |
| **`PR-RU05a`** | `PR-RU05` | M62 / W55 | `aether` | `feat/ru05-python-sh-and-crypto-hash` | `f9154482` | ~240 行 | 1.0d | `python/{BUILD.bazel,bindings_geo_sh.cc,aether_geo.pyi,test_*}` |
| **`PR-RU05b`** | `PR-RU05` | M62 / W55 | `synapse` | `refactor/ru05-delight-native-sh` | `RU02`, `RU05a` | ~150 行 | 0.5d | `bridge/aether_bridge.py`, `recon/delight.py`, `render_core/rasterizer.py`, `tests/` |
| **`PR-RU05c`** | `PR-RU05` | M62 / W55 *(可选)* | `fulgur` | `refactor/ru05-dedup-fulgur-sh` | `RU05a` | ~-120 行 | 0.5d | `engine/renderer/{include,src}/.../spherical_harmonics.*`（对齐 `PLAN-0105`） |
| **`PR-RU06a`** | `PR-RU06` | M62 / W55 | `aether` | `feat/ru06-aether-geo-simplify-and-mesh-io` | `f9154482` | ~320 行 | 1.5d | `python/{BUILD.bazel,bindings_geo_io.cc,aether_geo.pyi,test_*}` |
| **`PR-RU06b`** | `PR-RU06` | M62 / W55 | `synapse` | `feat/ru06-wire-aether-simplify-and-mesh-loader` | `RU06a` | ~220 行 | 1.0d | `bridge/aether_bridge.py`, `recon/geometry/decimate.py`, `render_core/mesh.py`, `models/loader.py`, `tests/` |
| **`PR-RU07a`** | `PR-RU07` | M62 / W55 | `fulgur` | `feat/ru07-c-api-fgpp-export-and-r32u` | `44dfc22f` | ~280 行 | 1.0d | `bindings/c/`, `engine/renderer/fgpp/`, `bindings/python/fulgur/render_graph.py`, `c_abi_symbols.golden.json` |
| **`PR-RU07b`** | `PR-RU07` | M62 / W55 | `caelum-core` | `feat/ru07-bind-fgpp-batch-session` | `89cf1164` | ~240 行 | 1.0d | `csrc/bindings/`, `csrc/src/engine/fgpp_batch_session.cc`, `csrc/include/caelum/camera/fgpp_contract.h`, `caelum/` |
| **`PR-RU07c`** | `PR-RU07` | M62 / W55 | `synapse` | `feat/ru07-in-process-fgpp-batch-export` | `RU01..03`, `RU07a/b` | ~180 行 | 0.5d | `scripts/prepare_datasets.py`, `cli/_fgpp.py`, `` `bridge/{caelum,fulgur}_bridge.py` `` |
| **`PR-RU08a`** | `PR-RU08` | M62 / W55 | `fulgur` | `feat/ru08-gaussian-splat-external-ssbo` | `44dfc22f` | ~260 行 | 1.0d | `engine/renderer/src/graph_assembler_vfx.cc`, `bindings/c/`, `bindings/python/fulgur/`, `c_abi_symbols.golden.json` |
| **`PR-RU08b`** | `PR-RU08` | M62 / W55 | `synapse` | `feat/ru08-gs-quantizer-fulgur-gpu-preview` | `RU03`, `RU08a` | ~180 行 | 0.5d | `recon/gs_quantizer.py`, `` `bridge/fulgur_bridge.py` ``, `tests/` |
| **`PR-RU09`** | `PR-RU09` | M63 / W56 | `synapse` | `chore/ru09-cleanup-stale-refs-and-boundaries` | `RU04b..08b` | ~240 行 | 1.0d | `docs/{ARCHITECTURE,AUDIT_AND_ARCHITECTURE}.md`, `bridge/`, `inspect/`, `rsi/`, `generators/rasterizer.py` |
| **`PR-RU10`** | `PR-RU10` | M63 / W56 | `synapse` | `test/ru10-upstream-reuse-parity-gates` | `RU09` | ~360 行 | 1.5d | `` `tests/test_upstream_reuse_parity.py` ``, `docs/IMPLEMENTATION_PLAN.md` |

### 2.3 多仓协同与零破坏性演进协议

1. **叶目标集中导出原则（`RV-RU09`）**：`@aether` 侧所有新增 Python 能力（`cryptomatte_name_hash_u32`、L2 SH、`simplify_mesh`、`load_mesh`）一律编译入现有 `//python:aether_geo`（`aether_geo` 为 pybind11 叶目标，依赖 `//render_math`、`//io`、`//third_party:meshoptimizer` 无逆向循环风险），**严禁新增独立 `.so` 目标**，保证 `synapse` [`scripts/build_native.py`](../../../scripts/build_native.py) 与 [`.github/workflows/ci.yml`](../../../.github/workflows/ci.yml) 零修改即生效。
2. **`fulgur` C-ABI 符号门禁（`RV-RU10`）**：`` `../fulgur/bindings/c/fulgur_c.lds` `` 仅导出 `fulgur_*` 前缀符号；所有新增 C-ABI 函数必须以 `fulgur_` 开头，同步在 `` `bindings/python/fulgur/_c_types.py` `` 声明 `argtypes`/`restype`，并更新 `` `tests/bindings/c_abi_symbols.golden.json` `` 与对应导出测试。
3. **`synapse` 5-Tier DAG 约束（`RV-RU10`）**：[`tools/import_dag_guard.py`](../../../tools/import_dag_guard.py) 将 `bridge` 划为 **Tier 0** 且仅允许 `bridge/aether_bridge.py` 使用变量 `import_module`；因此新建的 `` `bridge/caelum_bridge.py` `` 与 `` `bridge/fulgur_bridge.py` `` 必须：
   - 仅在函数体内使用**常量字符串** `import caelum` / `import fulgur` 或 `importlib.import_module("caelum")`；
   - 仅依赖 Tier 0（`errors`, `fgpp`, `render_core`），禁止在模块顶层或运行期反向导入 `style`/`metrics`/`recon`/`bench`（Tier 1–3）。

---

## 3. M61 (Wave 54)：立即可用上游能力接入（`synapse` 单仓纯 Python 协同，零 C++ 阻塞）

<a id="pr-ru01"></a>
### `PR-RU01`: `fgpp.v1` ↔ `fgpp.v1.0` 全链兼容与 `prepare_datasets` 接入 `caelum` 真渲染探测
- **元信息**: 仓库 `synapse` · 分支 `feat/ru01-caelum-track-a-fgpp` · ~340 行 · 1.5d · 前置 `bdd11d4`
- **源码实证痛点 (`RV-RU01`)**:
  1. [`scripts/prepare_datasets.py`](../../../scripts/prepare_datasets.py#L11) docstring 引用了已下线模块 `caelum.camera.fgpp_exporter`，且 `_export_caelum_track_a_17f`（`L469-L666`）完全忽略 `caelum_repo` 直接用 NumPy 绘制双球。
  2. 核查 `` `../caelum-core/csrc/src/engine/engine_cpu.cc:186-188,330-331` `` 与 `` `path_tracer_region.cc:427-430` ``：`caelum.Engine.render()` 请求 `MaterialId` 时将整数索引写入 `AOVChannel::RoughnessMetallic` 的 `.R` 分量（`G=0`），**并非物理粗糙度/金属度**，且无 `prev_cam` 光流与 MD5 `Cryptomatte.ID`。真正完整写齐 15 通道的 C++ 类是 `FGPPBatchSession`（`` `fgpp_batch_session.cc:43-215` ``），目前尚未进 pybind11。
  3. 即使已有 `caelum` EXR/metadata 输出，`` `../caelum-core/csrc/include/caelum/camera/fgpp_contract.h:144-171` `` 生成的 `metadata.json` 与 `synapse` 存在四处协议差，导致 [`fgpp/frame.py`](../../../python/synapse/fgpp/frame.py#L451-L570)、[`fgpp/io.py`](../../../python/synapse/fgpp/io.py#L414) 与 [`cli/_fgpp.py`](../../../python/synapse/cli/_fgpp.py#L107-L125) 直接报错拒收。

- **Schema 兼容映射契约（`normalize_fgpp_metadata_dict`）**:

  | 字段 | `caelum` (`fgpp.v1`) 实出格式 | `synapse` (`fgpp.v1.0`) 权威期望 | `normalize_fgpp_metadata_dict` 转换规约 |
  | :--- | :--- | :--- | :--- |
  | `schema_version` | `"fgpp.v1"` | `"fgpp.v1.0"` | 接受 `"fgpp.v1"` 与 `"fgpp.v1.0"`，内存归一为 `"fgpp.v1.0"`（其他版本 fail-closed 抛 `ContractValidationError`） |
  | 序列级宽高/帧数 | 缺失 `resolution`/`width`/`height`/`fps`/`num_frames` | `resolution: [W, H]`, `num_frames`, `fps` | 从首个有宽高帧反推或由 [`fgpp/io.py`](../../../python/synapse/fgpp/io.py) 从首个 EXR `dataWindow` 回填；`num_frames = len(frames)` |
  | 逐帧 EXR 文件名 | `bakeSequence` 输出 `frame_0000.exr`（4 位且缺 `"file"` 键） | `frame_000000.exr`（6 位或显式 `"file"`） | 顺序探测：(1) `fr["file"]`（强制校验 `Path(fname).name == fname` 且不含 `..` 防路径穿越）→ (2) `frame_{idx:06d}.exr` → (3) `frame_{idx:04d}.exr` |
  | 外参矩阵 | `world_to_camera`（**row-major** 16 floats） | `view_matrix_col_major`（**col-major**） | 若无 `view_matrix_col_major` 且存在 `world_to_camera`，按 `np.asarray(m, float64).reshape(4, 4).T.reshape(-1)` 转置并经 `_validate_view_matrix_so3` |
  | 投影矩阵 | `projection_matrix`（**row-major** 16 floats） | `proj_matrix_col_major`（**col-major**） | 同上转置为 col-major；若 `width==0`，在 `import_fgpp` 读首张 EXR `dataWindow` 后用 `p00`/`p11`/`p02`/`p12` 重建 `(fx, fy, cx, cy)` |

- **精确改动清单**:
  1. [`python/synapse/fgpp/frame.py`](../../../python/synapse/fgpp/frame.py)：新增公开函数 `normalize_fgpp_metadata_dict(raw: dict[str, Any]) -> dict[str, Any]`，在 `FGPPSequence.load_metadata()` 中接入上述兼容转换；保持 `det(R)=1.0 ± 1e-5`、`||R^T R - I||_F <= 1e-5` 及坏矩阵 fail-closed 校验零松动。
  2. [`python/synapse/fgpp/io.py`](../../../python/synapse/fgpp/io.py)：抽出 `_resolve_frame_exr_path(input_dir: Path, frame_idx: int, explicit_file: str | None) -> Path`（防路径穿越 + 6 位/4 位探测）；当 `metadata.json` 缺失宽高（如 `caelum` `fgpp.v1`）时，在 `_read_exr_frame` 中用 `dataWindow` 宽高重算 `CameraParams` 内参 `(fx, fy, cx, cy)` 并回填 `frame.width`/`height`。
  3. [`python/synapse/cli/_fgpp.py`](../../../python/synapse/cli/_fgpp.py)：在 `_cmd_fgpp_validate` 中调用 `normalize_fgpp_metadata_dict`（允许校验合规 `caelum` `fgpp.v1` 输出），避免合法目录被版本字符串误杀。
  4. [`scripts/prepare_datasets.py`](../../../scripts/prepare_datasets.py)：
     - 清除第 11 行失效的 `caelum.camera.fgpp_exporter` 文档字符串；
     - 新增 CLI 参数 `--require-real-caelum`（缺失 `caelum` 或渲染失败时立即以退出码 `30` / `50` 终止，禁止悄悄走 NumPy 合成）；
     - 重构 `_export_caelum_track_a_17f` 为清晰三档探测：
       - **Tier A1 (首选，待 `PR-RU07b` 落地自动激活)**：探测 `hasattr(caelum, "FGPPBatchSession")`，用 17 帧 Cornell Spheres 构建 `caelum.Scene` 并同时调用 `FGPPBatchSession`（写 15ch EXR）与 `caelum.Engine`（写 `beauty_%06d.exr`），标 `provenance = "caelum_path_tracer"`；
       - **Tier A2 (M61 立即可用过渡路径，需启用 `--allow-hybrid-caelum-fgpp` 或默认可用)**：当仅有 `caelum.Engine` 时，构建真实 Cornell Spheres 场景运行路径追踪导出真 `beauty_%06d.exr` 与有效 `Albedo`/`Normal`/`Depth`/`DirectRadiance` AOV，其余 `RoughnessMetallic`/`MotionVector`/`Cryptomatte.ID` 由同场景几何参数解析填充（**严禁把 `MaterialId` 错填进 `RoughnessMetallic`**），标 `provenance = "caelum_engine_beauty_hybrid_fgpp"`（若开启 `--require-real-caelum` 要求全真 15ch 时可配 `--require-full-caelum-fgpp` 退 `50`）；
       - **Tier A3 (零依赖兜底)**：无 `caelum` 且未传 `--require-real-caelum` 时保留现行 NumPy 双球参照并诚实标 `provenance = "synthetic_track_a_reference"`。
  5. 新增 `` `tests/test_caelum_track_a_compat.py` ``：覆盖 `fgpp.v1` row-major 元数据 + `frame_0000.exr`（含路径穿越负测 `../evil.exr`）无损导入、`synapse fgpp validate` 通过、`_export_caelum_track_a_17f` `--require-real-caelum` 无 `caelum` 时 fail-closed 退非零；若环境安装 `caelum` 则额外实跑 `Engine` 烟测验证非零 Beauty + `import_fgpp(..., strict=True)`。
- **验收命令**: `pytest tests/test_caelum_track_a_compat.py tests/test_fgpp_contract.py tests/test_fgpp_io.py -v`
- **防静默失败三问**: `--require-real-caelum` 缺失引擎必败；`RoughnessMetallic` 在任何路径不得读入整数 `MaterialId`；`provenance` 字段严格区分 `"caelum_path_tracer"` / `"caelum_engine_beauty_hybrid_fgpp"` / `"synthetic_track_a_reference"`。

<a id="pr-ru02"></a>
### `PR-RU02`: Cryptomatte 名称哈希统一对齐 `@aether//core` & `caelum`（截断 MD5）
- **元信息**: 仓库 `synapse` · 分支 `fix/ru02-cryptomatte-hash-parity` · ~170 行 · 0.5d · 前置 `bdd11d4`
- **源码实证痛点 (`RV-RU08`)**:
  - [`render_core/rasterizer.py`](../../../python/synapse/render_core/rasterizer.py#L35-L150) 当前使用 `_murmurhash3_32`（seed=0），与 `` `../aether/core/src/hash.cc:98-115` ``（`aether::core::cryptomatteNameHash`）及 `` `../caelum-core/csrc/bindings/py_secondary_integrators.cc:485-488` `` 导出的 `cryptomatte_name_hash` 不一致。
  - **关键类型陷阱**：C++ `cryptomatteNameHash` 返回 `f32`（将 `u32` `memcpy` 进 `float`）；Python 侧接收的是 IEEE-754 单精度对应的 Python `float`，若误调 `int(f_val)` 将破坏 ID！必须用 `struct.unpack("<I", struct.pack("<f", f_val))[0]` 还原 `uint32` 位模式。
  - 核对 `hash.cc:105-110`：当 `exponent == 0xFF` 时清 bit 23（变非 NaN/Inf），当 `exponent == 0x00` 时置 bit 23（变正规 float32）——**因此 bit 23-30 必不为全 0，结果 `uint32` 恒非 `0`**。
  - 跨轨边界说明：`fulgur` `PickingPass`（`` `picking_pass.h:80` ``）当前写入 1-based ECS `g_EntityId`（与名称 MD5 哈希属不同命名空间），本文档显式记录该边界不混同。
- **Exact Python 参考实现（与 `aether/core/src/hash.cc:98-115` 比特级等价）**:
  ```python
  digest = hashlib.md5(name.encode("utf-8")).digest()
  h = struct.unpack_from("<I", digest, 0)[0]
  exponent = (h >> 23) & 0xFF
  if exponent == 0xFF:
      h &= ~(1 << 23)
  elif exponent == 0x00:
      h |= 1 << 23
  ```
- **精确改动清单**:
  1. 在 [`python/synapse/render_core/rasterizer.py`](../../../python/synapse/render_core/rasterizer.py)：
     - 新增 `_cryptomatte_md5_hash_u32(name: str) -> int` 并作为 `entity_hash(name: str)` 默认实现；
     - 优先级委托探测：若已构建 `aether_geo.cryptomatte_name_hash_u32`（`PR-RU05a` 落地后）直接返回；否则若存在 `caelum._native`（或 `caelum`）的 `cryptomatte_name_hash`，经 `struct.unpack("<I", struct.pack("<f", float_id))[0]` 转换（在测试/对比路径互验）；否则走零依赖 `hashlib.md5` 实现（注：为兼容旧私有工具或测试按需保留 `_murmurhash3_32` 但从 `entity_hash` 主路径移除并标注仅作 legacy）。
  2. 同步迁移 [`tests/test_render_core.py`](../../../tests/test_render_core.py#L169-L196) `test_entity_hash_golden_values` 黄金断言（从 MurmurHash3 迁移至 Psyop MD5 截断参考向量，覆盖 `""`、`b"hello"`、`"ObjectA"`、`"hero_character"`、Unicode `"材质A"` 及 `exponent in {0x00, 0xFF}` 边界用例，断言 `h != 0` 且 `math.isfinite(struct.unpack("<f", struct.pack("<I", h))[0])`）。
  3. 验证 [`tests/test_cross_repo_contracts.py`](../../../tests/test_cross_repo_contracts.py#L419) 与 [`scripts/prepare_datasets.py`](../../../scripts/prepare_datasets.py) 无硬编码旧 Murmur 魔数断裂。
- **验收命令**: `pytest tests/test_render_core.py tests/test_cross_repo_contracts.py -v`
- **防静默失败三问**: 与 `aether::core::cryptomatteNameHash` / `caelum.cryptomatte_name_hash` 在 ASCII、空串、中文与指数边界输入上 **100% 比特一致**。

<a id="pr-ru03"></a>
### `PR-RU03`: Layer-0 直连 `aether_metrics` 扩展指标 + 可选 `caelum` 诊断/OCIO 与 `fulgur` RenderGraph AOV 桥
- **元信息**: 仓库 `synapse` · 分支 `feat/ru03-upstream-metrics-and-aov-bridges` · ~380 行 · 1.5d · 前置 `bdd11d4`
- **源码实证痛点 (`RV-RU04`, `RV-RU10`)**:
  - `caelum.metrics` 基础指标本就调 `@aether//metrics`，而 `aether_metrics`（`` `../aether/python/aether_metrics.pyi:195-305` ``）已直接暴露 `compute_flip`、`compute_flip_detailed`、`compute_tiled_psnr`、`generate_heatmap`、`compare_hdr_frames(tonemap="aces_1_3")`、`color.tonemap_image`、`color.linear_to_acescg`/`acescg_to_linear`。因此基础 HDR/FLIP/Heatmap/Tonemap **严禁经 `caelum` 二次绕转**。
  - `caelum` 独有的高级渲染诊断是 `` `_caelum_core.metrics` ``（`` `caelum/metrics.py:423-482` ``：`compute_hdr_flip`、`decompose_noise_and_bias`、`compute_outlier_clipped_relmse`）与 `` `caelum.color.OcioProcessor` ``（PyOpenColorIO ACES v1.3）。
  - `fulgur` 的 `` `RenderGraph.readback_aov_ex(AovKind.*)` ``（`` `bindings/python/fulgur/render_graph.py:631-688` ``）需要真实 GPU / Lavapipe 后端；传入 `Backend.NULL`（`int == 3`）不会产生像素却可能伪造成功。
- **精确改动清单**:
  1. **Layer 0 直连扩充 ([`python/synapse/bridge/aether_bridge.py`](../../../python/synapse/bridge/aether_bridge.py))**：新增懒加载包装器 `native_compute_flip`、`native_compute_tiled_psnr`、`native_generate_heatmap`、`native_compare_hdr_frames`、`native_tonemap_image`、`native_linear_to_acescg`、`native_acescg_to_linear`（全部对 `aether_metrics` 做 `hasattr` 探测，零 `caelum` 依赖）。
  2. **可选 `caelum` 桥 (`` `python/synapse/bridge/caelum_bridge.py` ``，Tier 0)**：使用常量字符串懒加载 `caelum`，仅暴露 `has_caelum()`、`compute_caelum_hdr_flip`、`decompose_caelum_noise_and_bias`、`compute_caelum_outlier_clipped_relmse`、`apply_ocio_transform(img, src, dst)`（OCIO 优先直接用 `PyOpenColorIO` 或 `caelum.color.OcioProcessor`；缺失且 `strict=True` 时抛 `BackendUnavailableError(exit 30)`）。同步在 [`metrics/image_quality.py`](../../../python/synapse/metrics/image_quality.py) 与 [`style/aces_color.py`](../../../python/synapse/style/aces_color.py) 接入可选诊断与参考级 OCIO 对照入口。
  3. **可选 `fulgur` AOV 桥 (`` `python/synapse/bridge/fulgur_bridge.py` ``，Tier 0)**：实现 `FulgurHeadlessAovProvider` 封装 `fulgur.Device(backend=...)` + `RenderGraph.readback_aov_ex(...)`；构造时若 `int(backend) == 3` (`Backend.NULL`) 或缺失真实驱动，立即抛出 `BackendUnavailableError(exit 30)` 并指明需 `VULKAN` (含 Lavapipe) / `METAL` / `D3D12` / `WEBGPU`。
  4. 新增 `` `tests/test_upstream_bridges_m61.py` ``：用 Mock 校验 `Backend.NULL` 强拒（exit 30）、OCIO/caelum 缺失 fail-closed、常量字符串懒加载满足 [`import_dag_guard.py`](../../../tools/import_dag_guard.py) 且 `import synapse` 零隐式加载上游模块；若环境存在 `aether_metrics` 则验证 `native_compute_flip` / `native_linear_to_acescg` 数值一致性。
- **验收命令**: `python tools/import_dag_guard.py --check && pytest tests/test_upstream_bridges_m61.py tests/test_metrics_image_quality.py tests/test_style.py -v`
- **防静默失败三问**: `Backend.NULL` 绝不放行或返回全零数组；基础 FLIP/Heatmap/ACEScg 直连 `@aether`，零 `caelum` 绕层；`import synapse` 冷启动不引入 `fulgur`/`caelum`。

---

## 4. M62 (Wave 55)：跨仓 C++ / C-ABI / pybind11 绑定补齐与双轨去重收口

<a id="pr-ru04"></a>
### `PR-RU04`: 落地 `fulgur` 可微光栅残差 Pass C-ABI/Python 并消灭 `import fulgur_slang`
- **元信息**:
  - **`PR-RU04a` (`fulgur`)**: 分支 `feat/ru04-c-api-diff-raster` · ~280 行 · 1.0d · 前置 `44dfc22f`
  - **`PR-RU04b` (`synapse`)**: 分支 `feat/ru04-wire-fulgur-diff-raster` · ~180 行 · 0.5d · 前置 `PR-RU03`, `PR-RU04a`
- **源码实证痛点 (`RV-RU07`, `RV-RU10`)**:
  - [`mitsuba_optimizer.py`](../../../python/synapse/recon/loop/mitsuba_optimizer.py#L587-L680) 试图 `import fulgur_slang`，该模块在 `fulgur` 全仓不存在；真实实现 `` `DifferentiableRasterResidualPass` ``（`` `../fulgur/engine/renderer/src/passes/diff_raster_residual_pass.cc:142-243` ``）仅在 C++ 层，且当前实为 CPU `f64` Lambertian 反向传播（`config.enabled == false` 返回空向量，`usedSlangKernel` 恒 `false`；`compileSlangKernel` 仅将 `diff_raster_residual_pass.slang` 编译为 SPIR-V）。
- **精确改动清单**:
  1. **`PR-RU04a` (`fulgur` PR)**：
     - 在 `` `bindings/c/include/fulgur/c_api.h` `` 定义 `FulgurDiffRasterConfig`、`FulgurDiffRasterResult`（含 `float* out_albedo_rgb`, `float* out_albedo_grad`, `uint32_t albedo_float_count`, `float loss`, `float psnr_before_db`, `float psnr_db`, `uint32_t iterations_run`, `uint8_t converged`, `uint8_t used_slang_kernel`），新增：
       - `fulgur_diff_raster_evaluate_albedo_grad(...)`
       - `fulgur_diff_raster_optimize_albedo(...)`（内部强制置 `cfg.enabled = true`，否则返回空输出）
       - `fulgur_diff_raster_free_result(FulgurDiffRasterResult*)`
       - `fulgur_diff_raster_compile_slang_kernel(const char* shader_root, char* out_diag, size_t cap)`
     - 新增 `` `bindings/c/src/c_api_diff_raster.cc` `` 与 Python 包装 `` `bindings/python/fulgur/diff_raster.py` ``（导出 `evaluate_albedo_grad`, `optimize_albedo`, `is_slang_compiler_available`），更新 `` `bindings/python/fulgur/_c_types.py` ``、`` `__init__.py` `` 与 `` `tests/bindings/c_abi_symbols.golden.json` ``。
     - 严禁伪造 `used_slang_kernel = 1`：仅当真正执行了 GPU Slang Compute 内核时置 `1`，CPU `f64` 求解路径诚实返回 `0`。
  2. **`PR-RU04b` (`synapse` PR)**：
     - 在 `` `python/synapse/bridge/fulgur_bridge.py` `` 新增 `get_fulgur_diff_raster()` 与 `optimize_albedo_via_fulgur(...)`；
     - 重构 [`python/synapse/recon/loop/mitsuba_optimizer.py`](../../../python/synapse/recon/loop/mitsuba_optimizer.py)：删除 `_probe_fulgur_slang_module()` 与全部 `import fulgur_slang`；`FulgurSlangADRendererAdapter` 自动探测 `fulgur.diff_raster`（支持全自动 `optimize_albedo()` 快速通道与测试注入的 `slang_backend` `render_and_grad`/callable 接口）；在 `InverseOptimResult` 元数据记录真实 `execution_device`（`"cpu_cpp_f64"` / `"slang_gpu_spirv"` / `"injected_mock"`），**保持 CLI 与 [`tests/test_m47_m48_twin_and_3dgs.py`](../../../tests/test_m47_m48_twin_and_3dgs.py) 的 `renderer_backend="fulgur_slang_ad"` 选项向后兼容**；`strict_backend=True` 且 `fulgur.diff_raster` 缺失时报 `BackendUnavailableError(exit 30)`。
- **验收命令**: `fulgur`: `bazel test //tests/bindings:... //tests:test_diff_raster_residual_pass`; `synapse`: `pytest tests/test_m47_m48_twin_and_3dgs.py tests/test_recon_closed_loop_e2e.py -v`（Lambertian 多视角合成测试 PSNR 提升 `>= 6 dB` 且与 `AnalyticUVInverseOptimizer` 差距 `<= 1.0 dB`）。
- **防静默失败三问**: 无 `import fulgur_slang`；`strict_backend=True` 缺库报 `30`；`usedSlangKernel` 与 `execution_device` 诚实透传。

<a id="pr-ru05"></a>
### `PR-RU05`: `@aether//render_math` L2 SH & MD5 Cryptomatte 暴露至 `aether_geo`，接入 `delight.py` 委托
- **元信息**:
  - **`PR-RU05a` (`aether`)**: 分支 `feat/ru05-python-sh-and-crypto-hash` · ~240 行 · 1.0d · 前置 `f9154482`
  - **`PR-RU05b` (`synapse`)**: 分支 `refactor/ru05-delight-native-sh` · ~150 行 · 0.5d · 前置 `PR-RU02`, `PR-RU05a`
  - **`PR-RU05c` (`fulgur` 可选)**: 分支 `refactor/ru05-dedup-fulgur-sh` · ~-120 行 · 0.5d · 前置 `PR-RU05a`（对齐 `fulgur` `PLAN-0105`）
- **源码实证痛点 (`RV-RU02`, `RV-RU08`, `RV-RU09`)**:
  - `@aether//render_math`（`` `../aether/render_math/include/aether/render_math/spherical_harmonics.h` ``）早已实现 `projectDirectionToSH`, `evaluateSH`, `rotateSH`, `convolveSH`, `evaluateIrradianceSH` 且 9 项基函数符号/顺序（`[Y00, Y1-1=y, Y10=z, Y1+1=x, Y2-2=xy, Y2-1=yz, Y20=3z^2-1, Y2+1=xz, Y2+2=x^2-y^2]`）与 [`delight.py`](../../../python/synapse/recon/delight.py#L45-L62) **100% 对齐**；`fulgur` 同名头文件正待按 `PLAN-0105` 退役。
  - [`delight.py`](../../../python/synapse/recon/delight.py#L46-L50) 当前 `c0..c4` 仅为 6 位小数近似，易与 C++ `float32` 基函数产生 `~1e-6` 截断差。
- **精确改动清单**:
  1. **`PR-RU05a` (`aether` PR)**：
     - 在 `` `python/BUILD.bazel` `` 为 `aether_geo` 增加 `//render_math` 依赖并加入 `` `bindings_geo_sh.cc` ``（在 `bindings_geo.cc` 注册初始化函数）；
     - 暴露向量化 pybind11 函数（使用零拷贝 NumPy buffer 输入输出）：
       - `evaluate_sh_basis_batch(normals: buffer) -> _GeoFloat64Array`（任意 `(..., 3)` → `(..., 9)`）
       - `evaluate_sh_irradiance_batch(sh_coeffs: buffer, normals: buffer) -> _GeoFloat64Array`（`sh_coeffs (9, 3)` + `normals (N, 3)` → `(N, 3)`，调用 `evaluateIrradianceSH`）
       - `rotate_sh(sh: buffer, rotation: buffer) -> _GeoFloat32Array`（`(9,)` + `(3, 3)` row-major 转 `Mat3` col-major 调 `rotateSH`）
       - `convolve_sh(sh: buffer, zonal: Sequence[float]) -> _GeoFloat32Array` / `sh_norm(sh: buffer) -> float`
       - `cryptomatte_name_hash_u32(name: str) -> int`（直调 `aether::core::cryptomatteNameHash` 并 `memcpy` 为 `uint32_t`，统一 Layer 0 Python SSOT）
     - 同步更新 `` `python/aether_geo.pyi` `` 与 `` `python/test_aether_sh_bindings.py` ``。
  2. **`PR-RU05b` (`synapse` PR)**：
     - 在 [`python/synapse/bridge/aether_bridge.py`](../../../python/synapse/bridge/aether_bridge.py) 注册 `native_evaluate_sh_basis`、`native_evaluate_sh_irradiance`、`native_rotate_sh`、`native_cryptomatte_name_hash_u32`（均通过 `hasattr` 探测保证兼容旧版 `aether_geo`）；
     - 更新 [`python/synapse/recon/delight.py`](../../../python/synapse/recon/delight.py)：移除过时 docstring `TODO`（`L7-L16`），将 Python Oracle `c0..c4` 升级为精确公式（`1/(2*sqrt(pi))` 等），`evaluate_spherical_harmonics_basis` 优先委托 `native_evaluate_sh_basis`，NumPy 实现收编为 Oracle fallback；
     - 更新 [`python/synapse/render_core/rasterizer.py`](../../../python/synapse/render_core/rasterizer.py) `entity_hash` 优先委托 `native_cryptomatte_name_hash_u32`。
  3. **`PR-RU05c` (`fulgur` 可选清理 PR)**：将 `` `engine/renderer/include/fulgur/renderer/spherical_harmonics.h` `` 改为薄转发至 `aether::render_math`，删除重复实现 `` `spherical_harmonics.cc` ``，协同收口 `PLAN-0105`。
- **验收命令**: `aether`: `bazel test //python:test_aether_sh_bindings`; `synapse`: `pytest tests/test_recon_delight*.py tests/test_render_core.py -v`（SH 基函数误差 `atol=1e-5`、`rotateSH` 能量守恒 `|norm_rot - norm_orig| <= 1e-5`）。
- **防静默失败三问**: 删除 `delight.py` 过时 TODO；原生与 NumPy SH 误差通过量化断言；无新 `.so` 增建。

<a id="pr-ru06"></a>
### `PR-RU06`: 在 `@aether//python:aether_geo` 暴露 `meshoptimizer` QEM 简化与 `aether::io` 多格式网格加载
- **元信息**:
  - **`PR-RU06a` (`aether`)**: 分支 `feat/ru06-aether-geo-simplify-and-mesh-io` · ~320 行 · 1.5d · 前置 `f9154482`
  - **`PR-RU06b` (`synapse`)**: 分支 `feat/ru06-wire-aether-simplify-and-mesh-loader` · ~220 行 · 1.0d · 前置 `PR-RU06a`
- **源码实证痛点 (`RV-RU03`, `RV-RU09`)**:
  - `meshoptimizer`（`` `../aether/third_party/meshoptimizer.BUILD` ``）与多格式加载器 `` `aether::io::{GltfLoader, ObjLoader, FbxLoader}` ``（`` `../aether/io/include/aether/io/*.h` ``）均已在 Layer 0 `@aether` 落地；把 `PR-RU06` 放 `fulgur` 会强迫无 GPU 节点依赖重型 `libfulgur_c.so`。
  - **关键实现陷阱**：`meshopt_simplify()` 仅重写 `indices` 数组而不压缩未引用顶点，若直接返回未紧缩顶点数组会造成孤立顶点污染欧拉数 $\chi$ 与后续拓扑校验！因此绑定层**必须**紧接着执行 `meshopt_optimizeVertexFetchRemap()` 重映射与零面积退化三角面剔除。
- **精确改动清单**:
  1. **`PR-RU06a` (`aether` PR)**：
     - 在 `` `python/BUILD.bazel` `` 为 `aether_geo` 增加 `//io` 与 `//third_party:meshoptimizer` 依赖，新增 `` `bindings_geo_io.cc` ``：
       - `simplify_mesh(vertices, faces, target_faces, target_error=1e-2, lock_border=True) -> dict`：校验 `target_faces >= 4` 与有效三角索引，调用 `meshopt_simplify`（`lock_border` 时传 `meshopt_SimplifyLockBorder`），随即调 `meshopt_optimizeVertexFetchRemap` 紧缩顶点与重排索引、过滤退化索引 `(a==b || b==c || c==a)`，返回 `{"vertices": (V',3) f32, "faces": (F',3) i32, "result_error": float}`；
       - `load_mesh(path: str) -> dict`：按扩展名（`.gltf`/`.glb` → `GltfLoader::load`, `.obj` → `ObjLoader::load`, `.fbx` → `FbxLoader::load`）调度，文件不存在/损坏抛 `OSError`/`ValueError`，返回 `vertices (V,3) f32`, `faces (F,3) i32`, `normals (V,3) f32`, `uvs (V,2) f32 | None`, `bounds ((3,), (3,))`。
     - 更新 `` `python/aether_geo.pyi` `` 与单元测试。
  2. **`PR-RU06b` (`synapse` PR)**：
     - 在 [`python/synapse/bridge/aether_bridge.py`](../../../python/synapse/bridge/aether_bridge.py) 新增 `native_simplify_mesh` 与 `native_load_mesh`；
     - 更新 [`python/synapse/recon/geometry/decimate.py`](../../../python/synapse/recon/geometry/decimate.py)：新增 `decimate_mesh(..., backend: Literal["auto", "native", "python"] = "auto")` fast-path（保留 `_qem_decimate` 为零依赖参考 Oracle，原生输出必经流形与零退化面检查）；
     - 更新 [`python/synapse/render_core/mesh.py`](../../../python/synapse/render_core/mesh.py) 与 [`python/synapse/models/loader.py`](../../../python/synapse/models/loader.py)：当 `native_load_mesh` 可用时优先用零 `trimesh` 依赖的原生加载器加载 `.gltf`/`.glb`/`.obj`/`.fbx`（保留 `topology_vertices`/`topology_faces` 构造与纯 Python `load_obj` / `trimesh` fallback）。
- **验收命令**: `aether`: `bazel test //python:all`; `synapse`: `pytest tests/test_geometry_tier0.py tests/test_geometry_oracle_parity.py -v`（输出无孤立顶点、0 退化面、水密流形通过、简化后 Chamfer 差异 `<= 5%` bbox 对角线）。
- **防静默失败三问**: 原生输出无未引用孤立顶点；`target_faces` 不满足时不得产生负索引或 NaN 坐标；`load_mesh` 对缺失文件显式抛错。

<a id="pr-ru07"></a>
### `PR-RU07`: 补齐 `fulgur` `R32_UINT` + `FgppPackager` C-ABI 与 `caelum::FGPPBatchSession` 绑定，实现进程内 FGPP 批导出
- **元信息**:
  - **`PR-RU07a` (`fulgur`)**: 分支 `feat/ru07-c-api-fgpp-export-and-r32u` · ~280 行 · 1.0d · 前置 `44dfc22f`
  - **`PR-RU07b` (`caelum-core`)**: 分支 `feat/ru07-bind-fgpp-batch-session` · ~240 行 · 1.0d · 前置 `89cf1164`
  - **`PR-RU07c` (`synapse`)**: 分支 `feat/ru07-in-process-fgpp-batch-export` · ~180 行 · 0.5d · 前置 `PR-RU01..03`, `PR-RU07a`, `PR-RU07b`
- **源码实证痛点 (`RV-RU01`, `RV-RU05`, `RV-RU10`)**:
  - `fulgur_render_graph_readback_aov_ex` 经 `RGBA32F` 读取整数通道会造成 `R32_UINT` 精度截断，且 `PickingPass` 的 `Editor_PickingEntityId` 缺乏保活副作用 Pass 时会被 `RenderGraph::compile()` 裁剪；`FgppPackager`（`` `fgpp_packager.cc:372-528` ``）已完整写出 `fgpp.v1.0` + `frame_%06d.exr`，但仅在 C++ 层。
  - `caelum::FGPPBatchSession`（`` `fgpp_batch_session.cc:138-254` ``）未入 pybind11，且 miss 像素未填 `depth=far_clip` / `world_normal=(0,1,0)`（会导致 `synapse` 严格校验报错），且输出 `"fgpp.v1"` / 4 位文件名。
- **精确改动清单**:
  1. **`PR-RU07a` (`fulgur` PR)**：
     - 在 `` `bindings/c/include/fulgur/c_api.h` `` 与 `` `bindings/c/src/c_api_render_graph.cc` `` 新增：
       - `FULGUR_AOV_CRYPTOMATTE_ID = 9`（枚举扩展，供高层查询；明确文档注明不可走 float32 `readback_aov_ex`，必须调下面的无损整数接口）；
       - `fulgur_render_graph_readback_pin_r32u(FulgurRenderGraph graph, FulgurDevice device, const char* pin_name, uint32_t* out_r32u, size_t elem_count, uint32_t* out_w, uint32_t* out_h)`（底层调 `readbackTextureRaw` 按原始 4B/px 无损拷贝 `uint32_t`）；
       - 在 `GraphAssembler` / `FgppExport` 装配开关启用时自动注册 `FgppCryptomatteKeepAlive` 副作用 Pass，防止 `PickingPass` 纹理被死代码裁剪；
       - 定义 `FulgurFgppCameraParams` C 结构体，暴露 `fulgur_render_graph_export_fgpp_frame(graph, device, const FulgurFgppCameraParams* cam, const char* exr_path)` 与 `fulgur_fgpp_write_metadata(const FulgurFgppCameraParams* frames, size_t count, uint32_t width, uint32_t height, double fps, const char* output_dir)`（直接复用 `FgppExportPass` + `FgppPackager`）。
     - 在 `` `bindings/python/fulgur/` `` 暴露 `RenderGraph.readback_pin_r32u`、`export_fgpp_frame`、`write_fgpp_metadata`，更新 `` `tests/bindings/c_abi_symbols.golden.json` ``。
  2. **`PR-RU07b` (`caelum-core` PR)**：
     - 在 `` `csrc/bindings/` ``（如 `py_scene_engine.cc`）绑定 `FGPPBatchConfig` 与 `FGPPBatchSession`（`render_frame`, `bake_sequence`, `compute_primitive_crypto_id`），在 `caelum/__init__.py` 懒导出 `FGPPBatchConfig` & `FGPPBatchSession`；
     - 修复 `` `csrc/src/engine/fgpp_batch_session.cc:138-141` ``：miss 像素写入 `depth = config_.far_clip` 与 `world_normal = (0.0f, 1.0f, 0.0f)`，对齐 [`WIRE_CONTRACTS.md`](../../WIRE_CONTRACTS.md) §1.1 契约；
     - 在 `` `fgpp_contract.h` `` / `bakeSequence` 增加 `fgpp.v1.0` 完整输出支持（含 `width`, `height`, `resolution`, `fps`, `num_frames`, `total_frames`, `view_matrix_col_major`, `proj_matrix_col_major`, `frame_%06zu.exr`），保留对旧 `fgpp.v1` 消费者的向后兼容。
  3. **`PR-RU07c` (`synapse` PR)**：
     - 更新 [`scripts/prepare_datasets.py`](../../../scripts/prepare_datasets.py) 与 `` `bridge/{caelum,fulgur}_bridge.py` ``：Track-A 优先走进程内 `caelum.FGPPBatchSession` + `Engine` Beauty GT（`provenance="caelum_path_tracer"`）；Track-B 优先走进程内 `fulgur.RenderGraph.export_fgpp_frame`（保留 `102-pbr-direct` 子进程与 `SoftwareRasterizer` 显式兜底）；在 [`cli/_fgpp.py`](../../../python/synapse/cli/_fgpp.py) 可选支持直接触发进程内导出验证。
- **验收命令**: `fulgur`: `bazel test //tests:test_fgpp_export //tests/bindings:...`; `caelum-core`: `bazel test //csrc/tests:test_engine_dispatch_features`; `synapse`: `python scripts/prepare_datasets.py --require-real-caelum && synapse fgpp validate <dir> --check-exr`。
- **防静默失败三问**: `Cryptomatte.ID` 全程 `uint32_t` 零 float32 截断；miss 像素无 `depth=0` 或零向量法线；`import_fgpp(..., strict=True)` 与 `wire_guard --require-aether --require-style` 全绿。

<a id="pr-ru08"></a>
### `PR-RU08`: `fulgur` `GaussianSplatPass` 外部 SSBO 注入与 `gs_quantizer` 256B 打包器 + GPU 预览
- **元信息**:
  - **`PR-RU08a` (`fulgur`)**: 分支 `feat/ru08-gaussian-splat-external-ssbo` · ~260 行 · 1.0d · 前置 `44dfc22f`
  - **`PR-RU08b` (`synapse`)**: 分支 `feat/ru08-gs-quantizer-fulgur-gpu-preview` · ~180 行 · 0.5d · 前置 `PR-RU03`, `PR-RU08a`
- **源码实证痛点 (`RV-RU06`)**:
  - `` `../fulgur/engine/renderer/include/fulgur/renderer/passes/gaussian_splat_pass.h:121` `` 实为 `setGaussians(rhi::BufferHandle gpuBuffer, u32 pointCount)`（非 `bindExternalGaussians`），在 `` `graph_assembler_vfx.cc:1036-1076` `` 未接入外部 SSBO 绑定；
  - 内存布局存在两大致命错位（如直接强转会渲染出随机旋转和错乱色彩）：
    1. **四元数序**：[`gs_quantizer.py`](../../../python/synapse/recon/gs_quantizer.py#L46) 为 `(w, x, y, z)`，而 `GaussianSplatPoint.rotation`（`gaussian_splat_pass.h:40`）为 `(x, y, z, w)`；
    2. **SH 布局**：`gs_quantizer` `sh_dc (N, 3)` + `sh_rest (N, K, 3)` 为通道交错，而 `GaussianSplatPoint.sh[12]`（`gaussian_splat_pass.h:41`）为 **48 floats 通道优先**（`R[0..15]`, `G[0..15]`, `B[0..15]`，共 12×`Vec4`）。
- **精确 256 B/splat 二进制打包契约 (`pack_fulgur_gaussian_splat_points`)**:

  | 字节偏移 | C++ 字段 (`GaussianSplatPoint`) | 数据类型 | `GaussianSplatCloud` 源与变换规则 |
  | :---: | :--- | :---: | :--- |
  | `0..15` | `Vec4 positionOpacity` | `4×f32` | `xyz (N,3)` + `opacities (N,1)` |
  | `16..31` | `Vec4 scalePad` | `4×f32` | `scales (N,3)` + `0.0` |
  | `32..47` | `Vec4 rotation` | `4×f32` | **`rotations[:, [1, 2, 3, 0]]`**（`(w,x,y,z) → (x,y,z,w)`） |
  | `48..239` | `Vec4 sh[12]` (48 floats) | `48×f32` | **通道优先**：每通道 16 floats，第 0 项为 `sh_dc[:, ch]`，第 `1..min(K,15)` 项为 `sh_rest[:, :15, ch]`，余填 `0.0` |
  | `240..255` | `Vec4 pad` | `4×f32` | 全 `0.0f` |

- **精确改动清单**:
  1. **`PR-RU08a` (`fulgur` PR)**：
     - 在 `` `engine/renderer/src/graph_assembler_vfx.cc:1036-1076` `` 支持从外部注册表中读取注入的 `rhi::BufferHandle` 与 `pointCount`，当非空时调用 `pass->setGaussians(buf, count)` 并跳过过程式点云生成；
     - 在 `` `bindings/c/` `` 新增 `fulgur_render_graph_bind_external_gaussians(FulgurRenderGraph graph, const char* pass_id, FulgurBuffer buffer, uint32_t point_count)`；在 `` `bindings/python/fulgur/render_graph.py` `` 暴露 `bind_external_gaussians(...)`，并更新 `` `tests/bindings/c_abi_symbols.golden.json` ``。
  2. **`PR-RU08b` (`synapse` PR)**：
     - 在 [`python/synapse/recon/gs_quantizer.py`](../../../python/synapse/recon/gs_quantizer.py) 新增 `pack_fulgur_gaussian_splat_points(cloud: GaussianSplatCloud) -> np.ndarray`（输出 `(N, 256)` `uint8` 视图 / `256*N` 字节）；
     - 扩展 `render_3dgs_preview(cloud, *, width=48, height=48, camera=None, backend: Literal["auto", "fulgur", "numpy"] = "auto")`：`backend="fulgur"` 经 `` `fulgur_bridge` `` 上传 SSBO 并用 `RenderGraph` 光栅（`fulgur` 缺失或 `Backend.NULL` 时报退出码 `30`）；`backend="numpy"` 走既有确定性 CPU Oracle；保持 [`python/synapse/recon/gltf_splat.py`](../../../python/synapse/recon/gltf_splat.py)（`.glb`/SPZ/`.ply` 编解码）完全留在 `synapse`。
- **验收命令**: `fulgur`: `bazel test //tests/renderer:test_renderer_pass_contracts //tests/bindings:...`; `synapse`: `pytest tests/test_m47_m48_twin_and_3dgs.py -v`（256B 字节偏移与 swizzle 单元测试 + 同相机外参 GPU vs NumPy 预览前景质心偏移 `<= 3.0 px`、前景掩膜 IoU `>= 0.70`）。
- **防静默失败三问**: 四元数与 SH 通道优先严格逐字节断言；`backend="fulgur"` 缺失真 GPU/Lavapipe 必退 `30`。

---

## 5. M63 (Wave 56)：边界锁定、精确清理与全套双轨门禁封板

<a id="pr-ru09"></a>
### `PR-RU09`: 清理精确过期跨仓引用、遗留垫片收敛与 `SYNAPSE-ONLY` 白名单固化
- **元信息**: 仓库 `synapse` · 分支 `chore/ru09-cleanup-stale-refs-and-boundaries` · ~240 行 · 1.0d · 前置 `PR-RU04b..08b`
- **精确清理清单 (`RV-RU11`)**:
  1. **过期跨仓符号清零（逐处定点）**：
     - 确认 [`scripts/prepare_datasets.py`](../../../scripts/prepare_datasets.py#L11) 已无 `caelum.camera.fgpp_exporter`；
     - 确认 [`python/synapse/recon/loop/mitsuba_optimizer.py`](../../../python/synapse/recon/loop/mitsuba_optimizer.py#L587-L630) 已无 `import fulgur_slang` / `_probe_fulgur_slang_module`（**严禁破坏** [`cli/_recon.py`](../../../python/synapse/cli/_recon.py#L457) 与 [`tests/test_m47_m48_twin_and_3dgs.py`](../../../tests/test_m47_m48_twin_and_3dgs.py) 的合法枚举 `"fulgur_slang_ad"`）；
     - 更新 [`docs/AUDIT_AND_ARCHITECTURE.md`](../audits/AUDIT_AND_ARCHITECTURE.md#L142)：在历史审计注记处显式标注 `computeDelightPrior` / `SubFrustumMaskBaker` 与 `vg-core` 均已退役/替代，避免误导后续开发者；
     - 清理 [`python/synapse/bridge/__init__.py`](../../../python/synapse/bridge/__init__.py#L1-L5)、[`python/synapse/inspect/flywheel_exporter.py`](../../../python/synapse/inspect/flywheel_exporter.py#L257)、[`python/synapse/rsi/dual_verifier.py`](../../../python/synapse/rsi/dual_verifier.py#L248)、[`docs/ARCHITECTURE.md`](../../../ARCHITECTURE.md#L128) 中的过时 `vg-core` 描述，统一表述为 `SynapseReconBackend` / `@aether//geo` / `fulgur` / `caelum-core`。
  2. **兼容垫片收敛决议**：
     - 检查 `python/synapse/generators/rasterizer.py#L35`（`SUNSET_VERSION = "6.0.0"`）：跨四仓搜索确认无外部引用且除 [`tests/test_dataset_and_viewer.py`](../../../tests/test_dataset_and_viewer.py#L102) 外无内部调用后执行退场移除（或若尚有外部测试依赖则显式将 `SUNSET_VERSION` 延至 `"7.0.0"` 并加追踪说明）；
     - 将仓内残余对 `python/synapse/bench/rasterizer.py` 的导入统一迁至 `synapse.render_core.rasterizer`，保留 29 行极简 shim 至 `v7.0.0`。
  3. **在 [`docs/ARCHITECTURE.md`](../../../ARCHITECTURE.md) 与 [`docs/AUDIT_AND_ARCHITECTURE.md`](../audits/AUDIT_AND_ARCHITECTURE.md) 显式锁定 `SYNAPSE-ONLY` 禁止迁出清单**：
     - CPU 零依赖测试替身：[`render_core/rasterizer.py`](../../../python/synapse/render_core/rasterizer.py)（因 `fulgur` `Backend.NULL` 不生成像素且纯 CPU CI 不可依赖 Vulkan）；
     - 视觉/体素重建前端：[`recon/tracking.py`](../../../python/synapse/recon/tracking.py)（Harris+LK+PnP）、[`recon/multiview.py`](../../../python/synapse/recon/multiview.py)（TSDF/Visual Hull）、[`recon/loop/texture_extractor.py`](../../../python/synapse/recon/loop/texture_extractor.py)（UV 烘焙/TV）；
     - 资产封装编解码：[`recon/gltf_splat.py`](../../../python/synapse/recon/gltf_splat.py)（`.glb`/SPZ v2/`.ply`）、[`recon/usd_packager.py`](../../../python/synapse/recon/usd_packager.py)（`UsdGeom.Mesh` + `OpenPBR` + `UsdSkel`，与 `fulgur::asset::UsdSubsetComposer` LIVRPS 覆盖层正交）；
     - 全量生成与评测业务层：`adapters/`、`composite/`、`refine/`、`rsi/`、`training/`、`inspect/`、`bench/`、[`pyramid.py`](../../../python/synapse/render_core/pyramid.py)、[`morphology.py`](../../../python/synapse/render_core/morphology.py)。
- **验收命令**: `python scripts/check_doc_links.py && python tools/import_dag_guard.py --check && pytest tests/test_dataset_and_viewer.py -v`
- **防静默失败三问**: 全库零 `import fulgur_slang` / `caelum.camera.fgpp_exporter`；[`check_doc_links.py`](../../../scripts/check_doc_links.py) 0 断链；`"fulgur_slang_ad"` 枚举测试零破损。

<a id="pr-ru10"></a>
### `PR-RU10`: 跨仓原生 vs Python Oracle 双轨 Parity 矩阵与反作弊 CI 门禁封板
- **元信息**: 仓库 `synapse` · 分支 `test/ru10-upstream-reuse-parity-gates` · ~360 行 · 1.5d · 前置 `PR-RU09`
- **精确改动清单**:
  1. 新增跨仓双轨互验套件 `` `tests/test_upstream_reuse_parity.py` ``：
     - 支持 `SYNAPSE_REQUIRE_UPSTREAM_BACKENDS=1` 开关（无上游库且未设该变量时用 `pytest.importorskip` 保持零 GPU CI 快测 `<= 20s` SLA；在联合验证环境设 `=1` 时**禁止 skip**）；
     - 覆盖 7 项核心数值与契约互验：
       1. **Cryptomatte MD5**：`entity_hash` vs `aether_geo.cryptomatte_name_hash_u32` vs `caelum.cryptomatte_name_hash`（`struct.unpack("<I", struct.pack("<f", ...))[0]`）100% 比特一致；
       2. **L2 SH & 辐照度**：`evaluate_spherical_harmonics_basis` & `evaluateIrradianceSH` vs `delight.py` Oracle `atol=1e-5`；`rotate_sh` 范数守恒 `<= 1e-5`；
       3. **QEM 简化**：`aether_geo.simplify_mesh` vs `_qem_decimate` 均过流形/水密检查、0 退化面、无孤立顶点、Chamfer 差 `<= 5%` bbox 对角线；
       4. **Mesh 加载**：`aether_geo.load_mesh` vs `render_core.mesh.load_obj` 顶点/面数一致且 AABB `atol=1e-5`；
       5. **可微光栅优化**：`fulgur.diff_raster.optimize_albedo` vs `AnalyticUVInverseOptimizer` 收敛 PSNR 提升 `>= 6 dB` 且 `|ΔPSNR| <= 1.0 dB`，`usedSlangKernel` 诚实反映设备；
       6. **Track-A & Track-B 真 FGPP**：`caelum` `FGPPBatchSession` 与 `fulgur` `FgppPackager` 输出均通过 `import_fgpp(..., strict=True)` 与 `synapse fgpp validate --check-exr`（`depth > 0`, `||N|| = 1 ± 1e-3`, 非零 `Cryptomatte.ID`）；
       7. **3DGS 256B 打包与预览**：验证 `pack_fulgur_gaussian_splat_points` 四元数 `[1,2,3,0]` 与通道优先 SH 偏移，有 GPU/Lavapipe 时对比 GPU vs NumPy 预览前景质心 `<= 3.0 px` / IoU `>= 0.70`。
  2. 新增静态反作弊测试（AST + 子进程冷启动断言）：
     - AST 扫描 `python/` 与 `scripts/`，禁止 `import fulgur_slang`、`import_module("fulgur_slang")` 或字符串 `"caelum.camera.fgpp_exporter"`；
     - 子进程运行 `python -c "import synapse, sys; assert not ({'fulgur','caelum','_caelum_core','torch'} & set(sys.modules))"` 锁死冷启动零隐式加载；
     - 断言 `FulgurHeadlessAovProvider(backend=Backend.NULL)` 必抛 `BackendUnavailableError(exit_code=30)`。
  3. 同步回填 [`IMPLEMENTATION_PLAN.md`](../../IMPLEMENTATION_PLAN.md) §4.17 验收状态为 `✅`，封板 **Horizon 15 (`v6.1.0`)**。
- **验收命令**: 见 §7 `G-RU1 ~ G-RU6`。

---

## 6. Horizon 15 专项风险与陷阱登记表 (`RK-RU01 ~ RK-RU08`)

| 风险编号 | 风险与故障模式描述 | 触发 PR | 强制工程防御机制 |
| :---: | :--- | :---: | :--- |
| **`RK-RU01`** | `caelum.Engine` `AOVChannelRequest::MaterialId` 错写整数索引进 `RoughnessMetallic.R`（`G=0`）污染 PBR 通道 | `PR-RU01`, `PR-RU07` | 严禁从 `Engine` `RoughnessMetallic` 提取粗糙度/金属度；Track-A 全真 15ch 绑定 `FGPPBatchSession`，过渡期显式标 `caelum_engine_beauty_hybrid_fgpp` |
| **`RK-RU02`** | `fulgur_render_graph_readback_aov_ex` 经 `RGBA32F` 读取 `R32_UINT` `Cryptomatte.ID` 导致 `>2^24` 哈希静默丢位 | `PR-RU07a` | 新增原生 `uint32_t*` `fulgur_render_graph_readback_pin_r32u`，走 `readbackTextureRaw` 禁浮点转换 |
| **`RK-RU03`** | `PickingPass` 瞬态 `Editor_PickingEntityId` 纹理缺副作用读 Pass 被 `RenderGraph::compile()` 死代码裁剪 | `PR-RU07a` | `GraphAssembler` 在 FGPP 导出模式自动挂接 `FgppCryptomatteKeepAlive` (`setSideEffect(true)`) |
| **`RK-RU04`** | `caelum.cryptomatte_name_hash` 返回 `float32`，Python 误用 `int(h)` 而非 IEEE-754 位转 `uint32` | `PR-RU02`, `PR-RU05a` | 使用 `struct.unpack("<I", struct.pack("<f", f_val))[0]`，且 `@aether//python:aether_geo` 直接提供 `uint32` 版 `cryptomatte_name_hash_u32` |
| **`RK-RU05`** | 3DGS `GaussianSplatCloud` `(w,x,y,z)` 与 `(N,K,3)` 交错 SH 直接送入 `fulgur` `(x,y,z,w)` + 通道优先 `sh[12]` 导致渲染崩坏 | `PR-RU08b` | 由唯一 `pack_fulgur_gaussian_splat_points` 执行 `[1,2,3,0]` 重排与通道优先转置并配 256B 偏移金标准单测 |
| **`RK-RU06`** | `meshopt_simplify()` 仅重写索引不压缩孤立顶点，导致 `compute_euler_characteristic` 与流形检查失败 | `PR-RU06a` | C++ 绑定强制串接 `meshopt_optimizeVertexFetchRemap` 紧缩顶点并剔除退化三角形 |
| **`RK-RU07`** | `fulgur` C-ABI 未导出 `fulgur_*` 至 `fulgur_c.lds` 或漏更新 `c_abi_symbols.golden.json` 击穿 `fulgur` CI | `PR-RU04a`, `07a`, `08a` | 强制 `fulgur_` 命名规范并在同一上游 PR 更新 `c_abi_symbols.golden.json` + `_c_types.py` |
| **`RK-RU08`** | `caelum` `"fgpp.v1"` 缺 `resolution` 且生成 `frame_%04d.exr`（而非 6 位）及 miss 像素 `depth=0.0` 触发 `import_fgpp(strict=True)` 失败 | `PR-RU01`, `PR-RU07b` | `PR-RU01` 在 `synapse` 做兼容归一 + 4/6 位探测 + `dataWindow` 宽高反填 + 防 `..` 穿越；`PR-RU07b` 修复 `FGPPBatchSession` miss 像素为 `far_clip` / `(0,1,0)` |

---

## 7. M61–M63 全局反作弊验收门禁（封板标准 `G-RU1 ~ G-RU6`）

| 门禁 | 验收范围与可执行命令 | 硬性门槛条件 |
| :---: | :--- | :--- |
| **`G-RU1`** | **零 GPU 日常回归 & 冷导入隔离**（`ubuntu24` & CI）：<br>`SYNAPSE_CI_STRICT_DEPS=1 pytest tests/ -m 'not slow' -q`、`mypy --strict python/synapse tests/ scripts/ tools/`、`ruff check python/ tests/ scripts/ tools/`、`python -c "import synapse, sys; assert not ({'fulgur','caelum','_caelum_core','torch'} & set(sys.modules))"` | 快测 `<= 20s`、0 fail；`mypy --strict` 覆盖 `>= 207` 文件 0 错；`ruff` 0 错；冷启动零隐式加载上游重包 |
| **`G-RU2`** | **Track-A & Track-B 真 FGPP 端到端**（联合环境）：<br>`python scripts/prepare_datasets.py --require-real-caelum` & `synapse fgpp validate <dir> --check-exr` | 真实输出 15ch EXR (`34 B/px`) + Beauty EXR，`provenance == "caelum_path_tracer"`，`depth > 0`、`||N|| = 1 ± 1e-3`、非零 `RoughnessMetallic`/`MotionVector`/`Cryptomatte.ID` |
| **`G-RU3`** | **Layer-0 `@aether` & 跨仓双轨数值 Parity**：<br>`SYNAPSE_REQUIRE_UPSTREAM_BACKENDS=1 pytest tests/test_upstream_reuse_parity.py -v` | 0 fail / 0 skip：Cryptomatte 比特一致、SH `atol=1e-5` / 旋转能量误差 `<= 1e-5`、QEM 无孤立顶点且 Chamfer 差 `<= 5%`、`diff_raster` 收敛 `|ΔPSNR| <= 1.0 dB`、3DGS 预览质心 `<= 3.0 px` / IoU `>= 0.70` |
| **`G-RU4`** | **Fail-Closed 与反虚假降级**：<br>验证 `Backend.NULL` 构造 `FulgurHeadlessAovProvider`、`--require-real-caelum` 缺引擎、`strict_backend=True` 缺 `fulgur.diff_raster` 及 AST 扫描 | 前三项全部精确退出码 `30`/`50`（禁止降级走通）；`usedSlangKernel` 不得伪报 `True`；全库零 `import fulgur_slang` 与 `"caelum.camera.fgpp_exporter"` |
| **`G-RU5`** | **四仓跨语言 C-ABI 与扩展构建健康**：<br>`aether`: `bazel test //python:all`; `fulgur`: `bazel test //tests/bindings:... //tests:test_fgpp_export`; `caelum-core`: `FGPPBatchSession` 测试; `synapse`: `python scripts/build_native.py --backend=auto` | `aether_geo` + `aether_metrics` 无需改动构建脚本即一次性编译并通过；`c_abi_symbols.golden.json` 零未登记漂移 |
| **`G-RU6`** | **文档、契约与架构 DAG 零漂移**：<br>`python scripts/check_doc_links.py`、`python tools/wire_guard.py --check --require-aether --require-style`、`python tools/import_dag_guard.py --check`、`python tools/sync_ruff_ssot.py --check` | 0 broken links、0 wire/style 契约漂移、0 循环依赖/跨层逆边、0 Ruff SSOT 漂移 |
