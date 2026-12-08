---
type: Design
title: "DESIGN: 「公共骨架 + 品类特化插件」多品类 3D 模型重建、评估与迭代体系架构设计"
description: "系统剖析毛发、衣物、鞋履、饰品等垂类 3D 重建与通用刚体重建的本质差异，提出面向 synapse 生态的「Common Backbone + Domain Packs」四层统一架构，涵盖资产契约、五大品类插件（Generic/Hair/Apparel/Footwear/Jewelry）、双轴+一票否决评估体系、四档回归门禁以及 L0-L2 自愈与三层 RSI 迭代飞轮设计。"
tags: [synapse, design, 3d_reconstruction, domain_pack, hair_groom, apparel, footwear, jewelry, recon_bench, evaluation, rsi_flywheel, openpbr]
status: active
created_date: "2026-12-07"
last_revised: "2026-12-08"
stale_after: "2028-12-07T00:00:00Z"
related_repos: [synapse, aether, fulgur, caelum-core, foundary, asset-vault]
---
# 「公共骨架 + 品类特化插件」多品类 3D 模型重建、评估与迭代体系架构设计

- **文档编号 / 形态**：`DESIGN-RECON-DOMAIN-UNIFIED-v1`（架构设计总纲，承上启下收敛多品类 3D 重建规范；底座与 5 大插件基线已随 `PR #404` / `v7.2.0` 合入）
- **关联仓内核心规范**：
  - 通用几何重建基准：[SYN-RFC-0071: ReconBench-v1](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md)
  - 人脸 PBR 贴图专轨：[SYN-RFC-0072: FaceTexRecon-v1](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) · [FaceTexBench-v2 评估设计](DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md)
  - 高定服饰/鞋履/珠宝专轨：[SYN-RFC-0073: CoutureHeroSynth-v1](SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md)
  - 毛发重建专轨：[SYN-RFC-0074: HairGroomPack-v1](SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md)
  - 质检、RL 与自演进飞轮：[DESIGN_3D_INSPECTION_AND_REFINEMENT.md](DESIGN_3D_INSPECTION_AND_REFINEMENT.md) · [DESIGN_RSI_FLYWHEEL.md](DESIGN_RSI_FLYWHEEL.md) · [SYN-RFC-0070: RL-Augmented LoRA](SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md)
- **关联代码基线**：[recon/domains/](../python/synapse/recon/domains/__init__.py) · [domain_recon_bench.py](../python/synapse/bench/domain_recon_bench.py) · [domain_flywheel.py](../python/synapse/rsi/domain_flywheel.py) · [recon_bench.py](../python/synapse/bench/recon_bench.py) · [recon_runner.py](../python/synapse/bench/recon_runner.py) · [preprocess.py](../python/synapse/recon/preprocess.py) · [bench_adapters.py](../python/synapse/recon/bench_adapters.py) · [postprocess_pipeline.py](../python/synapse/recon/postprocess_pipeline.py) · [mesh_align_3d.py](../python/synapse/inspect/mesh_align_3d.py) · [model_evaluator.py](../python/synapse/inspect/model_evaluator.py) · [composable_human.py](../python/synapse/recon/composable_human.py)
- **创建日期**：`2026-12-07` · **维护方**：DervGen 3D 重建与评测架构组

---

## §0 仓库现状盘点与设计动因

> **基线落地说明 (`2026-12-08` · `PR #404` / `v7.2.0`)**：本文 §3–§7 定义的「公共骨架 + 五大 `DomainPack` 插件」已于 `PR #404` 落地确定性 CPU 架构、Schema、4 套件基准清单、`L0/L1/L2` 自愈、CLI 与 Stage 接线（真实重模型 GPU 实卡标定见各域夜跑任务）。

| 模块 / 规范 | 当前状态 | 已解决的问题 | 尚未统一或待推进项 |
|---|:---:|---|---|
| **`ReconBench-v1` (`SYN-RFC-0071`)** | 🟢 已落地 | 通用 6-Tier 白模基准、可插拔 `Pre → Recon → Post` 消融引擎、`Sim(3)` 配准、双轴评测、7 大防作弊门禁（`NEG-RB01~07`） | 作为 `GenericRigidPack` 复用为 Common Backbone |
| **`FaceTexRecon-v1` / `FaceTexBench-v2` (`SYN-RFC-0072`)** | 🟢 已落地 | 写实人脸 10+1 通道 PBR 贴图重建、3D→2D→3D 隔离重打光往返与 `FaceJevCritic` 10 项探针 | 作为皮肤材质专项已自成闭环，按需对齐统一资产契约 |
| **`CoutureHeroSynth-v1` (`SYN-RFC-0073`)** | 🟢 基线 + 插件已落地 | `PR #402/#410` 落地 Fail-Closed `couture-synth` 与 `trellis2_4b`/`hunyuan3d_part` serving 适配；`PR #404` 已收敛 `ApparelPack`/`FootwearPack`/`JewelryPack` 插件、`apparel/footwear/jewelry_suite_v1.json` 与 `G-AP/FW/JW` 硬门禁 | S1–S6 多阶段端到端重模型 Colab 实跑与跨仓秀场标定持续推进（见生态 `PLAN-0195`） |
| **毛发重建与评测 (`SYN-RFC-0074`)** | 🟢 规范 + 插件已落地 | `PR #404` 已立项 [SYN-RFC-0074](SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md) 并落地 `HairGroomPack`（`strand_curves`/`hair_cards`、`G-HR-01..05` 门禁、头皮 Root Snapping L1 修复）与 `hair_suite_v1.json` | 真实重型神经毛发后端（`HairStep`/`NeuralHaircut`）GPU 权重实测标定待挂载 |
| **质检与迭代飞轮 (`inspect` / `rsi` / `rl`)** | 🟢 已落地 | L0/L1/L2 分级质检、15 分钟人工精修熔断、DPO/GRPO 微调、单调晋级门禁及 `rsi/domain_flywheel.py` 分域回流 | 接入生产大规模 L2 实拍/人工精修回流样本 |

**核心问题**：如果不提前建立「公共 + 特殊」的统一架构，后续每新增一个高价值品类（鞋履、成衣、珠宝、毛发、帽饰等）都会在**流水线编排、评测报告、门禁退出码、Colab 显存调度、数据飞轮回流**上重复造轮子；反之，如果强行用一套通用水密网格重建和全局 Chamfer 指标去约束所有品类，又会导致**重建翻车、指标失真、好资产被误杀、穿模/粘连废品漏网**。

---

## §1 行业实践与五大品类 3D 重建的本质差别

通用 3D 重建模型（如 `TRELLIS.2-4B`、`Hunyuan3D-2mv`、`TripoSG`、`VGGT-1B`）在数学建模上默认假设目标是一个**单一、水密闭合、实体、以漫反射为主的刚性网格**。这一假设在**毛发、衣物、鞋履、饰品**四大高频角色/商业资产域中会逐一崩塌。

### 1.1 五大品类核心技术维度全景对比

| 技术维度 | 通用刚体 (`generic_rigid`) | 毛发 (`hair_groom`) | 衣物 / 成衣 (`apparel`) | 鞋履 (`footwear`) | 饰品 / 微距珠宝 (`jewelry`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **几何表达本质** | 封闭实体（SDF / O-Voxel / FlexiCubes / Mesh） | **1D 空间曲线束（Strand Curves / Alembic）** 或分层半透明发片（Hair Cards） | **薄壳开放曲面** + 多层叠穿 + 刚性五金（拉链/扣件/搭扣） | **带内部腔体（鞋楦）的刚柔复合装配体** | **毫米级高亏格精细结构**（链环/镂空/爪镶/多面体切面） |
| **拓扑与边界假设** | 2-流形、水密闭合 | 非水密；核心是发根附着头皮（Scalp UV）与连续 3D 方向场 | **严禁水密封口**（领口/袖口/下摆必须保留开放边界）+ 四边面易仿真 | 外壳流形 + **鞋内必须留空腔** + **左右脚严格对称** | 极高局部细节保真，细棱/链环/镶爪间严禁粘连融合 |
| **解剖与物理先验** | 包围盒、质心、贴地平面 | 头皮生长域 Mask + 重力顺滑 + 头骨/耳廓/帽冠避让 SDF | 参考人体代理（Body Proxy）零穿模 + 布料悬垂物理（XPBD） | 标准鞋楦 SDF（Shoe Last）+ 跟高/跖屈角（`HighHeelFootIK`）+ 鞋底共面 | 毫米级骨骼锚点（耳垂/颈围/腕围/踝围）+ 刚性防拉伸 |
| **光学与材质解耦** | 单套漫反射/通用 PBR | Marschner / Kajiya-Kay 各向异性双高光 + 透光自阴影 | 各向异性丝绸、天鹅绒 Sheen、薄壁透射薄纱（`thin_walled`）与金属五金分离 | 多部件独立材质（水晶高 IOR 色散 / 漆皮 Clearcoat / 小牛皮 / 金属扣） | **极端非漫反射**：高 IOR 折射色散（钻石 2.42）、纯金属镜面、珍珠虹彩 |
| **行业 / 学术专门路线** | 单/多图 → SDF/O-Voxel → `MeshOpt-Pipe` | `NeuralHaircut` / `HairStep` / `HAAR` / `Perm` / `GaussianHaircut`（2D 方向图 → 3D 隐式方向场 → 引导发丝插值） | **路线 A**：2D 纸样（`SewFormer` / `ISP` / `GarmentCode`）+ 3D 缝合仿真<br>**路线 B**：分件 3D 生成 + 开放边界保护 + 布料松弛 | 单侧左脚高精生成 → 确定性 X 轴镜像 → 部件语义拆解（`Hunyuan3D-Part`）→ 鞋楦挖腔 + 去光照 PBR | 微距特写扩视 + 部件拆解（或神经托架 + 程序化链节/标准切面宝石混编）+ 强制 `DiffusionRenderer` 去光照 |
| **套用通用重建的典型翻车** | — | 糊成“实心塑料头盔 / 粘土坨”，无丝缕透光感，穿插头皮 | 领口/袖口被焊死封口；布料与皮肤粘连；刚性纽扣随布料拉长畸变 | 鞋内实心塞满穿不进脚；左右脚异形；细高跟歪斜悬空；水晶烤成灰白塑料 | 0.5 mm 爪镶与链环粘成实心棍；强烈环境高光被烘焙锁死在 BaseColor 中 |
| **下游生产交付格式** | `.glb` / `.usd`（单/多 Prim） | `.abc`（Alembic 曲线束）或分层 Hair Cards `.glb` + Flow Map | 分件开放壳 `.glb` + 刚柔顶点组权重 + `extras.openpbr` | 左右成对 `.glb` + `HighHeelFootIK` 参数 + 分件 `extras.openpbr` | 毫米级分件 `.glb` + `wearable_anchor.json` + 高阶 `KHR_materials_*` |

### 1.2 四大垂类专门流程的核心机理拆解

1. **毛发（Hair / Groom）为什么不能当普通网格重建？**
   - 一头真实头发由 `50,000–150,000` 根直径仅 `0.05–0.1 mm` 的纤维构成，体积占比稀疏但光学高频极强。体素/SDF 表达在几何上无法刻画发丝间隙，必然退化为光滑外壳。
   - **专门范式**：先将输入多视角/单图解析为 **2D 方向图（Orientation Map）+ 置信度图 + 精确头皮配准（FLAME / Head Proxy）**，再在头皮 UV 空间或 3D 方向场中解码出 **引导发丝（Guide Strands，~1k–5k 根）**，最后通过插值/成簇（Clumping）生成影视级曲线束（`.abc`）或烘焙为实时引擎发片（Hair Cards + Alpha/Flow/ID 贴图）。
2. **衣物（Apparel）为什么必须区分“薄壳开放曲面”与“刚性五金”？**
   - 服装本质上是包覆人体表面的 2D 裁片经缝合与重力悬垂形成的开放曲面。通用 SDF/Poisson 重建会自动把袖口、领口、下摆封成实心柱体，同时把拉链、扣子、腰带与软布料融为同一网格。
   - **专门范式**：
     - **分件开放壳路线（高定/复杂版型优先）**：结合人体 Body Proxy 约束，采用部件感知生成器（如 `TRELLIS.2` + `Hunyuan3D-Part`）将布料主壳与金属五金拆分；后处理开启 `open_surface_allowed` 保护开口，并在目标人体 Proxy 上执行布料反穿模松弛（De-intersection Relax）；
     - **2D 纸样路线（日常可换装/强物理仿真优先）**：直接预测可微/参数化 2D 裁片（Sewing Patterns）与缝合拓扑，再由物理布料求解器穿戴贴合至任意体型，天然零穿模且具备完美四边面与 UV 展开。
3. **鞋履（Footwear）为什么核心矛盾在“内腔、对称与生物力学”？**
   - 鞋履既需要硬表面的精致棱角，又是需要“套在脚上”的解剖容器。同时重建左右两只脚必然出现细节不对称；直接重建外观则内部为实心，挂载数字人必然严重穿模。
   - **专门范式**：**单侧左脚高精度生成 + 部件拆解（鞋面/鞋跟/鞋底/内衬/钻扣）+ 确定性 X 轴镜像（含面片绕序与切线手性翻转）**；随后引入对应跟高的**标准鞋楦 SDF（Shoe Last）**对内部空间进行净空校验与推挤挖腔，并与 `HighHeelFootIK` 跖屈角和地面水平面强约束对齐。
4. **饰品与微距珠宝（Accessories & Fine Jewelry）为什么通用分辨率必崩？**
   - 戒指爪镶、吊灯耳环流苏、项链链环的几何间隙常在 `0.3–1.5 mm`，而物体主体强反光、强折射、弱纹理。通用多视角特征匹配在纯镜面/透明物体上极易失效，且常规 256³ 体素网格会直接把细链环粘连成棒状。
   - **专门范式**：高倍率微距视图输入 + **混合重建（Hybrid Recon）**：非规则艺术托架走神经部件重建，标准多面切割宝石（圆钻/祖母绿切工）与重复咬合金属链环支持参数化/模板几何精确替换；随后强制经过逆向去光照（`DiffusionRenderer`）清除环境烤入高光，按部件注入物理精确的 `OpenPBR`（`IOR`、`dispersion`、`metallic`、`iridescence`）并绑定毫米级人体锚点。

---

## §2 架构决策：为什么采用「公共骨架 + 品类特化插件」

在架构选型上存在三条路径，对比如下：

| 架构方案 | 工程复用率 | 垂类画质上限 | 评测客观性 | 迭代维护成本 | 综合判断 |
|---|:---:|:---:|:---:|:---:|---|
| **方案 A：单一大一统流水线**（所有品类共用同一模型/门禁） | 95% | 低（毛发/珠宝/薄纱全面塌陷） | 失真（水密门禁误杀裙子、全局误差掩盖穿模） | 低 | ❌ 不可行 |
| **方案 B：按品类彻底独立建栈**（每品类一套 Runner/报告/飞轮） | < 20% | 高 | 局部好，但跨品类/跨版本不可比 | 极高（N 套重复维护与契约漂移） | ❌ 不可持续 |
| **方案 C：公共骨架 + 品类插件 (`Common Backbone + Domain Packs`)** | **~75%** | **高（各域最优表达与模型）** | **高（统一双轴底座 + 品类一票否决硬门禁）** | **低（新增品类只需写 1 个轻量 Pack）** | ✅ **推荐采用** |

**黄金分割原则**：
- **75% 下沉至公共层（Common Core）**：资产契约外壳、六阶段执行状态机、渲染工厂（`fulgur` / `caelum-core`）、`Sim(3)`/`SE(3)` 空间配准、`@aether//geo` 基础几何算子、Colab/Foundary 显存分段卸载、确定性退出码与防作弊红线、统一 HTML/Traceboard 仪表盘、L0–L2 质检分流与 RSI 训练/晋级框架。
- **25% 上浮为品类插件（Domain Packs）**：几何表达类型、域专属前处理与先验抽取、域专属模型路由与材质覆写、人体/鞋楦/头皮配准逻辑、不可豁免的域专属硬门禁、以及 L1 域专属自动修复策略。

---

## §3 总体四层架构与六阶段统一状态机

### 3.1 四层架构全景图

```mermaid
flowchart TB
    subgraph L1["Layer 1 · 统一契约与路由层 (Common Contract & Routing)"]
        SPEC["AssetReconSpec v1 (JSON / YAML)<br/>domain · representation · wearable_slot · target_bounds_m · spdx_policy"]
        ROUTER["DomainPackRegistry & Router<br/>按 domain 动态加载对应插件，严禁硬编码分支"]
        SPEC --> ROUTER
    end

    subgraph L2["Layer 2 · 公共执行与治理骨架 (Common Backbone · 演进自 ReconBench-v1)"]
        SM["六阶段无状态执行引擎 (CLI / JobBundleWorker Stage)<br/>S0 契约与尺度锁 -> S1 前处理 -> S2 几何重建 -> S3 逆向材质 -> S4 精修与配准 -> S5 渲染与评测"]
        BASE["公共底座能力<br/>fulgur/caelum 双渲染 · @aether//geo MeshOpt-Pipe · mesh_align_3d (Sim3/SE3)<br/>VRAM stage_offload · 退出码 0/10/20/30/40/50/60 · NEG-RB01~07 防作弊"]
        SM --- BASE
    end

    subgraph L3["Layer 3 · 品类特化插件层 (Domain Packs · 5 大标准钩子)"]
        DP0["GenericRigidPack<br/>水密网格 · 通用刚体/雕塑"]
        DP1["HairGroomPack (新建)<br/>方向场 · 发丝曲线/发片 · 头皮附着"]
        DP2["ApparelPack (收敛 RFC-0073)<br/>开放薄壳/纸样 · 刚柔拆件 · 布料松弛"]
        DP3["FootwearPack (收敛 RFC-0073)<br/>左脚镜像 · 鞋楦挖腔 · HighHeelIK"]
        DP4["JewelryPack (收敛 RFC-0073)<br/>微距扩视 · 链环/切面混编 · OpenPBR"]
        DP5["FaceTexPack (桥接 RFC-0072)<br/>FLAME UV 烘焙 · 10+1 PBR · 重打光"]
    end

    subgraph L4["Layer 4 · 双轴评估、三级分流与三层迭代飞轮 (Eval & Iteration)"]
        SCORE["统一 Scorecard = 公共双轴分 (GT精度/无参考健康/VLM) + Domain 硬门禁一票否决"]
        TRIAGE["Tier-0 单件分流<br/>L0 放行入 asset-vault | L1 Domain专属自愈(≤2轮) | L2 人工精修包(15m熔断)"]
        FLYWHEEL["三层闭环迭代<br/>Tier-1 天级配方消融 (Recipe) -> Tier-2 周级分域 LoRA/DPO 微调 -> Tier-3 月级基座模型替换"]
        SCORE --> TRIAGE --> FLYWHEEL
    end

    ROUTER --> SM
    L3 -. "注入 Pre / Recon / Post / Gate / Repair" .-> SM
    SM --> SCORE
    FLYWHEEL -. "新 Recipe / LoRA / 模型经 Core+Domain 双集单调晋级" .-> SM
```

### 3.2 六阶段统一执行状态机

所有品类严格跑在同一条 6 阶段确定性流水线上（严格遵循 `R-OPS-04` 无状态单步退出与 `stage_offload` 显存分段回收）：

| 阶段 | 公共层固定职责 | 品类插件可注入的差异化逻辑 | 失败退出码 |
|---|---|---|:---:|
| **S0 契约与尺度锁** | 校验 `AssetReconSpec` Schema、SPDX 商用白名单、输入资产 SHA256 与公制包围盒 | 校验品类专属参数（跟高/内径/头皮 Proxy/人体体型锚点） | `10` / `20` |
| **S1 前处理与先验抽取** | 经典 CV（Alpha 抠像、内参同步更新、D65 白平衡、关键帧选择）+ `BiRefNet`/`SAM2` | 毛发抽取 2D 方向图与头皮 Mask；珠宝执行微距高倍率裁切；鞋履锁定左脚标准视角 | `30` / `40` |
| **S2 几何与结构重建** | 调用统一 `ReconModelAdapter`（含 `stage_offload` 卸载释放显存） | 刚体走 `TRELLIS.2`/`Hunyuan3D-2mv`；服饰/鞋履叠加 `Hunyuan3D-Part` 拆件；毛发走 Strand 曲线生成；珠宝启用模板混编 | `30` / `40` |
| **S3 逆向 PBR 与材质解耦** | 统一调用去光照与材质通道标准化，写入 `provenance.json` | 珠宝/鞋履强制 `DiffusionRenderer` 去光照 + 部件级 `extras.openpbr` 覆写；薄纱写 `thin_walled=true` | `30` / `40` |
| **S4 几何精修与槽位配准** | `@aether//geo` `MeshOpt-Pipe` 基础清洗 + 切线空间 + Y-Up 米制归一化 | 鞋履执行 X 轴镜像 + 鞋楦挖腔 + `HighHeelFootIK`；衣物执行 `open_surface` 保护 + 布料松弛；毛发执行头皮吸附 + 帽冠 SDF 避让 | `40` |
| **S5 双渲染验证与门禁评估** | `fulgur`/`caelum-core` 多视角隔离重渲染 + `Sim(3)`/`SE(3)` 配准 + `Visual-JEV` + 报告导出 | 执行品类专属一票否决门禁（穿模/内腔/链环连通/发根附着/去光照纯度），失败则触发 L1 自愈或 L2 导出 | `0` / `40` / `60` |

---

## §4 公共层（Common Core）详细设计

### 4.1 统一资产声明契约 (`AssetReconSpec v1`)

将现有 `ReconBenchAsset`（`SYN-RFC-0071`）与 `CoutureAssetSpec`（`SYN-RFC-0073`）统一收敛为跨品类声明式契约 `schemas/asset_recon_spec.v1.schema.json`：

```json
{
  "schema": "dervgen.asset_recon_spec.v1",
  "asset_id": "look01_crystal_stiletto_v1",
  "domain": "footwear",
  "sub_category": "crystal_stiletto",
  "representation": "part_assembly_glb",
  "topology_policy": "manifold_with_cavity",
  "wearable_slot": "footwear_pair",
  "inputs": {
    "mode": "multi_view_images",
    "views_dir": "inputs/look01_views/",
    "camera_rig_json": "inputs/camera_rig.json",
    "body_proxy_ref": "anchors/supermodel_a_foot_last_108mm.glb"
  },
  "metric_constraints": {
    "unit": "meter",
    "up_axis": "Y",
    "target_bounds_m": { "length": 0.245, "width": 0.088, "height": 0.165 },
    "bounds_tolerance_pct": 5.0
  },
  "domain_params": {
    "symmetry_mode": "mirror_pair_x",
    "heel_height_m": 0.108,
    "min_instep_clearance_mm": 2.0,
    "required_parts": ["crystal_vamp", "crystal_heel_spike", "diamond_buckle", "metal_prong", "leather_insole", "outsole"],
    "openpbr_part_overrides": {
      "crystal_vamp": { "transmission": 0.96, "ior": 1.74, "dispersion": 0.038, "roughness": 0.03 },
      "metal_prong": { "metallic": 1.0, "roughness": 0.08 }
    }
  },
  "execution": {
    "recipe_id": "footwear_hero_trellis2_part_v1",
    "commercial_only": true,
    "renderer_eval": "caelum",
    "max_l1_repair_rounds": 2,
    "seed": 20261207
  }
}
```

### 4.2 公共流水线上下文 (`DomainReconContext`)

在现有 [ReconStageContext](../python/synapse/recon/preprocess.py#L30-L70) 上做**向后兼容扩展**，使非封闭网格表示（发丝曲线、部件树、人体代理）能够在同一套引擎中无损流转：

| 新增字段 | 类型 | 作用 |
|---|---|---|
| `domain` | `AssetDomain` | 标识当前运行的 `DomainPack`（默认 `"generic_rigid"`，保证历史代码 100% 兼容） |
| `representation` | `RepresentationType` | `"watertight_mesh" \| "open_shell_mesh" \| "part_assembly_glb" \| "strand_curves" \| "hair_cards"` |
| `body_proxy` | `BodyProxyRef \| None` | 参考人体/头皮/鞋楦网格与骨骼锚点，供穿模检测、头皮吸附与鞋楦挖腔消费 |
| `part_semantic_masks` | `dict[str, list[np.ndarray]]` | 2D 多视角部件语义掩码（如鞋面/鞋跟/钻扣、布料/拉链、头皮/发束） |
| `orientation_maps` | `list[np.ndarray] \| None` | 毛发专用 2D 方向场（`[H, W, 2]`）与置信度图 |
| `parts_registry` | `dict[str, PartGeometry]` | 3D 部件级子网格、刚柔属性标签与 `OpenPBR` 材质覆盖表 |
| `strand_curves` | `StrandCurveBundle \| None` | 毛发专用 3D 发丝曲线簇（顶点、每根点数、根部头皮 UV、半径与成簇 ID） |
| `repair_history` | `list[RepairRoundRecord]` | 记录 L1 自动修复历史，防死循环并输出至报告与飞轮样本 |

### 4.3 公共防作弊与治理底座（全品类无条件继承）

所有 Domain Pack 强制继承 `ReconBench-v1` 的 7 大防作弊红线，并补充跨域防线 `NEG-DM08`：

| 编号 | 规则内容 | 触发退出码 |
|---|---|:---:|
| **`NEG-RB01`** | SPDX 商业白名单与 `--commercial-only` 非商用模型拦截 | `10` |
| **`NEG-RB02`** | `SimHash64` 几何/资产防泄漏查重 | `60` |
| **`NEG-RB03`** | 隔离新视角评测（与全部输入视角最小夹角 `>= 15°`，标准 `>= 20°`） | `10` |
| **`NEG-RB04`** | GPU 模型与神经前处理严格 Fail-Closed，严禁无卡静默降级假绿 | `30` |
| **`NEG-RB05`** | **硬门禁不可覆盖原则**：`Visual-JEV` 或总分绝不可覆盖 Tier-0 拓扑失败或任意 Domain 专属硬门禁失败 | `40` |
| **`NEG-RB06`** | 开放曲面策略校验（`open_surface_allowed` 资产严禁被水密修复误封口） | `40` |
| **`NEG-RB07`** | Colab GPU 作业强制 `try...finally` 清理凭据、`colab stop` 并核验零计费 | CI 锁死 |
| **`NEG-DM08`** | **穿戴防穿模与去光照纯度不可豁免**：凡声明 `wearable_slot` 的资产，未经 Body Proxy 碰撞审计与去光照检查禁止返回 `PASS` | `40` |

---

## §5 特殊层（Domain Packs）接口与五大品类设计

### 5.1 标准 `DomainPack` 插件接口协议

在 `python/synapse/recon/domains/` 子包中定义统一抽象协议、注册表（`registry.py`）与 6 阶段编排器（`orchestrator.py`，`PR #404` 已合入）：

```python
from typing import Protocol, Sequence

class DomainPack(Protocol):
    """Pluggable domain specialization contract mounted onto the Common Backbone."""

    domain_id: str
    supported_representations: tuple[str, ...]
    default_topology_policy: str

    def validate_spec(self, spec: AssetReconSpec) -> None:
        """Stage 0: 校验领域专属参数（如跟高、内径、头皮/人体 Proxy），非法抛 ContractValidationError(10)."""
        ...

    def build_preprocess_stages(self, spec: AssetReconSpec) -> Sequence[PreprocessStage]:
        """Stage 1: 返回需叠加在公共前处理之后的域专属前处理阶段."""
        ...

    def resolve_recon_and_material_plan(self, spec: AssetReconSpec) -> DomainReconPlan:
        """Stage 2-3: 决定几何重建器、分件策略、去光照器与 OpenPBR 部件覆盖表."""
        ...

    def build_postprocess_and_fit_stages(self, spec: AssetReconSpec) -> Sequence[PostprocessStage]:
        """Stage 4: 返回域专属几何精修、镜像、挖腔、吸附或槽位配准算子."""
        ...

    def evaluate_domain_gates(
        self,
        ctx: DomainReconContext,
        gt: DomainGroundTruth | None,
        render_bundle: MultiViewRenderBundle,
    ) -> DomainGateReport:
        """Stage 5: 计算域专属指标并输出一票否决硬门禁结果."""
        ...

    def plan_l1_auto_repair(
        self,
        ctx: DomainReconContext,
        gate_report: DomainGateReport,
    ) -> Sequence[RepairAction]:
        """Tier-0 自愈: 根据具体失败门禁 ID 返回确定性 L1 修复动作列表."""
        ...
```

---

### 5.2 品类一：`GenericRigidPack`（通用刚体与白模基线）

- **定位**：100% 向后兼容现有 `ReconBench-v1`（`SYN-RFC-0071`）全部 24 资产与 `recipes_v1.yaml`。
- **重建与后处理**：`TRELLIS.2-4B` / `Hunyuan3D-2mv` / `Hi3DGen` / `VGGT-1B` + `@aether//geo` `MeshOpt-Pipe`（40° 特征边锚定 Taubin 平滑、内壳剔除、Quad 重拓扑、QEM 简化）。
- **门禁**：现有 `ReconBenchGatePolicy` 五维评分 + Tier-0 2-流形/水密/零退化面/零自交。
- **L1 自愈**：重新执行 `MeshOpt-Pipe` 高强度流形修复 + 浮动碎岛剔除 + 法线外向重算。

---

### 5.3 品类二：`HairGroomPack`（毛发专项重建包 — 新建重点）

填补当前 `synapse` 角色资产链路的最后一块空白，建议后续正式立项为 **`SYN-RFC-0074`**。

- **双产出轨支持**：
  - **`strand_curves` 影视轨**：输出标准 Alembic（`.abc`）发丝曲线束 + 头皮 UV 根部绑定，直通 `caelum-core` 路径追踪与离线物理毛发解算；
  - **`hair_cards` 实时轨**：输出分层穿插发片网格（`.glb`）+ `Alpha / Flow / Root-Tip / ID` 四联贴图，直通 `fulgur` 实时引擎。
- **专属阶段编排**：
  1. **S1 前处理**：人脸/头模对齐（复用 `SYN-RFC-0072` 的 FLAME 头模配准确定精确头皮区域 `Scalp Mask`）+ 多视角 2D 头发分割（`SAM2`）+ **2D Gabor / 神经发丝方向图提取（Orientation Map + Confidence）**；
  2. **S2 重建**：优先对接发丝曲线专用后端（`HairStep` / `NeuralHaircut` / `Perm` / `GaussianHaircut` 适配器），在头皮参数化空间预测 3D 方向场并追踪/解码引导发丝（Guide Strands），经成簇插值生成最终发丝束或发片；
  3. **S3 材质**：注入 Marschner / OpenPBR 毛发光学参数（黑色素 `melanin`、红褐色度 `melanin_redness`、纵/横向粗糙度、次高光偏移），严禁把毛发渲染为普通单高光漫反射；
  4. **S4 配准**：发根强制吸附至目标角色头皮网格（`Root Snapping`）、执行头骨/面部/耳廓 SDF 碰撞排斥，并按需叠加 `aether::wearables::HatCrownSuppressionSDF` 防止发丝穿透帽冠。
- **专属硬门禁 (`G-HR-01 ~ G-HR-05`)**：

| 门禁 ID | 检查项 | 量化阈值 | 评测手段 |
|---|---|---|---|
| `G-HR-01` | **发根头皮附着率** | 发根距头皮表面 `<= 1.0 mm` 占比 `>= 98%`（杜绝悬空假发套） | `@aether//geo` BVH 距离 |
| `G-HR-02` | **发丝穿模率** | 穿入头骨/面部/脖颈代理内部的曲线采样点 `< 0.5%` | Body/Head SDF 采样 |
| `G-HR-03` | **2D/3D 方向场一致度** | 隔离新视角重投影发丝切线与 GT 方向场余弦相似度 `>= 0.85` | Orientation Cosine |
| `G-HR-04` | **覆盖度与非块状校验** | 轮廓 IoU `>= 0.88`，且曲率/局部发丝密度方差达标（拦截“粘土块”） | 软光栅轮廓 + 曲线统计 |
| `G-HR-05` | **光学与 VLM 审美门禁** | `caelum-core` 双高光渲染无死黑/塑料反光，`Visual-JEV` `>= 4.0 / 5.0`（无秃斑/钢丝炸毛） | `caelum_core_cli` + `Visual-JEV` |

- **L1 自动修复**：发根头皮重投影吸附 → 头骨/帽冠 SDF 梯度外推排斥 → 截断异常超长/孤立飞丝 → 平滑高频折线发丝曲率。

---

### 5.4 品类三：`ApparelPack`（成衣 / 服饰专项重建包 — 收敛 RFC-0073 服饰轨）

- **双路线支持**：
  - **高定分件开放壳轨（默认，承接 RFC-0073）**：`TRELLIS.2-4B` / `Hunyuan3D-2.1` + `Hunyuan3D-Part` 分离主布料壳、翻领/内衬与刚性五金（拉链齿、纽扣、腰带扣）；
  - **参数化 2D 纸样轨（进阶，面向通用可换装仿真）**：接入 `SewFormer` / `Design2GarmentCode` 等纸样预测器 + 3D 缝合悬垂求解器。
- **专属阶段编排**：
  1. **S1 前处理**：加载目标人体 Body Proxy（A-Pose/T-Pose）并标定袖口、领口、下摆开放边界区域与五金语义 Mask；
  2. **S2–S3 重建与材质**：刚柔分件重建；去光照后按面料类型写入 `OpenPBR`（真丝 `anisotropy=0.65, sheen=0.75`；薄纱 `thin_walled=true, transmission=0.82`；五金 `metallic=1.0`），严禁将刚性五金归入布料软体权重组；
  3. **S4 配准**：强制 `topology_policy = "open_surface_allowed"`（豁免水密、禁止封口），基于 Body Proxy SDF 执行外推防穿模并跑 30 帧轻量重力悬垂预稳定。
- **专属硬门禁 (`G-AP-01 ~ G-AP-05`)**：

| 门禁 ID | 检查项 | 量化阈值 | 评测手段 |
|---|---|---|---|
| `G-AP-01` | **开放边界保留完整度** | 领口/袖口/裤脚/下摆开放边环数与预期拓扑一致，零误封口 | 边界环拓扑分析 (`NEG-RB06`) |
| `G-AP-02` | **人体穿模深度** | 穿戴至目标 Body Proxy 后最大穿入深度 `<= 1.0 mm`、穿模面占比 `< 0.2%` | `@aether//geo` 符号距离 |
| `G-AP-03` | **刚柔五金分离校验** | 带五金服饰的金属部件独立材质槽 & 刚体标签 `100%` 分离，仿真面积形变 `< 1%` | 部件元数据 + 仿真前后面积比 |
| `G-AP-04` | **布料物理悬垂稳定度** | 30 帧重力仿真零爆炸（最大顶点速度受控）、零滑落、零新增自穿插 | XPBD 轻仿真校验 |
| `G-AP-05` | **织物光学与 VLM 门禁** | 去光照纯度达标（高光死白 `< 1%`），`caelum-core` 薄纱/丝绸能量守恒，`Visual-JEV >= 4.0` | `pbr_purity` + `Visual-JEV` |

- **L1 自动修复**：检测误封口面并沿领/袖环切开 → Body Proxy SDF 梯度反穿模松弛（De-intersection Relax）→ 拉普拉斯局域光滑抚平布料毛刺 → 重建一致外向法线。

---

### 5.5 品类四：`FootwearPack`（鞋履专项重建包 — 收敛 RFC-0073 鞋履轨）

- **专属阶段编排**：
  1. **S1 前处理**：锁定单侧左脚 4–8 视角（正前、外侧 90°、内侧 90°、后跟、顶视鞋口、底视鞋底），提取鞋面/鞋跟/鞋底/钻扣部件掩码；
  2. **S2 重建**：只生成**单只左脚高精分件模型**（集中全部算力与体素分辨率），随后经**确定性 X 轴镜像 + 绕序翻转 + 切线重算**生成右脚，彻底消除左右脚形状/跟高/装饰不一致；
  3. **S3 材质**：强制 `DiffusionRenderer` 去光照，分离透明水晶（`transmission=0.96, ior=1.74, dispersion=0.038`）、漆皮（`clearcoat=1.0`）、小牛皮与金属扣；
  4. **S4 配准**：载入与目标跟高匹配的**标准鞋楦代理（Shoe Last Proxy）**与 `HighHeelFootIK` 跖屈角（如 10.8 cm 跟高对应 `32°–36°`），执行鞋口开放校验、内腔净空推挤与鞋底前掌/跟尖双点水平贴地校正。
- **专属硬门禁 (`G-FW-01 ~ G-FW-05`)**：

| 门禁 ID | 检查项 | 量化阈值 | 评测手段 |
|---|---|---|---|
| `G-FW-01` | **左右脚镜像对称精度** | 左脚 X 轴镜像与右脚双向 Chamfer 误差 `<= 0.1 mm` | `mesh_align_3d` 镜像对比 |
| `G-FW-02` | **鞋楦内腔净空合规** | 挂载标准足部 Proxy 后零实心堵腔、脚背开放净空 `>= 2.0 mm`、最大穿模 `<= 0.8 mm` | Shoe Last SDF 净空扫描 |
| `G-FW-03` | **着地共面与跟高几何锁** | 前掌着地面与鞋跟尖距 `Y=0` 平面偏差 `<= 1.0 mm`；实测跟高与 Spec 误差 `<= 2%` | 接触点共面检测 |
| `G-FW-04` | **部件材质分离校验** | 独立材质槽数 `>= spec.min_parts`；水晶/金属/皮革物理参数落入合法物理域 | `OpenPBR` 契约校验器 |
| `G-FW-05` | **近景光追与 VLM 门禁** | `caelum-core` 50mm 低机位近景折射/高光无穿帮，`Visual-JEV >= 4.0`（无双跟/歪跟/融化扣） | `caelum_core_cli` + `Visual-JEV` |

- **L1 自动修复**：以评分更高的一侧重新确定性镜像另一侧 → 基于标准鞋楦 SDF 执行内腔外推挖空 → 刚体微调俯仰角使前掌与跟尖共面贴地 → 按部件掩码重注入 OpenPBR 参数。

---

### 5.6 品类五：`JewelryPack`（饰品 / 微距珠宝专项重建包 — 收敛 RFC-0073 珠宝轨）

- **专属阶段编排**：
  1. **S1 前处理**：微距高分辨率裁切（保留 `>= 1024px` 有效主体，针对耳环/项链细链适当放宽边距防止裁断流苏）+ 区分金属托架、切割宝石、珍珠、丝绒/编织带部件掩码；
  2. **S2 混合重建（Hybrid Recon）**：
     - 雕塑感金属托架/吊坠主体走 `TRELLIS.2-4B` / `Hunyuan3D-Part` 高精重建；
     - 针对易粘连的**标准多面体宝石（圆钻/梨形/祖母绿切工）与细链节（Cable/Box Chain）**，提供可选的**参数化切面宝石与刚体链环模板拟合替换算子**，彻底消除体素分辨率不足导致的“糊成泥球”；
  3. **S3 材质**：强制 `DiffusionRenderer` 清除强环境高光；严格按部件覆写 `OpenPBR`（18K 金/铂金 `metallic=1.0, roughness=0.07–0.12`；钻石 `ior=2.42, dispersion=0.044`；南洋珍珠 `clearcoat=0.95, iridescence=0.25`）；
  4. **S4 配准**：按真实公制毫米级内径严格缩放（脖圈 `Ø116 mm`、手镯 `Ø60 mm`、脚链 `Ø82 mm`、耳坠长 `55–75 mm`），绑定 `wearable_anchor.json` 并相对颈/腕/踝/耳垂代理做净空验算。
- **专属硬门禁 (`G-JW-01 ~ G-JW-05`)**：

| 门禁 ID | 检查项 | 量化阈值 | 评测手段 |
|---|---|---|---|
| `G-JW-01` | **高亏格微距拓扑防粘连** | 无非流形破面、链环/镂空孔洞亏格与预期结构一致、无 0.5 mm 粘连糊块 | 连通分量 & 欧拉示性数 + 局部厚度 |
| `G-JW-02` | **公制毫米级尺度与佩戴净空** | 内径/外径与 Spec 偏差 `<= 3%`；挂载人体锚点穿模深度 `<= 0.5 mm` | 锚点配准 + BVH 距离 |
| `G-JW-03` | **去光照纯度（Delight Purity）** | `BaseColor` 高光死白像素 `< 1%`、阴影死黑 `< 2%`、粗糙度方差 `> 0.015` | `pbr_purity` 统计 |
| `G-JW-04` | **物理光学能量守恒** | `caelum-core` 微距路径追踪无 NaN、`clipped_ratio <= 0.01`、金属/宝石折射色散正确 | `caelum_core_cli` OpenPBR |
| `G-JW-05` | **微距 VLM 审美否决** | 4× 局部特写无“爪镶融化、断链、贴图错乱、歪斜吊坠”，`Visual-JEV >= 4.2 / 5.0` | `Visual-JEV` 微距探针 |

- **L1 自动修复**：重跑强档 `DiffusionRenderer` 去光照 → 宝石切面与金属棱边执行 `Hard Edge Split` 法线锐化（防平滑球化）→ 强制重缩放至目标公制内径并重新居中锚点 → 强覆写部件 OpenPBR 预设。

---

## §6 统一评估体系设计（公共双轴 + 品类专属扩展）

### 6.1 分级基准数据集组织 (`Core + Domain Suites`)

在现有 `benchmarks/recon_bench/` 基础上扩展为**“1 个公共核心集 + N 个垂类专精集”**，大文件统一托管于 Google Drive SSOT（`gdrive:dervgen/data/benchmarks/recon_bench_v2/`），Git 仅存轻量 JSON 清单与基线分数：

```text
benchmarks/recon_bench/
├── manifest_v1.json                # Core 通用 24 资产 (Tier A-F, 已有)
├── baseline_v1.json                # Core 通用基线 (已有)
├── recipes_v1.yaml                 # 公共基础配方 (已有)
└── domains/
    ├── hair_suite_v1.json          # 8-10 例分级毛发 GT (短发/长直/大波浪/马尾/编发/卷发/戴帽)
    ├── apparel_suite_v1.json       # 10-12 例分级成衣 GT (T恤/百褶裙/真丝礼服/机车皮衣带拉链/欧根纱外披)
    ├── footwear_suite_v1.json      # 8-10 例分级鞋履 GT (运动鞋/乐福鞋/漆皮红底高跟/水晶细高跟/过膝靴)
    ├── jewelry_suite_v1.json       # 8-10 例分级珠宝 GT (素圈手镯/珍珠项链/爪镶钻戒/吊灯耳环/链条脚链)
    └── recipes_domains_v1.yaml     # 各品类专属 Pre × Model × Post × OpenPBR 消融配方
```

同时，针对每个品类支持 **双轨评测**（对齐 `FaceTexBench-v2` 范式）：
- **Track A（有 3D 真值合成轨）**：从高精 GT 资产经 `fulgur`/`caelum-core` 渲染多视角输入，重建后与 3D GT + 隔离新视角（`>= 20°`）比对；
- **Track B（无 3D 真值实拍/生成图轨）**：采用 **Holdout-CV（留出 20% 隔离视角做重渲染对比）+ 物理/穿模无参考审计 + `Visual-JEV` 多视角审查**，覆盖真实电商/秀场素材。

### 6.2 统一评分卡与一票否决机制

每份产出生成统一结构的 `DomainReconScorecard`：
1. **公共五维底座分（0–100）**：`3D Geometry` / `Multi-View Fidelity` / `Topology & Health` / `Detail & Material` / `Visual-JEV & Readiness`；
2. **Domain 专属分（0–100）**：由对应 `DomainPack` 根据该域核心指标加权汇总（如毛发的方向场/附着分、鞋履的镜像/内腔/贴地分）；
3. **Hard Gate 一票否决（`NEG-RB05` + `NEG-DM08`）**：只要任意一项 Tier-0 或 Domain 硬门禁失败（例如鞋履内腔穿模 `> 0.8 mm`、衣物误封口、珠宝死白高光 `> 1%`、毛发头皮悬空），无论综合分多高，状态一律判为 `GATE_FAILED`（退出码 `40`）。

### 6.3 按品类增强的统一诊断可视化报告

复用现有零 CDN 自包含 HTML 仪表盘（[recon_report.py](../python/synapse/bench/recon_report.py)），增加 **Domain 诊断扩展槽**：
- **通用视图**：5 维 SVG 雷达图 + `Model × Recipe` 消融热力表 + 360° H.264 转盘视频 + 3D 表面误差热力图；
- **毛发扩展槽**：2D 方向场色轮对比图 + 头皮根部附着热图 + 穿模红点透视图；
- **衣物扩展槽**：开放边界高亮线框图 + Body Proxy 穿模深度热图 + 30 帧布料重力悬垂 MP4；
- **鞋履扩展槽**：左右脚叠加对称误差图 + 矢状面剖切图（直观展示足部与鞋楦内腔净空）+ 50mm 低机位光追近景；
- **珠宝扩展槽**：4× 局部微距光追放大切片 + `BaseColor` 死白高光诊断掩码图 + 360° 环绕扫光 MP4。

### 6.4 统一 CLI 与四档回归门禁

```bash
# 0. 查看全部已注册 DomainPack 插件
synapse recon list-domains --json

# 1. 单件多品类 3D 重建（自动按 Spec 内 domain 路由插件 + Tier-0 L1 自愈 + 硬门禁）
synapse recon run-domain --spec specs/look01_crystal_stiletto.json --output-dir out/look01 --json

# 2. PR 极速门禁 (<30s, 纯 CPU 契约/拓扑/程序化夹具校验)
synapse bench recon-domain --domain all --mode fast --json

# 3. 全量域基准回归（含所有 Domain 硬门禁与 L1 自愈与降级注入测试）
synapse bench recon-domain --domain footwear,apparel,jewelry,hair_groom --mode full --json
```

> 注：Colab GPU 实卡消融调度可通过 `scripts/run_recon_bench_nightly_gpu.py` 执行（多品类外部重模型实卡跑分持续补齐中）。

---

## §7 三层迭代飞轮设计（从分钟级自愈到月级基座演进）

重建系统的上限不只取决于首版模型，更取决于**是否能把每一次失败自动转化为下一次的增益**。系统按反馈周期划分为 **Tier-0 ~ Tier-3 四级闭环**：

```mermaid
flowchart LR
    RUN["生产 / 评测任务产出"] --> GATE{"Domain Hard Gate<br/>+ 公共双轴门禁"}
    GATE -- "PASS" --> VAULT["L0 自动放行入 asset-vault<br/>+ 沉淀高分正样本"]
    GATE -- "FAIL (可自愈)" --> L1["Tier-0 · L1 品类专属自愈<br/>(≤ 2 轮确定性几何/材质修复)"]
    L1 --> GATE
    GATE -- "FAIL (超 2 轮或不可自愈)" --> L2["L2 导出 .inspection.tar.zst<br/>人工精修 (15 分钟工程熔断)"]
    L2 -- "精修完成回传" --> VAULT
    L2 -- "沉淀 (失败态, 精修态, 缺陷Mask)" --> POOL["分域难例与偏好对池<br/>FeatureStore (按 domain 分片)"]
    L1 -- "沉淀自愈前后差值" --> POOL

    POOL --> T1["Tier-1 天级迭代<br/>Recipe / 前后处理消融<br/>(零训练 · 帕累托自动选型)"]
    POOL --> T2["Tier-2 周级迭代<br/>分域 LoRA / ControlNet / Local-DPO<br/>(强制混采 ≥20% 黄金锚点)"]
    NEW["社区新 SOTA 模型发布"] --> T3["Tier-3 月级迭代<br/>新增单 Adapter 接入对比<br/>(质量 × 显存 × 耗时 × SPDX)"]

    T1 & T2 & T3 --> PROMO{"单调晋级门禁<br/>(Domain 提分 ∧ Core 零回退)"}
    PROMO -- "PASS" --> DEPLOY["更新默认 Recipe / LoRA 清单 / 默认模型"]
    PROMO -- "REJECT" --> ROLLBACK["自动回滚并保留归因报告"]
```

### 各层迭代机制细则

1. **Tier-0 分钟级单件自愈（L0 / L1 / L2 分流）**：
   - **L0**：门禁全绿直接写入 `provenance.json` 入库 `asset-vault`；
   - **L1**：根据失败门禁 ID 自动执行对应 `DomainPack.plan_l1_auto_repair()`（最多 2 轮，避免死循环），例如鞋履自动重镜像/推挤内腔、衣物自动反穿模松弛、珠宝自动重去光照；
   - **L2**：2 轮 L1 仍未过门禁，自动打包 `.inspection.tar.zst` 交由美术/算法在 DCC 精修，受 `PersistentHitlLedger` **15 分钟（900s）工程熔断**保护（超时降级返回 `40`），并将精修前后几何/贴图差值自动回流数据池。
2. **Tier-1 天级配方消融迭代（零训练、ROI 最高）**：
   - 在 `ReconBench` 上对各 Domain 的 `recipes_domains_v1.yaml` 做高频消融（例如对比不同抠图边距、输入机位组合、`Hunyuan3D-Part` 拆件参数、去光照步数、`MeshOpt-Pipe` 简化阈值）；
   - 只要新配方在对应 Domain Suite 显著提分、且 Core 24 资产无回退、单件成本受控，即直接合并更新默认配方。
3. **Tier-2 周级分域微调迭代（复用 `synapse.training` + `synapse.rsi` + `SYN-RFC-0070`）**：
   - 严禁用全品类混杂微调破坏基座通用性，改为**按 Domain 训练独立轻量适配器**（符合 `synapse.lora.v1.0` `.safetensors` + SHA256 + 模块白名单契约）：
     - `footwear_multiview_lora`：强化左右/前后跟高与鞋楦视角一致性；
     - `jewelry_delight_lora`：专治高反光贵金属与切面宝石去光照残留；
     - `hair_orient_lora`：强化复杂编发/卷发的 2D→3D 方向场连续性；
     - `apparel_part_dpo`：利用 L2 人工精修成对样本跑 `Local-DPO` / `M-DPO` 压制领袖粘连与穿模。
   - **防灾难性遗忘守卫**：每次微调强制混采 `>= 20%` 历史黄金锚点对，晋级前必须同时通过 **`Domain Suite` 单调提升** 与 **`Core Suite` 零回退** 双门禁（`evaluate_monotonic_promotion`）。
4. **Tier-3 月级基座模型热插拔替换**：
   - 当社区发布更强的新一代 3D/毛发/纸样开源模型时，工程侧只需实现 **1 个标准 `ReconModelAdapter`**（约 150–300 行代码），在 Colab L4/A100 上通过 3 资产前置冒烟门禁后，直接跑对应 `Domain Suite + Core Suite` 全量对比；在质量、显存、耗时与商用许可（SPDX）帕累托占优即可无痛切换默认后端，上层契约、评测、门禁与业务调用方零改动。

---

## §8 与既有规范的收敛关系及分阶段落地路线图

### 8.1 与现有 RFC 的边界收敛表

| 既有规范 | 收敛后的角色定位 | 改造要点（避免推倒重来） |
|---|---|---|
| [SYN-RFC-0071](SYN-RFC-0071-3D-MODEL-RECONSTRUCTION-BENCHMARK.md) (`ReconBench-v1`) | **公共底座（Common Backbone）** | 抽出 `DomainPack` 协议与 `DomainReconContext`；现有 24 资产与代码直接封装为默认 `GenericRigidPack`，**零破坏性变更** |
| [SYN-RFC-0073](SYN-RFC-0073-HAUTE-COUTURE-HERO-ASSET-SYNTHESIS.md) (`CoutureHeroSynth-v1`) | **三大穿戴插件实现** (`ApparelPack` / `FootwearPack` / `JewelryPack`) | 不再另起炉灶写独立评测器与 HTML 模板；直接挂载至 `ReconBench` Runner、Scorecard 与 `synapse recon` 统一 CLI |
| [SYN-RFC-0072](SYN-RFC-0072-FACIAL-PBR-TEXTURE-RECONSTRUCTION.md) (`FaceTexRecon-v1`) | **人脸材质特化域** (`FaceTexPack` 薄桥接) | 保留现有成熟的 UV×重渲染独立评测管线，向上对齐 `AssetReconSpec` 与统一 `Scorecard` 汇总视图，并向 `HairGroomPack` 复出 FLAME 头皮配准能力 |
| [SYN-RFC-0074](SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md) | **毛发专轨** (`HairGroomPack` + `HairBench-v1`) | 已落地 2D 方向图接口、发丝曲线/发片 `HairGroomPack`、`G-HR-01..05` 门禁与 L1 头皮吸附自愈（`PR #404`） |
| [SYN-RFC-0070](SYN-RFC-0070-RL-AUGMENTED-LORA-TRAINING.md) & [DESIGN_RSI_FLYWHEEL.md](DESIGN_RSI_FLYWHEEL.md) | **Tier-2 分域迭代引擎** | `domain_flywheel.py` 支持按 `domain` 分片回流样本并执行双集单调晋级校验 |

### 8.2 四阶段实施路线图与落地状态 (`PR #404` 基线已交付)

| 阶段 | 核心交付范围 | 关键代码与资产落点 | 落地状态与验收 |
|---|---|---|---|
| **Phase 1：抽象公共底座与插件协议** | 1. `AssetReconSpec v1` Schema 与 `DomainReconContext`（向后兼容 `ReconStageContext`）<br>2. `DomainPack` Protocol、`DomainPackRegistry` 与 6 阶段 `orchestrator.py`<br>3. 将 `ReconBench-v1` 封装为 `GenericRigidPack` | `python/synapse/recon/domains/{base,registry,orchestrator,generic_rigid}.py`<br>`schemas/asset_recon_spec.v1.schema.json` | ✅ **已交付 (`PR #404`)**：`tests/test_domain_recon_packs.py` 全绿；与 `ReconBench-v1` 零回归 |
| **Phase 2：收敛 RFC-0073 落地三大穿戴插件** | 1. 实现 `ApparelPack`、`FootwearPack`、`JewelryPack`（含 `G-AP/FW/JW` 硬门禁与 L1 自动修复）<br>2. 构建分级基准清单与 `recipes_domains_v1.yaml` | `python/synapse/recon/domains/{apparel,footwear,jewelry}.py`<br>`benchmarks/recon_bench/domains/{apparel,footwear,jewelry}_suite_v1.json` | ✅ **CPU/契约与流程已交付 (`PR #404`)**（Colab GPU 重模型实卡跑分持续校准中） |
| **Phase 3：补齐毛发专轨 (`HairGroomPack`)** | 1. 正式立项 `SYN-RFC-0074`<br>2. 实现 `HairGroomPack`、`G-HR-01..05` 门禁、头皮吸附自愈与 `hair_suite_v1.json` | `docs/SYN-RFC-0074-HAIR-GROOM-RECONSTRUCTION.md`<br>`python/synapse/recon/domains/hair_groom.py`<br>`benchmarks/recon_bench/domains/hair_suite_v1.json` | ✅ **规范与 CPU 插件已交付 (`PR #404`)**（外部真实神经毛发模型接入待挂载） |
| **Phase 4：打通分域 L1/L2 飞轮与 RSI 晋级** | 1. 接入 `DomainPack.plan_l1_auto_repair` 自愈与 `domain_recon_run` / `domain_recon_bench` Stage<br>2. `domain_flywheel.py` 支持 `evaluate_domain_monotonic_promotion` 双集防遗忘校验 | `python/synapse/rsi/domain_flywheel.py`<br>`python/synapse/pipeline/stages/recon.py` (`domain_recon_run`, `domain_recon_bench`) | ✅ **已交付 (`PR #404`)**：`tests/test_domain_recon_bench_and_flywheel.py` 端到端闭环通过 |

### 8.3 不可违反的工程约束底线

1. **零服务端常驻 Python (`R-OPS-04`)**：所有重建、渲染评测与自愈均以单次退出的无状态 CLI / `JobBundleWorker` Stage 执行；
2. **双轨原生算子优先 (`@aether//geo`)**：BVH 距离、SDF 穿模检测、流形/开放边环分析优先调用 C++20 `aether_geo` 扩展，Python 端仅作 NumPy/SciPy 向量化 Oracle 回退，严禁引入 GPL 依赖；
3. **算存分离与零大文件入 Git**：所有高精度 GT 网格、发丝 `.abc`、多视角渲染包与模型权重统一归档 Google Drive SSOT 与 `asset-vault`，Git 仅追踪代码、Schema、清单、基线指标与单测。
