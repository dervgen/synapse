# synapse Agent 指引与开发者规范

> 本文件为 AI Agent 及开发者在 **`synapse`**（Layer 2.5 互操作算法 SDK、无状态 CLI Worker、`Synapse-Bench` 与 RFC 0093 GPU 推理侧车）作业时的仓库级上下文与专属边界；全局跨仓铁律（`R-ARCH-*` / `R-PY-*` / `R-ENV-*` / `R-GIT-*` / `R-OPS-*`）见 [`all-overview/devenv-rules/rules/00-global-core.md`](https://github.com/dervgen/all-overview/blob/main/devenv-rules/rules/00-global-core.md) 与 [`architecture/principles.md`](https://github.com/dervgen/all-overview/blob/main/architecture/principles.md)（本地 `../all-overview/`）。

## 1. 仓库定位、边界与红线 (`Layer 2.5`)

- **上下游协同**：
  - 底层 SSOT `@aether`（`../aether`）：`scripts/build_native.py` 委托编译安装 `aether_geo` / `aether_metrics` 原生扩展，`@aether//fgpp` 锁定 15 标量 EXR 通道（`34 B/px`），`@aether//style` 提供 `StyleProfile` SSOT（`synapse.style` 与之镜像对齐）；Python `synapse.recon.geometry` 仅作对比 Oracle。
  - 输入端：`fulgur`（Track B）与 `caelum-core`（Track A）导出多通道 OpenEXR + `metadata.json`。
  - 调度与上层：`render-farm` (Go) 通过 `JobBundle` 调度 `foundary` 容器内无状态 CLI Worker（承接 `film-studio` / `grand-studio` 创作任务）；`grand-studio` / `*forge` 桌面端严禁直接内嵌重型 PyTorch 环境。
- **四条绝对红线**：
  1. **非服务端 (`R-GO-01` / `R-OPS-04`)**：`synapse` 主包严禁常驻 HTTP/WebSocket 业务微服务、数据库连接池或任务队列守护进程，仅作纯 SDK + 单次退出 CLI Worker；同仓独立子包 `python/dervgen_serving/`（`v1.0.0`，经 **RFC 0093 / 0099 / 0116** 批准）仅作为受控于 Go `foundary` 的**无状态单卡 GPU 容器推理适配侧车**（`127.0.0.1:8080`，`VRAMBudgetManager` LRU，严禁有状态业务 BFF/数据库/任务队列），且单向依赖 `synapse`。
  2. **FGPP 契约零漂移**：15 通道名、米制 `CameraLinearDepth.Z`、`WorldNormal.XYZ`、`UINT32` 无插值 `Cryptomatte.ID` 与矩阵主序须 100% 对齐 `aether/fgpp/include/aether/fgpp/fgpp_types.h`。
  3. **白模反投防呆 (`RFC 0044 §4.1 & §4.4`)**：角色白模顶点数 $\ge 1500$ 且含铰接四肢（`validate_whitebox_coarseness_floor`）；Track B 粗白模禁直接反投 AI 视频回 UV（须先生成式 3D 重建 + 重拓扑）；单资产/镜头精修超时 **15 分钟**熔断降级。
  4. **防静默失败三问 (`R-GOV-03`)**：验收须过存在问、接线问、执行问（非空有效张量 + 阈值断言）。

## 2. 测试环境调度 (`R-ENV-03`)

- **`ubuntu24` (`P0`)**：默认全量闭环（`just py-lint`、`just py-typecheck`、`just py-test tests/ -q`、`just build-native`、`prepare_datasets.py`、`run_cpu_verification.py`），在 `/root/work/workspaces/{user}/{task}/` 隔离运行（依赖同级 `../aether`，共享 `/root/work/cache/bazel`）。当前仓库覆盖 **36 个 Stage（35 独立处理器 + 1 别名）**、**42 项 Serving 服务**、**10 份 JSON Schema** 与 **48 条 `justfile` 配方**。
- **`synapse-colab-gpu` / Colab GPU**：常驻 CPU 回归（`ssh root@synapse-colab-gpu`）；真实 Wan 2.1 / SAM2 / E1–E7 实验按 [synapse-colab-testing](.agents/skills/synapse-colab-testing/SKILL.md) 与 [workenv/google-colab/README.md](workenv/google-colab/README.md) 执行（算存分离于 `MyDrive/dervgen/work/{user}/synapse/`，结束务必 `runtime.unassign`）。
- **`win-dev` / macOS**：`win-dev` 按需跨平台 GPU 联调；本地 macOS 仅允许毫秒级单测冒烟（如 `pytest tests/test_bench.py -k "test_scenario_create" -v`）。
- **常用 `just` 任务 (`R-GIT-01`~`03`)**：
  - `just py-lint`（强制串行 `ruff check` + `ruff format --check` + `import_dag_guard` + `architecture_hygiene_guard` + `wire_guard` + `sync_ruff_ssot`）、`just py-typecheck`（`mypy --strict python/synapse python/dervgen_serving tools/`，零 `|| true`）、`just py-test`（`uv run pytest`）、`just build-native`（构建 `@aether//geo` + `@aether//metrics` 原生扩展）、`just recon-bench-fast` / `just recon-bench-replay`（`ReconBench-v1` 3D 重建快速/全量回放门禁）、`just wgp-roundtrip-bench-fast` / `just wgp-roundtrip-bench-replay`（`WGP-RoundTrip-Bench v1` 24 例真值往返门禁）、`just wgp-calib-verify`（`WGP-Calib-v1` 10 件套标定门禁）；Git/PR 与 Tier 1 门禁遵循 `00-global-core.md`。

## 3. Python 编码与 Agent-Native 接口规范

1. **Python `>=3.12`（与 `pyproject.toml` 对齐）**：公开 API 与 `dataclass` 配备完整 Type Hints，`mypy --strict` 零告警并保留 `python/synapse/py.typed`。
2. **零隐藏全局状态**：配置显式构造注入，严禁在 `import synapse` 时分配 GPU 显存、加载大模型权重或发起网络请求。
3. **重型依赖延迟加载**：基础包仅依赖 `numpy` 与 `pydantic`；`openexr`、`opencv-python-headless`、`torch` 等置于 `[image]` / `[metrics]` / `[gpu]` 可选 extra，缺失时抛出带安装指引的结构化错误。
4. **CLI-First 与确定性退出码契约**：
   - 所有子命令支持 `--json` 纯 JSON stdout（禁混入非结构化日志），报错 JSON 须含 `"agent_fix_hint"`；
   - 统一退出状态码：
     - `0`：执行成功；
     - `10`：参数或 FGPP / `StyleProfile` 契约校验失败；
     - `20`：输入场景、资产或 EXR 文件缺失 / SHA256 不匹配；
     - `30`：GPU 显存不足或下游推理后端不可达；
     - `40`：触发 HITL 15 分钟超时工程熔断或质量门禁未达标；
     - `50`：命令或 Stage 尚未实现（禁未实现桩返回 `0`）；
     - `60`：`RewardHackingDetector` 检出 Goodhart/NaN/崩溃或连续违例熔断；
     - `61`：`Flow-GRPO` Rollout 组全空或全零方差退化无法更新；
     - `62`：物理仿真求解器（Y-Up ZMP / MuJoCo）发散或步长超限。
5. **`uv.lock` 版本锁定 (`RFC 0087 / PLAN-0129`)**：根 `pyproject.toml` 与 `uv.lock` 共同纳入 Git 追踪以确保 `ubuntu24` / CI 可复现 `uv sync --frozen` 确定性解析；子包 `python/pyproject.toml`（`dervgen-serving`）显式声明 `synapse>=8.0.0` 单向依赖。

## 4. 文档索引与 Built-in Skills 导航

- **架构与文档索引**：总览见 [ARCHITECTURE.md](ARCHITECTURE.md) · 全仓目录见 [docs/index.md](docs/index.md) · 全部 Plan/Audit/Design/Synapse-RFC 清单见 [docs/plans-and-audits-index.md](docs/plans-and-audits-index.md)。
- **仓库内置 Skills（`.agents/skills/`）**：`synapse-overview`（全模块/`aether_bridge`/退出码）、`synapse-serving`（`dervgen_serving` 42 项服务、鉴权/CORS/沙箱与 `experimental_proxy` 边界）、`synapse-blueprint-wgp-geo`（`SYN-RFC-0077`/`0078` 512 层蓝图生长、`WGP-Geo` CLI 与 `WGP-Calib-v1` 四重裁判）、`synapse-mocap-hymotion`（`synapse.mocap`、HY-Motion 1.0 `o6dp` 与 `NEG-HM01` 防火墙）、`synapse-fgpp-and-datasets`（EXR 线格式与 Colab 数据包）、`synapse-adapters-and-experiments`（Wan 7 通道与 W=97 滑窗实验）、`synapse-lora-and-flywheel`（LoRA/RSI 飞轮）、`synapse-recon-bench`（`ReconBench-v1`）、`synapse-face-tex-bench`（`FaceTexBench-v2`）、`synapse-colab-testing`、`google-colab-environment`（薄指针）、`okf-knowledge-format`。
- **生态入口**：`../all-overview/workenv/machines.md` · `../all-overview/architecture/toolchains-and-environments-overview.md` · `../all-overview/architecture/bcr-and-tooling-distribution-matrix.md`
