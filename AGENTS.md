# Agent Instructions — `synapse` (Layer 2.5)

> **全局铁律**：[`00-global-core.md`](https://github.com/dervgen/all-overview/blob/main/devenv-rules/rules/00-global-core.md) · [`12-python-oracle.md`](https://github.com/dervgen/all-overview/blob/main/devenv-rules/rules/12-python-oracle.md) · [`toolchains-and-environments-overview.md`](https://github.com/dervgen/all-overview/blob/main/architecture/toolchains-and-environments-overview.md)

## 1. 仓库定位与边界
- **职责**：Layer 2.5 AI 原生 3D 资产构建流水线算法核、无状态 CLI Worker、3D 评测基准与受控 GPU 推理侧车（`python/dervgen_serving/`）。
- **依赖防火墙 (`R-ARCH-01`/`02`)**：综合消费下层 `@aether`（`geo`/`animation`/`color`/`metrics`/`fgpp`/`style`）、`fulgur`（Track B）、`caelum-core`（Track A）与 `wgp`（Layer 0.5）；`synapse.recon.geometry` 仅作轻量对照 Oracle；交互视口与编排归 `forgekit`/`grand-studio`，资产入 `asset-vault`，调度走 `render-farm`/`foundary`。

## 2. 仓级核心红线
1. **非业务微服务边界 (`R-GO-01` / `R-OPS-04`)**：`synapse` 主包严禁常驻 HTTP/WebSocket 微服务、数据库连接池或任务队列守护进程（仅纯 SDK + 单次退出 CLI Worker）；`python/dervgen_serving/`（RFC 0093 批准，单向依赖 `synapse`）仅允许作为受控于 Go `foundary` 的容器内回环（`127.0.0.1:8080`）无状态单卡 GPU 推理侧车（`VRAMBudgetManager` LRU），严禁有状态 BFF/DB。
2. **FGPP 与白模反投防呆 (`RFC 0044`)**：FGPP 15 通道名、米制 `CameraLinearDepth.Z`、`WorldNormal.XYZ`、`UINT32` 无插值 `Cryptomatte.ID` 与矩阵主序须 100% 对齐 `aether/fgpp/include/aether/fgpp/fgpp_types.h`；角色白模顶点数 `>= 1500` 且含铰接四肢，Track B 粗白模禁直接反投 AI 视频回 UV；单资产/镜头精修超时 **15 分钟**熔断降级。
3. **零隐藏全局状态与延迟加载**：严禁在 `import synapse` 时分配 GPU 显存、加载模型权重或发起网络请求；基础依赖仅 `numpy` + `pydantic`，`openexr`/`opencv`/`torch` 置可选 extra 并在缺失时抛结构化安装指引；根 `uv.lock` 随 Git 锁定确保 `uv sync --frozen` 可复现。
4. **防蒸馏与 CLI 退出码契约**：防蒸馏红线（`ExitCode 42`）、运动镜头无锚定拒收（`ExitCode 43`）及完整 11 项退出码与 `--json` `"agent_fix_hint"` 细则由 [`.agents/rules/synapse-contracts.md`](.agents/rules/synapse-contracts.md) 在编辑 `python/**/*.py` 时自动加载。
5. **防静默失败三问 (`R-GOV-03`)**：验收须过存在问、接线问、执行问（非空有效张量 + 阈值断言）。

## 3. 高频构建、测试与门禁命令
```bash
# 本地极速冒烟
pytest tests/test_bench.py -k "test_scenario_create" -v

# 在线 Ubuntu 节点 Tier 1 全量闭环（经 fleetctl 选点；依赖同级 ../aether）
just py-lint                          # ruff + import_dag_guard + architecture_hygiene_guard + wire_guard
just py-typecheck                     # mypy --strict python/synapse python/dervgen_serving tools/
just py-test tests/ -q
just build-native                     # 构建 @aether//geo + @aether//metrics 原生扩展
just recon-bench-fast && just wgp-roundtrip-bench-fast && just wgp-calib-verify
```
- 真实 GPU 实验（Wan 2.1 / SAM2 / E1–E7）走 Colab GPU（算存分离于 `MyDrive/dervgen/work/{user}/synapse/`，结束务必 `runtime.unassign`，见 [`.agents/skills/synapse-colab-testing/SKILL.md`](.agents/skills/synapse-colab-testing/SKILL.md)）。

## 4. 权威入口索引
- [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/index.md](docs/index.md) · [docs/plans-and-audits-index.md](docs/plans-and-audits-index.md) · [workenv/google-colab/README.md](workenv/google-colab/README.md) · `.agents/skills/`（`synapse-overview` / `synapse-serving` / `synapse-blueprint-wgp-geo` / `synapse-mocap-hymotion` 等）
