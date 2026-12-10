---
name: google-colab-environment
description: >-
  Thin repo pointer to DervGen's canonical Google Colab environment & GPU lifecycle skill in all-overview, paired with Synapse-specific Colab entrypoints (E1-E7 real-GPU runs, Serving parity, and Tier-G benchmark verification).
---
# Google Colab Environment (Synapse Thin Pointer)

> **Canonical SSOT**: Do **not** duplicate the full Colab infrastructure guide in this repo. Always read the authoritative DervGen skill in **`all-overview`**:
> - `../all-overview/.agents/skills/google-colab-environment/SKILL.md` (canonical Colab CLI, Headscale mesh VPN, Google Drive SSOT V2.0 layout, account pool, and `runtime.unassign()` lifecycle)
> - `../all-overview/architecture/toolchains-and-environments-overview.md` (Ubuntu24 -> Colab `/content/venv312` bundle workflow)

## Synapse-Specific Colab Entrypoints

| Resource | Purpose |
| :--- | :--- |
| [`.agents/skills/synapse-colab-testing/SKILL.md`](../synapse-colab-testing/SKILL.md) | Synapse E1–E7 GPU workflow, `colab_runner.py --mode real-gpu`, and `NEG-V8-07` zero-mock gates |
| [`workenv/google-colab/README.md`](../../../workenv/google-colab/README.md) | Model VRAM matrix (T4 / L4 / A100), FGPP golden bundle staging, and Headscale Device Flow |
| [`workenv/google-colab/io_spec.md`](../../../workenv/google-colab/io_spec.md) | E1–E7 tensor/wire I/O dictionary, `WorldNormal=[0,0,1]`, `StyleProfile v2.1.0`, and exit codes `0/10/20/30/40/50/60/61/62` |
| `scripts/colab_runner.py` | End-to-end E1–E7 runner (`--mode real-gpu --auto-release`) |
| `scripts/run_serving_parity_suite.py` | Offline library vs HTTP `dervgen_serving` GPU parity & VRAM LRU suite |

## Mandatory Guardrails (`R-ENV-03`)

1. **Compute vs. Storage Separation**: Clone code, virtualenvs, and scratch caches strictly on local NVMe (`/content/` or `/tmp/`); write only final artifacts/checkpoints to `/content/drive/MyDrive/dervgen/work/${USER:-agent}/synapse/<YYYY-MM-DD>/<task>/`.
2. **Stop The Meter**: Always pass `--auto-release` or run `python3 -c "from google.colab import runtime; runtime.unassign()"` (and verify `colab status` shows 0 active instances) upon completion or failure.
3. **Zero Fake-Green (`R-GOV-03`)**: Real GPU runs require `--mode real-gpu` (`mock_fallbacks_used == []`); missing CUDA/weights must fail closed with Exit `30`/`40`.
