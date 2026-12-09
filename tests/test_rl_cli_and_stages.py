"""Tests for SYN-RFC-0070 M70 CLI subcommands (`synapse rl`, `lora --mode=grpo`) & RFC-0039 stages."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest
from synapse.cli._app import main_synapse
from synapse.pipeline.bundle_worker import get_registered_stages
from synapse.pipeline.manifest import BundleManifest
from synapse.pipeline.stages import (
    handle_rl_flow_grpo_train,
    handle_rl_local_dpo_construct,
    handle_rl_pair_mine,
    handle_rl_reward_eval,
)


def test_rl_cli_eval_reward_and_schedule_json(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """`synapse rl eval-reward` and `schedule` emit valid JSON with exit code 0."""
    cand_json = json.dumps(
        {
            "sample_id": "cli_s0",
            "metrics": {
                "geom_score": 0.9,
                "silhouette_iou": 0.95,
                "non_manifold_edges": 0,
            },
        }
    )
    rc_eval = main_synapse(["--json", "rl", "eval-reward", "--sample-json", cand_json])
    assert rc_eval == 0
    eval_payload = json.loads(capsys.readouterr().out)
    assert eval_payload["status"] == "ok"
    assert eval_payload["breakdown"]["layer0_passed"] is True

    state_file = tmp_path / "sched.json"
    rc_sched = main_synapse(
        [
            "--json",
            "rl",
            "schedule",
            "--pass-rates",
            "0.9,0.92,0.95",
            "--state-out",
            str(state_file),
        ]
    )
    assert rc_sched == 0
    sched_payload = json.loads(capsys.readouterr().out)
    assert sched_payload["status"] == "ok"
    assert abs(sum(sched_payload["weights"].values()) - 1.0) < 1e-5
    assert state_file.is_file()


def test_rl_cli_construct_local_and_mine_pairs(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """`synapse rl construct-local` & `mine-pairs` run cleanly; `model_inpaint` fails closed (30)."""
    pairs_out = tmp_path / "local_pairs"
    rc_local = main_synapse(
        [
            "--json",
            "rl",
            "construct-local",
            "--strategy",
            "procedural_artifact",
            "--output",
            str(pairs_out),
        ]
    )
    assert rc_local == 0
    local_payload = json.loads(capsys.readouterr().out)
    assert local_payload["strategy"] == "procedural_artifact"
    assert (pairs_out / "chosen.npy").is_file()
    assert (pairs_out / "union_mask.npy").is_file()

    # Fail closed with Exit 30 when requesting model_inpaint without adapter
    rc_fail = main_synapse(["--json", "rl", "construct-local", "--strategy", "model_inpaint"])
    assert rc_fail == 30
    capsys.readouterr()

    groups = [
        [
            {"sample_id": "a", "prompt": "walk", "seed": 1, "reward": 0.9, "layer0_passed": True},
            {"sample_id": "b", "prompt": "walk", "seed": 2, "reward": 0.2, "layer0_passed": False},
        ]
    ]
    out_jsonl = tmp_path / "mined.jsonl"
    rc_mine = main_synapse(
        [
            "--json",
            "rl",
            "mine-pairs",
            "--groups-json",
            json.dumps(groups),
            "--output",
            str(out_jsonl),
        ]
    )
    assert rc_mine == 0
    mine_payload = json.loads(capsys.readouterr().out)
    assert mine_payload["mined_count"] == 1
    assert out_jsonl.is_file()


def test_rl_cli_train_grpo_and_lora_mode_grpo(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Both `synapse rl train-grpo` and `synapse lora train --mode=grpo` drive FlowGRPOTrainer."""
    pytest.importorskip("torch")
    try:
        import safetensors  # noqa: F401

        has_st = True
    except ImportError:
        has_st = False

    out_grpo = tmp_path / "rl_grpo"
    out_lora = tmp_path / "lora_grpo"

    if has_st:
        rc1 = main_synapse(
            [
                "--json",
                "rl",
                "train-grpo",
                "--config",
                '{"category": "motion", "rank": 4, "group_size": 2, "rollout_steps": 2, "allow_proxy_candidate": true}',
                "--steps",
                "2",
                "--mock-backbone",
                "--output",
                str(out_grpo),
            ]
        )
        rc2 = main_synapse(
            [
                "--json",
                "lora",
                "train",
                "--config",
                '{"category": "motion", "rank": 4, "max_steps": 2, "allow_proxy_candidate": true}',
                "--mode",
                "grpo",
                "--mock-backbone",
                "--output",
                str(out_lora),
            ]
        )
    else:
        with mock.patch(
            "synapse.training.trainer.StatelessLoRATrainer.export_checkpoint",
            side_effect=[
                out_grpo / "adapter_model.safetensors",
                out_lora / "adapter_model.safetensors",
            ],
        ):
            rc1 = main_synapse(
                [
                    "--json",
                    "rl",
                    "train-grpo",
                    "--config",
                    '{"category": "motion", "rank": 4, "group_size": 2, "rollout_steps": 2, "allow_proxy_candidate": true}',
                    "--steps",
                    "2",
                    "--mock-backbone",
                    "--output",
                    str(out_grpo),
                ]
            )
            p1_tmp = json.loads(capsys.readouterr().out)
            rc2 = main_synapse(
                [
                    "--json",
                    "lora",
                    "train",
                    "--config",
                    '{"category": "motion", "rank": 4, "max_steps": 2, "allow_proxy_candidate": true}',
                    "--mode",
                    "grpo",
                    "--mock-backbone",
                    "--output",
                    str(out_lora),
                ]
            )
            p2_tmp = json.loads(capsys.readouterr().out)
            assert rc1 == 0
            assert p1_tmp["steps_completed"] == 2
            assert p1_tmp["skipped_steps"] == 0
            assert rc2 == 0
            assert p2_tmp["steps_completed"] == 2
            assert p2_tmp["skipped_steps"] == 0
            assert p2_tmp["config"]["loss_mode"] == "grpo"
            return

    assert rc1 == 0
    lines_out = capsys.readouterr().out.strip().splitlines()
    p1 = json.loads(lines_out[0])
    p2 = json.loads(lines_out[1])
    assert p1["steps_completed"] == 2
    assert p1["skipped_steps"] == 0
    assert Path(p1["weights_path"]).is_file()
    assert rc2 == 0
    assert p2["steps_completed"] == 2
    assert p2["skipped_steps"] == 0
    assert p2["config"]["loss_mode"] == "grpo"
    assert Path(p2["weights_path"]).is_file()

    from safetensors.torch import load_file as load_safetensors

    for ckpt_path in (Path(p1["weights_path"]), Path(p2["weights_path"])):
        tensors = load_safetensors(str(ckpt_path))
        lora_b = [v for k, v in tensors.items() if "lora_B" in k]
        assert lora_b and any(bool(v.abs().sum().item() > 0.0) for v in lora_b)


def test_rl_cli_missing_subcommand_and_rfc0039_stages(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Missing `rl` subcommand returns ExitCode 10 JSON; all 4 RFC-0039 RL stages execute."""
    rc_missing = main_synapse(["--json", "rl"])
    assert rc_missing == 10
    capsys.readouterr()

    stages = set(get_registered_stages())
    assert {
        "rl_reward_eval",
        "rl_local_dpo_construct",
        "rl_flow_grpo_train",
        "rl_pair_mine",
    }.issubset(stages)

    m_eval = BundleManifest(
        job_id="m70-eval",
        stage="rl_reward_eval",
        params={
            "candidate": {
                "sample_id": "s1",
                "metrics": {
                    "geom_score": 0.85,
                    "silhouette_iou": 0.95,
                    "non_manifold_edges": 0.0,
                    "degenerate_faces": 0.0,
                    "self_intersections": 0.0,
                    "finite_ratio": 1.0,
                },
            }
        },
        outputs={"reward_report": str(tmp_path / "r.json")},
    )
    assert handle_rl_reward_eval(m_eval)["layer0_passed"] is True

    m_local = BundleManifest(
        job_id="m70-local",
        stage="rl_local_dpo_construct",
        params={"strategy": "procedural_artifact", "num_frames": 4, "height": 16, "width": 16},
        outputs={"pairs_dir": str(tmp_path / "stage_local")},
    )
    assert Path(handle_rl_local_dpo_construct(m_local)["output_paths"]["pairs_dir"]).is_dir()

    m_mine = BundleManifest(
        job_id="m70-mine",
        stage="rl_pair_mine",
        params={
            "rollout_groups": [
                [
                    {
                        "sample_id": "x",
                        "prompt": "p",
                        "seed": 1,
                        "reward": 0.8,
                        "layer0_passed": True,
                    },
                    {
                        "sample_id": "y",
                        "prompt": "p",
                        "seed": 2,
                        "reward": 0.3,
                        "layer0_passed": False,
                    },
                ]
            ],
            "golden_pairs": [
                {
                    "pair_id": "golden_0",
                    "prompt": "p",
                    "chosen_uri": "golden://0/chosen",
                    "rejected_uri": "golden://0/rejected",
                    "condition_key": "c0",
                    "asset_id": "cube",
                    "is_golden_anchor": True,
                }
            ],
        },
        outputs={"pairs_jsonl": str(tmp_path / "stage_pairs.jsonl")},
    )
    mine_out = handle_rl_pair_mine(m_mine)
    assert mine_out["mined_count"] == 1
    assert mine_out["total_pairs"] >= 2

    pytest.importorskip("torch")
    from synapse.pipeline.stages.training import handle_lora_train

    m_train = BundleManifest(
        job_id="m70-train",
        stage="rl_flow_grpo_train",
        params={
            "category": "motion",
            "rank": 4,
            "steps": 1,
            "mock_backbone": True,
            "allow_proxy_candidate": True,
        },
        outputs={"weights_dir": str(tmp_path / "stage_weights")},
    )
    m_lora_grpo = BundleManifest(
        job_id="m70-lora-grpo",
        stage="lora_train",
        params={
            "mode": "grpo",
            "mock_backbone": True,
            "allow_proxy_candidate": True,
            "train_config": {"category": "motion", "rank": 4, "max_steps": 1},
        },
        outputs={"weights_dir": str(tmp_path / "lora_grpo_stage_weights")},
    )
    try:
        import safetensors  # noqa: F401

        has_st = True
    except ImportError:
        has_st = False

    if has_st:
        res_train = handle_rl_flow_grpo_train(m_train)
        assert Path(res_train["weights_path"]).is_file()
        assert res_train["skipped_steps"] == 0
        assert "curriculum_phase" in res_train
        res_lora_grpo = handle_lora_train(m_lora_grpo)
        assert res_lora_grpo["steps_completed"] == 1
        assert res_lora_grpo["skipped_steps"] == 0
    else:
        with mock.patch(
            "synapse.training.trainer.StatelessLoRATrainer.export_checkpoint",
            side_effect=[
                tmp_path / "stage_weights" / "adapter_model.safetensors",
                tmp_path / "lora_grpo_stage_weights" / "adapter_model.safetensors",
            ],
        ):
            res_train = handle_rl_flow_grpo_train(m_train)
            res_lora_grpo = handle_lora_train(m_lora_grpo)
        assert res_train["steps_completed"] == 1
        assert res_train["skipped_steps"] == 0
        assert "curriculum_phase" in res_train
        assert res_lora_grpo["steps_completed"] == 1
        assert res_lora_grpo["skipped_steps"] == 0


def test_lora_mode_grpo_honors_max_steps_above_five(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Ensure `lora train --mode=grpo` runs all configured steps without the old 5-step cap (P1-02)."""
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    out_dir = tmp_path / "lora_grpo_6"
    rc = main_synapse(
        [
            "--json",
            "lora",
            "train",
            "--config",
            '{"category": "motion", "rank": 4, "max_steps": 6, "rollout_steps": 2, "allow_proxy_candidate": true}',
            "--mode",
            "grpo",
            "--mock-backbone",
            "--output",
            str(out_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["steps_completed"] == 6
    assert payload["skipped_steps"] == 0
    assert Path(payload["weights_path"]).is_file()
