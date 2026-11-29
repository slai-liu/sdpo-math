"""Verify the two-update H100 smoke test receipts without opening an accelerator."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def require(want, message):
    if not want:
        raise RuntimeError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output
    meta = read(out / "provenance.json")
    summary = read(out / "training_summary.json")
    resumed = read(out / "resume_step_1.json")
    require(meta["backend"] == "cuda" and meta["steps"] == 2, "Unexpected smoke configuration")
    require(summary["status"] == "complete" and summary["completed_updates"] == 2, "Training is incomplete")
    require(resumed == {"all_local_states_match": True, "restored_step": 1, "teacher_update_count": 1},
            "No exact actor/teacher restore receipt")
    for step in (1, 2):
        ranks = read(out / "steps" / f"step_{step:04d}.all_ranks.json")
        require(ranks["world_size"] == meta["world_size"], "Rank receipt count differs")
        for rank in ranks["records"]:
            require(rank["optimizer"]["optimizer_steps"] == [step] and rank["progress"]["teacher_update_count"] == step,
                    "Optimizer and EMA progress disagree")
            require(rank["rollout"]["sync"]["policy_global_step"] == step - 1, "Rollout policy is stale")
            require(rank["rollout"]["active_tokens"] > 0, "Reference feedback supplied no token supervision")
            norm = read(out / "normalization" / f"step_{step:04d}.rank_{rank['rank']:02d}.json")
            require(norm["global_active_tokens"] == rank["rollout"]["active_tokens"], "Global token count disagrees")
    final = read(out / "hf_final" / "export_manifest.json")
    require(final["dtype_saved"] == "FP32" and len(final["actor_fp32_sha256"]) == 64, "Invalid inference export")
    print("PASS: on-policy rollouts, global supervision count, exact restore, two optimizer/EMA updates and HF export")


if __name__ == "__main__":
    main()
