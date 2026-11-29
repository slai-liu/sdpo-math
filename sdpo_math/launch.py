"""Run one FSDP worker per device using torchrun, or print a validated command."""

import os
import shlex
import sys

from .config import DEFAULTS, check_layout, parse, read_training_rows


def command(args):
    per_node = args.gpus_per_node
    total = per_node if args.gpus is None else args.gpus
    if per_node < 1 or total < per_node or total % per_node:
        raise ValueError("Total devices must be a positive multiple of devices per node")
    nodes = total // per_node
    if not 0 <= args.node_rank < nodes:
        raise ValueError("Invalid node rank")
    check_layout(args, total)
    cmd = [sys.executable, "-m", "torch.distributed.run", f"--nnodes={nodes}", f"--nproc-per-node={per_node}"]
    if nodes == 1:
        cmd.append("--standalone")
    else:
        cmd.extend((f"--node-rank={args.node_rank}", f"--master-addr={args.master_addr}",
                    f"--master-port={args.master_port}"))
    cmd.extend(("--module", "sdpo_math.train"))
    keys = [*DEFAULTS, "model", "model_revision", "data", "output", "variant", "normalization",
            "resume_from", "stop_after_step"]
    for key in keys:
        value = getattr(args, key)
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            cmd.append(flag if value else "--no-" + flag[2:])
        elif value is not None:
            cmd.extend((flag, str(value)))
    return cmd


def main(argv=None):
    args = parse(argv, launcher=True)
    cmd = command(args)
    if args.dry_run:
        rows = read_training_rows(args.data, args.variant)
        required = args.steps * (args.batch_size // args.rollouts_per_prompt)
        if len(rows) < required:
            raise ValueError(f"Expected at least {required} scheduled questions, found {len(rows)}")
        print(shlex.join(cmd))
    else:
        os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
