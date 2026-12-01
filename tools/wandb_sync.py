"""Stream a training run's tensorboard scalars to Weights & Biases while it trains.

./run.sh python tools/wandb_sync.py --run runs/<run> [--project deepmimic] [--interval 60] [--once]

Runs next to scripts/train.py (separate process, training is not touched). The W&B step is the number of
environment samples. The W&B run id is stored in runs/<run>/wandb_id.txt, so restarting the sync (or
syncing again after training) continues the same W&B run without duplicates.
"""
import argparse
import secrets
import time
from pathlib import Path

import wandb
import yaml
from tensorboard.backend.event_processing.event_accumulator import SCALARS, EventAccumulator


def read_int(path, default):
    return int(path.read_text()) if path.exists() else default


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--project", default="deepmimic")
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--once", action="store_true", help="sync everything written so far and exit")
    args = parser.parse_args()

    run_dir = Path(args.run).resolve()
    id_file, step_file = run_dir / "wandb_id.txt", run_dir / "wandb_step.txt"
    if not id_file.exists():
        id_file.write_text(secrets.token_hex(4))
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    notes = (run_dir / "git.txt").read_text() if (run_dir / "git.txt").exists() else None
    wb = wandb.init(project=args.project, name=run_dir.name, id=id_file.read_text().strip(), resume="allow",
                    config=config, notes=notes, tags=[config["env"]["clip"], config["env"]["reward"]])
    wb.define_metric("*", step_metric="samples")

    last = read_int(step_file, -1)
    acc = EventAccumulator(str(run_dir), size_guidance={SCALARS: 0})
    while True:
        acc.Reload()
        rows = {}
        for tag in acc.Tags()["scalars"]:
            for e in acc.Scalars(tag):
                if e.step > last:
                    rows.setdefault(e.step, {})[tag] = e.value
        ready = sorted(rows) if args.once else sorted(rows)[:-1]
        for step in ready:
            wb.log({**rows[step], "samples": step})
        if ready:
            last = ready[-1]
            step_file.write_text(str(last))
            print(f"synced up to {last:,} samples", flush=True)
        if args.once:
            break
        time.sleep(args.interval)
    wb.finish()


if __name__ == "__main__":
    main()
