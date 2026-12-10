"""
Backfill wandb runs from metrics.jsonl files.

Scans every experiment root (by default each *_fall-26 folder under $DIRECTOR_STAGING, or
/staging/p/$USER if unset, e.g. pinpad_fall-26 and dmc_fall-26) laid out as
<root>/<group>/<run>/metrics.jsonl, and creates one wandb run per run folder
with the group folder as the wandb group.

Usage:
  python backfill_wandb.py                         # all *_fall-26 roots
  python backfill_wandb.py --roots /staging/p/$USER/dmc_fall-26
  python backfill_wandb.py --no-skip-existing      # re-upload runs already in wandb
"""

import argparse
import glob
import wandb
import json
import os
import re
import uuid
from wandb.errors import CommError

STAGING = os.environ.get("DIRECTOR_STAGING", f"/staging/p/{os.environ.get('USER', '')}")
DEFAULT_ROOTS = sorted(glob.glob(os.path.join(STAGING, "*_fall-26")))
PROJECT = "director-distractors"  # change to your wandb project name


def make_run_id(run_name):
    # wandb run IDs must be short, url-safe strings. Sanitize, truncate, and
    # append a short random suffix so we NEVER collide with (or resume) a
    # previously created run, deleted or not. Backfilling always replays
    # full history from scratch, so every attempt gets its own fresh run.
    safe = re.sub(r'[^a-zA-Z0-9_\-]', '_', run_name)
    safe = safe[:100]
    return f"{safe}_{uuid.uuid4().hex[:8]}"


def load_and_merge_metrics(jsonl_path):
    """Read the jsonl file, group entries by step, and merge any duplicate-step
    entries into one dict. Returns a list of (step, log_dict) sorted ascending
    by step, guaranteeing wandb.log is always called with increasing steps."""
    by_step = {}
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            step = int(entry.pop("step"))
            log_dict = {k: v for k, v in entry.items() if isinstance(v, (int, float))}
            by_step.setdefault(step, {}).update(log_dict)
    return sorted(by_step.items())


def existing_run_names(project):
    """Display names of runs already in the project, so reruns of this script
    don't create duplicates. Returns an empty set if the project doesn't exist."""
    try:
        api = wandb.Api()
        path = f"{api.default_entity}/{project}"
        return {run.name for run in api.runs(path)}
    except Exception as e:
        print(f"Could not list existing runs in {project} ({e}); not skipping any.")
        return set()


def init_run(group_name, run_name, project):
    """Always create a brand-new run for this backfill attempt. We never
    resume: backfilling replays the full metrics.jsonl from scratch every
    time, so resuming an existing run's history would either (a) collide
    with its already-advanced step watermark, causing every new log call to
    be silently rejected as "out of order", or (b) hit a 410 if that id was
    previously deleted. A fresh uuid-suffixed id sidesteps both."""
    for attempt in range(5):
        run_id = make_run_id(run_name)
        try:
            return wandb.init(
                project=project,
                group=group_name,
                name=run_name,
                id=run_id,
                resume="never",
            )
        except CommError as e:
            print(f"  id '{run_id}' collided ({e}), retrying with a new id...")
            continue
    return None


def backfill_run(group_name, run_name, run_path, project):
    jsonl_path = os.path.join(run_path, "metrics.jsonl")
    if not os.path.exists(jsonl_path):
        print(f"  skipping {run_path}, no metrics.jsonl")
        return

    sorted_entries = load_and_merge_metrics(jsonl_path)
    if not sorted_entries:
        print(f"  skipping {run_path}, no valid metric entries")
        return

    run = init_run(group_name, run_name, project)
    if run is None:
        print(f"  FAILED to init run for {run_name} after retries, skipping")
        return

    # Same x-axis as live training runs (WandBOutput): every metric is plotted
    # against a custom `step` key holding the env step, so backfilled and live
    # runs can share charts with the x-axis set to `step`.
    run.define_metric("step")
    run.define_metric("*", step_metric="step")

    last_step = -1
    for step, log_dict in sorted_entries:
        if step <= last_step:
            step = last_step + 1  # guaranteed monotonic, since input is pre-sorted/deduped
        if log_dict:
            wandb.log({"step": step, **log_dict}, step=step)
        last_step = step

    run.finish()
    print(f"  done: {run_name} ({last_step} steps)")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roots", nargs="+", default=DEFAULT_ROOTS,
                   help="Experiment roots laid out as <root>/<group>/<run>/")
    p.add_argument("--project", default=PROJECT, help="wandb project")
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false",
                   help="Upload runs even if a run with the same name exists")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.roots:
        print(f"No experiment roots found under {STAGING}")
        return
    existing = existing_run_names(args.project) if args.skip_existing else set()
    for root in args.roots:
        print(f"Root: {root}")
        for group_name in sorted(os.listdir(root)):
            group_path = os.path.join(root, group_name)
            if not os.path.isdir(group_path):
                continue
            print(f"Group: {group_name}")
            for run_name in sorted(os.listdir(group_path)):
                run_path = os.path.join(group_path, run_name)
                if not os.path.isdir(run_path):
                    continue
                if run_name in existing:
                    print(f"  skipping {run_name}, already in wandb")
                    continue
                backfill_run(group_name, run_name, run_path, args.project)


if __name__ == "__main__":
    main()