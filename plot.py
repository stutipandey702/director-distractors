import json
import os
import glob
import numpy as np
import matplotlib.pyplot as plt

results_dir = "results"
prefix = "hallway_hallway_four_hrl_director_var0"

# Find all matching directories
pattern = os.path.join(results_dir, f"{prefix}_*")
dirs = sorted(glob.glob(pattern))
print(f"Found {len(dirs)} directories matching '{pattern}'")

# Collect (step, score) pairs per run
all_runs = []
for d in dirs:
    metrics_file = os.path.join(d, "metrics.jsonl")
    if not os.path.exists(metrics_file):
        print(f"  Skipping {d} (no metrics.jsonl)")
        continue
    step_scores = {}
    with open(metrics_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if "episode/score" in data and "step" in data:
                step = data["step"]
                score = data["episode/score"]
                step_scores.setdefault(step, []).append(score)
    # Average duplicates within this run
    run_data = {step: np.mean(scores) for step, scores in step_scores.items()}
    if run_data:
        all_runs.append(run_data)
        print(f"  {d}: {len(run_data)} unique steps")

print(f"\nLoaded {len(all_runs)} runs total")

# Get the union of all steps, then for each step only use runs that have it
all_steps = sorted(set(s for run in all_runs for s in run))

means = []
stds = []
valid_steps = []

for step in all_steps:
    values = [run[step] for run in all_runs if step in run]
    if len(values) > 0:
        valid_steps.append(step)
        means.append(np.mean(values))
        stds.append(np.std(values))

valid_steps = np.array(valid_steps)
means = np.array(means)
stds = np.array(stds)

plt.figure(figsize=(12, 6))
plt.plot(valid_steps, means, linewidth=1.5, label="Mean Episode Score")
plt.fill_between(valid_steps, means - stds, means + stds, alpha=0.25, label="± 1 Std Dev")
plt.xlabel("Step")
plt.ylabel("Episode Score")
plt.title(f"Episode Score across {len(all_runs)} runs ({prefix}_*)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("episode_score.jpg", dpi=150)
print(f"\nSaved episode_score.jpg ({len(valid_steps)} steps plotted)")
