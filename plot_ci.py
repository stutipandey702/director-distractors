"""
plot_ci.py — learning curves with proper confidence intervals across seeds.

Reads metrics.jsonl files laid out as <root>/<group>/<run>/metrics.jsonl
(default roots: *_fall-26 under $DIRECTOR_STAGING, or /staging/p/$USER), bins each run's metric onto a
common step grid, and plots the mean over runs with a t-based or bootstrap CI.

Usage:
  python plot_ci.py --list                                  # groups and run counts
  python plot_ci.py                                         # one figure per root, all groups
  python plot_ci.py --groups pinpad_baseline pinpad_vid_fade_alpha_0.2 pinpad_vid_fade_alpha_0.7
  python plot_ci.py --groups pinpad_baseline pinpad_vid_fade_alpha_0.7 \\
      --labels "No distractor" "Video α=0.7" --smooth 0.6 --out pinpad_video.png
  python plot_ci.py --metric train/model_loss --ci bootstrap --level 0.9
  python plot_ci.py --groups dmc_walker_baseline dmc_walker_videopool_alpha_0 --ylim 700 1000

With 4 runs a 95% t-interval is mean ± 3.18·SE, much wider than wandb's
±1 SE band, so expect wider shading than in the wandb UI.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

STAGING = os.environ.get('DIRECTOR_STAGING', f"/staging/p/{os.environ.get('USER', '')}")
DEFAULT_ROOTS = sorted(glob.glob(os.path.join(STAGING, '*_fall-26')))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--roots', nargs='+', default=DEFAULT_ROOTS,
                   help='Experiment roots laid out as <root>/<group>/<run>/metrics.jsonl')
    p.add_argument('--groups', nargs='+', default=None,
                   help='Group folder names (or paths) to plot together. '
                        'Default: one figure per root with all its groups.')
    p.add_argument('--labels', nargs='+', default=None, help='Legend labels, one per group')
    p.add_argument('--metric', default='episode/score', help='Key in metrics.jsonl')
    p.add_argument('--bins', type=int, default=100, help='Number of step bins')
    p.add_argument('--smooth', type=float, default=0.0,
                   help='EMA smoothing per run before aggregating (0 = off, 0.6 typical)')
    p.add_argument('--ci', choices=['t', 'bootstrap'], default='t', help='Interval type')
    p.add_argument('--level', type=float, default=0.95, help='Confidence level')
    p.add_argument('--final', type=float, default=0.1,
                   help='Fraction of training at the end used for the final-performance table')
    p.add_argument('--out', default=None,
                   help='Output image (default: plot_ci_<name>_<metric>.png)')
    p.add_argument('--title', default=None)
    p.add_argument('--ylim', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                   help='Y-axis range, e.g. --ylim 700 1000 to zoom in on the plateau')
    p.add_argument('--list', action='store_true', help='List groups and exit')
    return p.parse_args()


def find_groups(roots):
    groups = {}
    for root in roots:
        for group in sorted(os.listdir(root)):
            path = os.path.join(root, group)
            runs = sorted(glob.glob(os.path.join(path, '*', 'metrics.jsonl')))
            if runs:
                groups[group] = (root, path, runs)
    return groups


def load_run(path, metric):
    steps, values = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            if metric in entry and entry[metric] is not None:
                steps.append(entry['step'])
                values.append(float(entry[metric]))
    return np.array(steps, float), np.array(values, float)


def bin_run(steps, values, edges):
    """Mean of the metric inside each step bin; empty bins carry the last value."""
    idx = np.clip(np.digitize(steps, edges) - 1, 0, len(edges) - 2)
    sums = np.bincount(idx, values, minlength=len(edges) - 1)
    counts = np.bincount(idx, minlength=len(edges) - 1)
    binned = np.full(len(edges) - 1, np.nan)
    binned[counts > 0] = sums[counts > 0] / counts[counts > 0]
    for i in range(1, len(binned)):  # forward-fill gaps
        if np.isnan(binned[i]):
            binned[i] = binned[i - 1]
    return binned


def ema(x, alpha):
    if alpha <= 0:
        return x
    out = np.empty_like(x)
    acc = np.nan
    for i, v in enumerate(x):
        if np.isnan(v):
            out[i] = acc
            continue
        acc = v if np.isnan(acc) else alpha * acc + (1 - alpha) * v
        out[i] = acc
    return out


def interval(curves, kind, level, rng):
    """Mean and (low, high) confidence interval of the mean across runs (rows),
    per column. Each column uses only the runs that have data there."""
    import warnings
    n = np.sum(~np.isnan(curves), 0)  # runs with data, per column
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN / n=1 columns
        mean = np.nanmean(curves, 0)
        if kind == 't':
            from scipy import stats
            se = np.nanstd(curves, 0, ddof=1) / np.sqrt(n)
            half = stats.t.ppf((1 + level) / 2, np.maximum(n - 1, 1)) * se
            half = np.where(n >= 2, half, np.nan)  # no interval from one run
            return mean, mean - half, mean + half
    if curves.shape[0] < 2:
        return mean, mean, mean
    idx = rng.integers(0, n, size=(10000, n))
    boots = np.nanmean(curves[idx], 1)  # (10000, bins)
    lo, hi = np.nanpercentile(boots, [(1 - level) / 2 * 100, (1 + level) / 2 * 100], 0)
    return mean, lo, hi


def fmt_steps(x, _=None):
    return f'{x / 1e6:g}M' if x >= 1e6 else f'{x / 1e3:g}k'


def plot(selected, labels, args, out, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    rng = np.random.default_rng(0)
    loaded = {}
    for group, (_, _, runs) in selected.items():
        data = [load_run(r, args.metric) for r in runs]
        data = [(s, v) for s, v in data if len(s)]
        if not data:
            print(f'  {group}: no "{args.metric}" values, skipping')
            continue
        loaded[group] = data
    if not loaded:
        sys.exit(f'No data for metric "{args.metric}"')

    # Common x-range: up to the shortest run so every bin has all runs.
    end = min(s.max() for runs in loaded.values() for s, _ in runs)
    edges = np.linspace(0, end, args.bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    pct = int(round(args.level * 100))
    ci_name = f'{pct}% {"t-interval" if args.ci == "t" else "bootstrap CI"}'
    rows = []
    for (group, runs), label in zip(loaded.items(), labels):
        curves = np.stack([ema(bin_run(s, v, edges), args.smooth) for s, v in runs])
        mean, lo, hi = interval(curves, args.ci, args.level, rng)
        line, = ax.plot(centers, mean, lw=1.8, label=f'{label} (n={len(runs)})')
        ax.fill_between(centers, lo, hi, color=line.get_color(), alpha=0.2, lw=0)

        # Final performance: per-run mean over the last `final` fraction of steps.
        tail = centers >= end * (1 - args.final)
        finals = np.nanmean(curves[:, tail], 1)[:, None]
        fm, flo, fhi = interval(finals, args.ci, args.level, rng)
        rows.append((label, len(runs), fm[0], flo[0], fhi[0]))

    ax.set_xlabel('Environment steps')
    ax.set_ylabel(args.metric)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_steps))
    ax.set_title(f'{title or args.metric} (mean, shaded {ci_name})', fontsize=10)
    ax.grid(alpha=0.3)
    if args.ylim:
        ax.set_ylim(*args.ylim)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

    print(f'\nSaved {out}  (x up to {fmt_steps(end)}, {args.bins} bins, smooth={args.smooth})')
    print(f'Final {args.metric} (last {args.final:.0%} of training, {ci_name}):')
    width = max(len(r[0]) for r in rows)
    for label, n, m, lo, hi in rows:
        print(f'  {label:{width}s}  n={n}  {m:8.2f}  [{lo:.2f}, {hi:.2f}]')


def main():
    args = parse_args()
    groups = find_groups(args.roots)
    if not groups:
        sys.exit(f'No runs found under {args.roots}')

    if args.list:
        for group, (root, _, runs) in groups.items():
            print(f'{os.path.basename(root):16s} {group:30s} {len(runs)} runs')
        return

    metric_tag = args.metric.replace('/', '_')
    if args.groups:
        selected = {}
        for g in args.groups:
            name = os.path.basename(g.rstrip('/'))
            if name not in groups:
                sys.exit(f'Unknown group "{g}". Run with --list to see groups.')
            selected[name] = groups[name]
        labels = args.labels or list(selected)
        if len(labels) != len(selected):
            sys.exit('--labels needs one label per group')
        out = args.out or f'plot_ci_{"_vs_".join(selected)}_{metric_tag}.png'
        plot(selected, labels, args, out, args.title)
        return

    # Default: one figure per root (pinpad and DMC have different scales).
    for root in args.roots:
        selected = {g: v for g, v in groups.items() if v[0] == root}
        if not selected:
            continue
        name = os.path.basename(root)
        print(f'== {name}')
        if args.out:
            base, ext = os.path.splitext(args.out)
            out = f'{base}_{name}{ext or ".png"}'
        else:
            out = f'plot_ci_{name}_{metric_tag}.png'
        plot(selected, list(selected), args, out, args.title or f'{name}: {args.metric}')


if __name__ == '__main__':
    main()
