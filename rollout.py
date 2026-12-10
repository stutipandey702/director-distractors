"""
rollout.py — run a random policy on any env suite and save a GIF.

Envs are built with the same `load_single_env` used in training, so what you
see here is exactly what the agent sees (distractors included).

Usage:
  python rollout.py                                    # pinpad-diamonds, three
  python rollout.py --env pinpad-saturation            # any suite from --list
  python rollout.py --env dmc-diamonds --task cartpole_swingup
  python rollout.py --env dmc-video --task walker_walk --env-alpha 0.5
  python rollout.py --all                              # every pinpad suite, one GIF each
  python rollout.py --all --task cartpole_swingup      # every DMC suite on cartpole
  python rollout.py --list                             # show available suites
  python rollout.py --steps 500 --fps 10 --out my_rollout.gif

DMC suites need dm_control + MuJoCo (e.g. inside the condor container);
pinpad suites run anywhere.

Requirements:
  pip install imageio[ffmpeg] numpy
"""

import argparse
import os
import random
import sys

import numpy as np

try:
    import imageio
except ImportError:
    sys.exit("imageio is required: pip install imageio[ffmpeg]")

# suite name (same as the --configs name) -> task-string prefix
PINPAD_SUITES = {
    'pinpad':             'pinpad',
    'pinpad-distractors': 'pinpad-distractors',
    'pinpad-diamonds':    'pinpad-diamonds',
    'pinpad-saturation':  'pinpad-saturation',
    'pinpad-color':       'pinpad-color',
    'pinpad-video':       'pinpad-video',
}
DMC_SUITES = {
    'dmc-baseline':   'dmc',
    'dmc-diamonds':   'dmc-diamonds',
    'dmc-saturation': 'dmc-saturation',
    'dmc-color':      'dmc-color',
    'dmc-video':      'dmc-video',
    'dmc-videopool':  'dmc-videopool',
}
SUITES = {**PINPAD_SUITES, **DMC_SUITES}

PINPAD_TASKS = ['three', 'four', 'five', 'six', 'seven', 'eight']


def parse_args():
    p = argparse.ArgumentParser(description='Random-policy rollout for any env suite.')
    p.add_argument('--env',       default='pinpad-diamonds', choices=list(SUITES.keys()),
                   help='Env suite (matches the --configs name used for training)')
    p.add_argument('--task',      default=None,
                   help='Pinpad layout (three..eight) or DMC task (walker_walk, '
                        'cartpole_swingup, ...). Defaults: three / walker_walk')
    p.add_argument('--all',       action='store_true',
                   help='Roll out every suite of the same family (pinpad or dmc, '
                        'inferred from --task/--env), one GIF each')
    p.add_argument('--list',      action='store_true', help='List suites and exit')
    p.add_argument('--steps',     type=int, default=300, help='Number of env steps to record')
    p.add_argument('--repeat',    type=int, default=2,
                   help='Action repeat for DMC suites (training uses 2)')
    p.add_argument('--size',      type=int, default=64, help='Image size (DMC only)')
    p.add_argument('--video-dir', default='dataset/juggling',
                   help='Folder of .mp4s for video suites (a random one is picked)')
    p.add_argument('--env-alpha', type=float, default=0.7,
                   help='Video/diamonds suites: fraction of the env image kept (0-1, '
                        '0 = opaque diamonds)')
    p.add_argument('--out',       default=None,
                   help='Output GIF path (single env), or output folder with --all. '
                        'Default: rollout_<env>_<task>.gif / rollouts/')
    p.add_argument('--fps',       type=int, default=15, help='GIF frames per second')
    p.add_argument('--scale',     type=int, default=4,
                   help='Upscale factor for the saved GIF (64px is tiny)')
    p.add_argument('--seed',      type=int, default=0, help='Random seed')
    return p.parse_args()


def is_dmc(env_name):
    return env_name in DMC_SUITES


def make_env(env_name, task, args):
    from embodied.envs import load_single_env
    task_str = f'{SUITES[env_name]}_{task}'
    kwargs = dict(seed=args.seed, length=args.steps + 1)
    if is_dmc(env_name):
        kwargs.update(repeat=args.repeat, size=(args.size, args.size))
        kwargs.pop('length')  # DMC episodes have their own fixed length
    if 'videopool' in env_name:
        kwargs['video_dir'] = args.video_dir
        kwargs['env_alpha'] = args.env_alpha
        print(f'  video pool: {args.video_dir}  alpha={args.env_alpha}')
    elif 'video' in env_name:
        videos = sorted(f for f in os.listdir(args.video_dir) if f.endswith('.mp4'))
        if not videos:
            sys.exit(f'No .mp4 files in {args.video_dir}')
        kwargs['video_path'] = os.path.join(args.video_dir, random.choice(videos))
        kwargs['env_alpha'] = args.env_alpha
        print(f'  video: {kwargs["video_path"]}  alpha={args.env_alpha}')
    if 'diamonds' in env_name or 'color' in env_name:
        kwargs['env_alpha'] = args.env_alpha
        print(f'  diamonds alpha={args.env_alpha}')
    return task_str, load_single_env(task_str, **kwargs)


def random_action(space, rng):
    # load_single_env wraps discrete actions (pinpad) as one-hot vectors.
    if getattr(space, 'discrete', False):
        action = np.zeros(space.shape, dtype=space.dtype)
        action[rng.randint(space.shape[0])] = 1.0
        return action
    if np.issubdtype(space.dtype, np.integer):
        return np.array(rng.randint(space.low, space.high), dtype=space.dtype)
    return rng.uniform(space.low, space.high, space.shape).astype(space.dtype)


def rollout(env_name, task, out, args):
    rng = np.random.RandomState(args.seed)
    random.seed(args.seed)
    task_str, env = make_env(env_name, task, args)
    print(f'\nEnv: {task_str}  |  steps: {args.steps}')

    frames = []
    total_reward = 0.0
    reward_events = []

    obs = env.step({'action': random_action(env.act_space['action'], rng), 'reset': True})
    frames.append(obs['image'])

    for step in range(args.steps):
        action = {'action': random_action(env.act_space['action'], rng), 'reset': False}
        obs = env.step(action)
        frames.append(obs['image'])
        total_reward += float(obs['reward'])
        if obs['reward'] > 0:
            reward_events.append(step)
        if obs['is_last']:
            print(f'  Episode ended at step {step}.')
            break

    if is_dmc(env_name):
        print(f'Total reward: {total_reward:.1f}')
    else:
        print(f'Total reward: {total_reward:.1f}  |  '
              f'Reward events at steps: {reward_events if reward_events else "none"}')

    if args.scale > 1:
        frames = [np.repeat(np.repeat(f, args.scale, 0), args.scale, 1) for f in frames]
    duration_ms = int(1000 / args.fps)
    imageio.mimsave(out, frames, format='GIF', duration=duration_ms, loop=0)
    print(f'Saved {len(frames)}-frame GIF → {out}  '
          f'({args.fps} fps, {len(frames)/args.fps:.1f}s)')
    if hasattr(env, 'close'):
        env.close()


def main():
    args = parse_args()

    if args.list:
        print('Pinpad suites (task: three..eight):')
        for name in PINPAD_SUITES:
            print(f'  {name}')
        print('DMC suites (task: walker_walk, cartpole_swingup, ...):')
        for name in DMC_SUITES:
            print(f'  {name}')
        return

    # Infer the family from --task when given, so `--all --task cartpole_swingup`
    # picks the DMC suites without also needing --env.
    if args.task is not None:
        dmc = args.task not in PINPAD_TASKS
    else:
        dmc = is_dmc(args.env)
    task = args.task or ('walker_walk' if dmc else 'three')

    if args.all:
        out_dir = args.out or 'rollouts'
        os.makedirs(out_dir, exist_ok=True)
        names = DMC_SUITES if dmc else PINPAD_SUITES
        for name in names:
            rollout(name, task, os.path.join(out_dir, f'{name}_{task}.gif'), args)
        return

    if is_dmc(args.env) != dmc:
        sys.exit(f'--task {task} does not match --env {args.env}')
    out = args.out or f'rollout_{args.env}_{task}.gif'
    rollout(args.env, task, out, args)


if __name__ == '__main__':
    main()
