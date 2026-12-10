import pathlib
import sys
import warnings
import os
import tempfile
import zipfile

warnings.filterwarnings('ignore', '.*box bound precision lowered.*')
warnings.filterwarnings('ignore', '.*using stateful random seeds*')
warnings.filterwarnings('ignore', '.*is a deprecated alias for.*')

directory = pathlib.Path(__file__)
try:
  import google3  # noqa
except ImportError:
  directory = directory.resolve()
directory = directory.parent
sys.path.append(str(directory.parent))
sys.path.append(str(directory.parent.parent.parent))
__package__ = directory.name

import embodied

def zip_results(logdir):
    log_dir, dir_name = os.path.split(str(logdir))
    current_dir = os.getcwd()
    zip_path = os.path.join(current_dir, f"{dir_name}.zip")

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(str(logdir)):
            # wandb/ and TB event files are already uploaded to wandb and make
            # the zip ~7GB and ~500 files; keep only the small logs (metrics.jsonl).
            dirs[:] = [d for d in dirs if d != 'wandb']
            for file in files:
                # Replay episodes are skipped; the latents/ snapshots (s_t, z_t) are kept.
                if file.endswith('.npz') and os.path.basename(root) != 'latents':
                    continue
                if file.endswith('.ckpt') or file.endswith('checkpoint.pkl'):
                    continue
                if file.startswith('events.out.tfevents'):
                    continue
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, log_dir)
                zf.write(full_path, arcname)

    results_dir = os.path.join(current_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    new_zip_path = os.path.join(results_dir, f"{dir_name}.zip")
    os.rename(zip_path, new_zip_path)

    print(f"Zip created at: {new_zip_path}")

def main(argv=None):
  from . import agent as agnt
  from . import train_with_viz

  parsed, other = embodied.Flags(
      configs=['defaults'], actor_id=0, actors=0,
  ).parse_known(argv)
  config = embodied.Config(agnt.Agent.configs['defaults'])
  for name in parsed.configs:
    config = config.update(agnt.Agent.configs[name])
  config = embodied.Flags(config).parse(other)

  config = config.update(logdir=str(embodied.Path(config.logdir)))
  args = embodied.Config(logdir=config.logdir, **config.train)
  args = args.update(expl_until=args.expl_until // config.env.repeat)
  print(config)

  logdir = embodied.Path(config.logdir)
  step = embodied.Counter()
  cleanup = []

  if config.run == 'acting':
    actordir = logdir / f'actor{parsed.actor_id}'
    logger = embodied.Logger(step, [
        embodied.logger.TerminalOutput(config.filter),
        embodied.logger.JSONLOutput(actordir, 'metrics.jsonl'),
        embodied.logger.TensorBoardOutput(actordir),
    ], multiplier=config.env.repeat * parsed.actors)
  else:
    outputs = [
        embodied.logger.TerminalOutput(config.filter),
        embodied.logger.JSONLOutput(logdir, 'metrics.jsonl'),
        embodied.logger.TensorBoardOutput(logdir),
    ]
    if config.wandb.use:
      try:
        wandb_output = embodied.logger.WandBOutput(
            logdir, config.wandb.project, config=config.flat,
            entity=config.wandb.entity, group=config.wandb.group,
            name=config.wandb.name, mode=config.wandb.mode,
            pattern=config.filter, images=config.wandb.images,
            fps=config.wandb.fps, media_every=int(float(config.wandb.media_every)))
        outputs.append(wandb_output)
        cleanup.append(wandb_output)
      except Exception as e:  # keep training even if wandb is unreachable
        print(f'[WandB] Disabled, init failed: {e}')
    logger = embodied.Logger(step, outputs, multiplier=config.env.repeat)

  chunk = config.replay_chunk
  if config.replay == 'fixed':
    def make_replay(name, capacity):
      directory = logdir / name
      store = embodied.replay.CkptRAMStore(embodied.Path(tempfile.mkdtemp()), capacity, parallel=True)
      cleanup.append(store)
      return embodied.replay.FixedLength(store, chunk, **config.replay_fixed)
  elif config.replay == 'consec':
    def make_replay(name, capacity):
      directory = logdir / name
      store = embodied.replay.CkptRAMStore(embodied.Path(tempfile.mkdtemp()), capacity, parallel=True)
      cleanup.append(store)
      return embodied.replay.Consecutive(store, chunk, **config.replay_consec)
  elif config.replay == 'prio':
    def make_replay(name, capacity):
      directory = logdir / name
      store = embodied.replay.CkptRAMStore(embodied.Path(tempfile.mkdtemp()), capacity, parallel=True)
      cleanup.append(store)
      return embodied.replay.Prioritized(store, chunk, **config.replay_prio)
  else:
    raise NotImplementedError(config.replay)

  try:
    # Wire top-level CLI `--seed` to the environment seed directly.
    # Previously this used a hash which hid the explicit seed value from
    # users; prefer a deterministic offset by actor id so `--seed N` results
    # in an env seed of `N + actor_id`.
    config = config.update({'env.seed': int(config.seed) + int(parsed.actor_id)})
    extra = {}
    if config.task.startswith('rooms'):
      extra['distractors_per_room'] = config.distractors_per_room
    if 'videopool' in config.task:
      extra['video_dir'] = os.path.abspath(config.video_dir)
      extra['env_alpha'] = config.env_alpha
      print(f'[VideoPoolDistractor] Clips from: {extra["video_dir"]}  alpha={extra["env_alpha"]}')
    elif 'video' in config.task:
      import random
      video_dir = os.path.abspath(config.video_dir)
      videos = sorted([f for f in os.listdir(video_dir) if f.endswith('.mp4')])
      if not videos:
        raise FileNotFoundError(f'No .mp4 files in {video_dir}')
      extra['video_path'] = os.path.join(video_dir, random.choice(videos))
      extra['env_alpha'] = config.env_alpha
      print(f'[VideoDistractor] Selected: {extra["video_path"]}  alpha={extra["env_alpha"]}')
    if 'diamonds' in config.task or 'color' in config.task:
      extra['env_alpha'] = config.env_alpha
      print(f'[Diamonds/Color] env_alpha={config.env_alpha}')
    env = embodied.envs.load_env(
      config.task, mode='train', logdir=logdir, **config.env, **extra)
    agent = agnt.Agent(env.obs_space, env.act_space, step, config)
    if config.run == 'train':
      replay = make_replay('episodes', config.replay_size)
      embodied.run.train(agent, env, replay, logger, args)
    elif config.run == 'train_eval':
      eval_env = embodied.envs.load_env(
          config.task, mode='eval', logdir=logdir, **config.env, **extra)
      eval_replay = make_replay('eval_episodes', config.replay_size // 10)
      replay = make_replay('episodes', config.replay_size)
      embodied.run.train_eval(
          agent, env, eval_env, replay, eval_replay, logger, args)
      cleanup.append(eval_env)
    elif config.run == 'train_with_viz':
      if config.eval_dir:
        assert not config.train.eval_fill
        eval_replay = make_replay(config.eval_dir, config.replay_size // 10)
      else:
        assert config.train.eval_fill
        eval_replay = make_replay('eval_episodes', config.replay_size // 10)
      replay = make_replay('episodes', config.replay_size)
      train_with_viz.train_with_viz(
          agent, env, replay, eval_replay, logger, args)
    elif config.run == 'learning':
      assert config.replay.sync
      env.close()
      replay = make_replay('episodes', config.replay_size)
      eval_replay = (
          make_replay(config.eval_dir, config.replay_size // 10)
          if config.eval_dir else replay)
      embodied.run.learning(agent, replay, eval_replay, logger, args)
    elif config.run == 'acting':
      replay = make_replay('episodes', args.train_fill)
      embodied.run.acting(agent, env, replay, logger, actordir, args)
    else:
      raise NotImplementedError(config.run)
  finally:
    for obj in cleanup:
      obj.close()
  
  zip_results(logdir)


if __name__ == '__main__':
  main()
