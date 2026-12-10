import collections
import re
import warnings

import embodied
import numpy as np


def train_with_viz(agent, env, train_replay, eval_replay, logger, args):

  logdir = embodied.Path(args.logdir)
  logdir.mkdirs()
  print('Logdir', logdir)
  should_train = embodied.when.Every(args.train_every)
  should_log = embodied.when.Every(args.log_every)
  should_expl = embodied.when.Until(args.expl_until)
  should_video = embodied.when.Every(args.eval_every)
  should_latents = embodied.when.Every(args.latent_every)
  step = logger.step

  timer = embodied.Timer()
  timer.wrap('agent', agent, ['policy', 'train', 'report', 'save'])
  timer.wrap('env', env, ['step'])
  if hasattr(train_replay, '_sample'):
    timer.wrap('replay', train_replay, ['_sample'])

  nonzeros = set()
  def per_episode(ep):
    metrics = {}
    length = len(ep['reward']) - 1
    score = float(ep['reward'].astype(np.float64).sum())
    print(f'Episode has {length} steps and return {score:.1f}.')
    metrics['length'] = length
    metrics['score'] = score
    metrics['reward_rate'] = (ep['reward'] - ep['reward'].min() >= 0.1).mean()
    logs = {}
    for key, value in ep.items():
      if not args.log_zeros and key not in nonzeros and (value == 0).all():
        continue
      nonzeros.add(key)
      if re.match(args.log_keys_sum, key):
        logs[f'sum_{key}'] = ep[key].sum()
      if re.match(args.log_keys_mean, key):
        logs[f'mean_{key}'] = ep[key].mean()
      if re.match(args.log_keys_max, key):
        logs[f'max_{key}'] = ep[key].max(0).mean()
    if should_video(step):
      for key in args.log_keys_video:
        if key == 'none':
          continue
        if 'log_goal' in ep:
          if ep['image'].shape == ep['log_goal'].shape:
            goal = (255 * ep['log_goal']).astype(np.uint8)
            metrics[f'policy_{key}_with_goal'] = np.concatenate(
                [ep['image'], goal], 2)
    # The first agent episode can start under the random fill policy, which
    # has no log_ outputs, so only use episodes with latents for every step.
    has_latents = 'log_recon' in ep and all(
        len(ep[k]) == len(ep['image'])
        for k in ('log_recon', 'log_deter', 'log_stoch', 'log_skill', 'log_goal')
        if k in ep)
    if has_latents and should_latents(step):
      metrics['policy_latents'] = latent_video(ep)
      save_latents(ep, logdir / 'latents' / f'step_{int(step):09d}.npz')
    logger.add(metrics, prefix='episode')
    logger.add(logs, prefix='logs')
    logger.add(train_replay.stats, prefix='replay')
    logger.write()

  fill = max(0, args.eval_fill - len(eval_replay))
  if fill:
    print(f'Fill eval dataset ({fill} steps).')
    eval_driver = embodied.Driver(env)
    eval_driver.on_step(eval_replay.add)
    random_agent = embodied.RandomAgent(env.act_space)
    eval_driver(random_agent.policy, steps=fill, episodes=1)
    del eval_driver

  driver = embodied.Driver(env)
  driver.on_episode(lambda ep, worker: per_episode(ep))
  driver.on_step(lambda tran, _: step.increment())
  driver.on_step(train_replay.add)
  fill = max(0, args.train_fill - len(train_replay))
  if fill:
    print(f'Fill train dataset ({fill} steps).')
    random_agent = embodied.RandomAgent(env.act_space)
    driver(random_agent.policy, steps=fill, episodes=1)

  dataset_train = iter(agent.dataset(train_replay.dataset))
  dataset_eval = iter(agent.dataset(eval_replay.dataset))
  state = [None]  # To be writable from train step function below.
  assert args.pretrain > 0  # At least one step to initialize variables.
  for _ in range(args.pretrain):
    _, state[0], _ = agent.train(next(dataset_train), state[0])

  metrics = collections.defaultdict(list)
  batch = [None]
  def train_step(tran, worker):
    if should_train(step):
      for _ in range(args.train_steps):
        batch[0] = next(dataset_train)
        outs, state[0], mets = agent.train(batch[0], state[0])
        [metrics[key].append(value) for key, value in mets.items()]
        if 'priority' in outs:
          train_replay.prioritize(outs['key'], outs['priority'])
    if should_log(step):
      with warnings.catch_warnings():  # Ignore empty slice warnings.
        warnings.simplefilter('ignore', category=RuntimeWarning)
        for name, values in metrics.items():
          logger.scalar('train/' + name, np.nanmean(values, dtype=np.float64))
          metrics[name].clear()
      logger.add(agent.report(batch[0]), prefix='report')
      # eval_replay is random-policy data from the start of training; only
      # the world-model images are informative there, not the goal reports.
      report = agent.report(next(dataset_eval))
      logger.add({k: v for k, v in report.items()
                  if not k.startswith(('task_', 'expl_'))}, prefix='eval')
      logger.add(timer.stats(), prefix='timer')
      logger.write(fps=True)
  driver.on_step(train_step)

  checkpoint = embodied.Checkpoint(logdir / 'checkpoint.pkl')
  checkpoint.step = step
  checkpoint.agent = agent
  checkpoint.train_replay = train_replay
  checkpoint.eval_replay = eval_replay
  checkpoint.load_or_save()

  print('Start training loop.')
  policy = lambda *args: agent.policy(
      *args, mode='explore' if should_expl(step) else 'train')
  while step < args.steps:
    # scalars = collections.defaultdict(list)
    # for _ in range(args.eval_samples):
    #   for key, value in agent.report(next(dataset_eval)).items():
    #     if value.shape == ():
    #       scalars[key].append(value)
    # for name, values in scalars.items():
    #   logger.scalar(f'eval/{name}', np.array(values, np.float64).mean())
    logger.write()
    driver(policy, steps=args.eval_every)
    checkpoint.save()


def _to_uint8(img):
  return np.clip(255 * np.asarray(img, np.float32), 0, 255).astype(np.uint8)


def _code_image(onehot, size):
  """(T, N, K) one-hot codes as a (T, size, size, 3) grid, one row per N."""
  grid = np.asarray(onehot, np.float32)
  scale = size // grid.shape[1], size // grid.shape[2]
  grid = np.kron(grid, np.ones((1,) + scale))
  pad = ((0, 0), (0, size - grid.shape[1]), (0, size - grid.shape[2]))
  grid = np.pad(grid, pad)
  return np.repeat((255 * grid).astype(np.uint8)[..., None], 3, -1)


def latent_video(ep):
  """[observation | decoder(s_t) | decoder(g_t) | z_t code | s_t stoch code]."""
  image = ep['image']
  size = image.shape[1]
  blank = np.zeros_like(image)
  panels = [image, _to_uint8(ep['log_recon'])]
  panels.append(_to_uint8(ep['log_goal']) if 'log_goal' in ep else blank)
  panels.append(_code_image(ep['log_skill'], size) if 'log_skill' in ep else blank)
  panels.append(_code_image(ep['log_stoch'], size))
  return np.concatenate(panels, 2)


def save_latents(ep, path):
  """Raw s_t and z_t for one episode, kept in the logdir zip."""
  path.parent.mkdirs()
  data = {
      'image': ep['image'],
      'reward': ep['reward'],
      'deter': np.asarray(ep['log_deter'], np.float16),
      'stoch': np.asarray(ep['log_stoch']).argmax(-1).astype(np.int8),
  }
  if 'log_skill' in ep:
    data['skill'] = np.asarray(ep['log_skill']).argmax(-1).astype(np.int8)
  if 'log_goal' in ep:
    data['goal_image'] = _to_uint8(ep['log_goal'])
  with open(str(path), 'wb') as f:
    np.savez_compressed(f, **data)
  print(f'Saved latents: {path}')
