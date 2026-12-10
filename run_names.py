"""Run names: <METHOD>_<DOMAIN>_<DISTRACTOR>_<SEED>, e.g. OG_cartpole_video_2.

METHOD      OG (reconstruction, default Director), NORECON, IDM, IDMS (IDM on
            the states)
DOMAIN      walker, cheetah, cartpole, cartpolesparse, pinpad
DISTRACTOR  baseline, video, diamonds; outside the main study: colour,
            video80 / video30 (weaker video), diamonds80 (Pin Pad diamonds at
            80%), videoloop / videoloop80 / videoloop30 (walker, single
            looped clip). Pin Pad's `video` is its single looped clip.

Used by run_condor.py for new runs and to rename runs that were launched with
the old naming (<suite>_<task>_<project>_director_<var>_<seed>_<date>).
"""
import re

METHODS = {'hrl': 'OG', 'norecon': 'NORECON', 'idm': 'IDM', 'idms': 'IDMS'}


def domain(task):
  for key, name in [('cartpole_swingup_sparse', 'cartpolesparse'),
                    ('cartpole_swingup', 'cartpole'), ('walker_walk', 'walker'),
                    ('cheetah_run', 'cheetah'), ('pinpad', 'pinpad')]:
    if key in task:
      return name
  raise ValueError(f'No short domain name for task {task}')


def distractor(task, env_alpha):
  """env_alpha: fraction of the original image kept (0 = full distractor)."""
  if not any(k in task for k in ('color', 'diamonds', 'video')):
    return 'baseline'
  strength = {None: '', 0.0: '', 0.2: '80', 0.7: '30'}
  if env_alpha is not None and float(env_alpha) not in strength:
    raise ValueError(f'No name for env_alpha {env_alpha}')
  s = strength[None if env_alpha is None else float(env_alpha)]
  if 'color' in task:
    return 'colour' + s
  if 'diamonds' in task:
    return 'diamonds' + s
  if 'videopool' in task or 'pinpad-video' in task:
    return 'video' + s
  if 'dmc-video' in task:
    return 'videoloop' + s
  return 'baseline'


def group(project, task, env_alpha=None):
  if project not in METHODS:
    raise ValueError(f'No method name for project {project}')
  return f'{METHODS[project]}_{domain(task)}_{distractor(task, env_alpha)}'


def run(project, task, seed, env_alpha=None):
  return f'{group(project, task, env_alpha)}_{seed}'


def from_old(old):
  """New name for a run launched with the old naming scheme."""
  if re.match(r'^(OG|NORECON|IDMS?)_[a-z]+_[a-z0-9]+_\d+$', old):
    return old
  project = ('norecon' if '_norecon_' in old else 'idms' if '_idms_' in old
             else 'idm' if '_idm_' in old else 'hrl')
  m = (re.search(r'fade_alpha_([0-9.]+)', old) or
       re.search(r'_var([0-9.]+)', old))  # early Pin Pad names: fade_alpha_<a>
  alpha = None if m is None else float(m.group(1).rstrip('.'))
  if '_beta1_' in old:
    alpha = 0.0
  tokens = old.split('_')
  seed = tokens[-2]
  if seed == '200':  # early Pin Pad runs, numbered by run: ..._<run>_200_<date> or ..._<run>pinpad-...
    m = re.search(r'_(\d+)pinpad', old)
    seed = m.group(1) if m else tokens[-3]
  return run(project, old, int(seed), alpha)
