import functools

import embodied

def load_env(
    task, amount=1, parallel='none', daemon=False, restart=False, seed=None,
    **kwargs):
  ctors = []
  for index in range(amount):
    ctor = functools.partial(load_single_env, task, **kwargs)
    if seed is not None:
      ctor = functools.partial(ctor, seed=hash((seed, index)) % (2 ** 31 - 1))
    if parallel != 'none':
      ctor = functools.partial(embodied.Parallel, ctor, parallel, daemon)
    if restart:
      ctor = functools.partial(embodied.wrappers.RestartOnException, ctor)
    ctors.append(ctor)
  envs = [ctor() for ctor in ctors]
  return embodied.BatchEnv(envs, parallel=(parallel != 'none'))


def load_single_env(
    task, size=(64, 64), repeat=1, mode='train', camera=-1, gray=False,
    length=0, logdir='/dev/null', discretize=0, sticky=True, lives=False,
    episodic=True, again=False, termination=False, weaker=1.0, checks=False,
    seed=None, distractors_per_room=0, video_path=None, env_alpha=0.7,
    video_dir=None, seg_scale=4):

  if task.startswith('pinpad-distractors_'):
    suite = 'pinpad-distractors'
    task = task[len('pinpad-distractors_'):]
  elif task.startswith('pinpad-diamonds_'):
    suite = 'pinpad-diamonds'
    task = task[len('pinpad-diamonds_'):]
  elif task.startswith('pinpad-video_'):
    suite = 'pinpad-video'
    task = task[len('pinpad-video_'):]
  elif task.startswith('pinpad-color_'):
    suite = 'pinpad-color'
    task = task[len('pinpad-color_'):]
  elif task.startswith('pinpad-saturation_'):
    suite = 'pinpad-saturation'
    task = task[len('pinpad-saturation_'):]
  elif task.startswith('dmc-videopool_'):
    suite = 'dmc-videopool'
    task = task[len('dmc-videopool_'):]
  elif task.startswith('dmc-video_'):
    suite = 'dmc-video'
    task = task[len('dmc-video_'):]
  elif task.startswith('dmc-color_'):
    suite = 'dmc-color'
    task = task[len('dmc-color_'):]
  elif task.startswith('dmc-saturation_'):
    suite = 'dmc-saturation'
    task = task[len('dmc-saturation_'):]
  elif task.startswith('dmc-diamonds_'):
    suite = 'dmc-diamonds'
    task = task[len('dmc-diamonds_'):]
  else:
    suite, task = task.split('_', 1)

  if suite == 'dummy':
    from . import dummy
    env = dummy.Dummy(task, size, length or 100)
  elif suite == 'gym':
    from . import gym
    env = gym.Gym(task)
  elif suite == 'bsuite':
    import bsuite
    from . import dmenv
    env = bsuite.load_from_id(task)
    env = dmenv.DMEnv(env)
    env = embodied.wrappers.FlattenTwoDimObs(env)
  elif suite == 'dmc':
    from . import dmc
    env = dmc.DMC(task, repeat, size, camera)
  elif suite == 'atari':
    from . import atari
    env = atari.Atari(task, repeat, size, gray, lives=lives, sticky=sticky)
  elif suite == 'crafter':
    from . import crafter
    assert repeat == 1
    # outdir = embodied.Path(logdir) / 'crafter' if mode == 'train' else None
    outdir = None
    env = crafter.Crafter(task, size, outdir)
  elif suite == 'dmlab':
    from . import dmlab
    env = dmlab.DMLab(task, repeat, size, mode, seed=seed, episodic=episodic)
  elif suite == 'robodesk':
    from . import robodesk
    env = robodesk.RoboDesk(task, mode, repeat, length or 2000)
  elif suite == 'minecraft':
    from . import minecraft
    env = minecraft.Minecraft(task, repeat, size, length or 24000)
  elif suite == 'loconav':
    from . import loconav
    env = loconav.LocoNav(
        task, repeat, size, camera,
        again=again, termination=termination, weaker=weaker)
  elif suite == 'pinpad':
    from . import pinpad
    assert repeat == 1
    assert size == (64, 64)
    env = pinpad.PinPad(task, length or 2000)
  elif suite == 'pinpad-distractors':
    from . import pinpad_distractors
    assert repeat == 1
    assert size == (64, 64)
    env = pinpad_distractors.PinPad(task, length or 2000)
  elif suite == 'pinpad-diamonds':
    from . import pinpad_diamonds
    assert repeat == 1
    assert size == (64, 64)
    env = pinpad_diamonds.PinPad(task, length or 2000, env_alpha=env_alpha)
  elif suite == 'pinpad-video':
    # Video replaces only the white background; pads, walls, player and the
    # memory strip stay on top. env_alpha is the fade toward white (0 = full
    # video), same as the original pinpad video runs.
    from . import pinpad_video
    assert repeat == 1
    assert size == (64, 64)
    env = pinpad_video.PinPad(
        task, length or 2000, video_path=video_path, fade_alpha=env_alpha)
  elif suite == 'dmc-video':
    from . import dmc
    from .distractor_wrapper import VideoDistractor
    env = dmc.DMC(task, repeat, size, camera, extend_floor=True, seg_scale=seg_scale)
    env = VideoDistractor(env, video_path=video_path, env_alpha=env_alpha)
  elif suite == 'dmc-videopool':
    from . import dmc
    from .distractor_wrapper import VideoPoolDistractor
    env = dmc.DMC(task, repeat, size, camera, extend_floor=True, seg_scale=seg_scale)
    env = VideoPoolDistractor(
        env, video_dir=video_dir, env_alpha=env_alpha, seed=seed)
  elif suite == 'dmc-color':
    from . import dmc
    from .distractor_wrapper import ColorDistractor
    env = dmc.DMC(task, repeat, size, camera, extend_floor=True, seg_scale=seg_scale)
    env = ColorDistractor(env, seed=seed, env_alpha=env_alpha)
  elif suite == 'pinpad-color':
    from . import pinpad
    from .distractor_wrapper import ColorDistractor
    assert repeat == 1
    assert size == (64, 64)
    env = pinpad.PinPad(task, length or 2000)
    env = ColorDistractor(env, seed=seed, env_alpha=env_alpha)
  elif suite == 'dmc-saturation':
    from . import dmc
    from .distractor_wrapper import SaturationDistractor
    env = dmc.DMC(task, repeat, size, camera)
    env = SaturationDistractor(env)
  elif suite == 'dmc-diamonds':
    from . import dmc
    from .distractor_wrapper import DiamondsDistractor
    env = dmc.DMC(task, repeat, size, camera, seg_scale=seg_scale)
    env = DiamondsDistractor(env, seed=seed, env_alpha=env_alpha)
  elif suite == 'pinpad-saturation':
    from . import pinpad_saturation
    assert repeat == 1
    assert size == (64, 64)
    env = pinpad_saturation.PinPad(task, length or 2000)
  elif suite == 'hallway':
    from . import hallway
    assert repeat == 1
    assert size == (64, 64)
    env = hallway.Hallway(task, length = length or 2000)
  elif suite == 'rooms':
    from . import rooms
    assert repeat == 1
    env = rooms.Rooms(length=length or 2000, seed=seed or 0, distractors_per_room=distractors_per_room)
  elif suite == 'rooms9':
    from . import rooms9
    assert repeat == 1
    # task examples: 'easy', 'medium', 'hard', 'visual_easy', 'visual_medium', 'visual_hard'
    _dpr = {'easy': 0, 'medium': 3, 'hard': 5}
    _visual = task.startswith('visual')
    _diff = task[len('visual_'):] if task.startswith('visual_') else task
    env = rooms9.Rooms9(
        distractors_per_room=_dpr.get(_diff, 0),
        ob_type='pixels' if _visual else 'states',
        length=length or 2000,
        seed=seed or 0,
    )
  elif suite == 'minihack':
    from . import minihack_utils, env_wrappers
    mh = minihack_utils.MiniHackRegister(task)
    resized_mh = env_wrappers.ResizeImageInDictWrapper(mh, image_key = 'pixel_crop', shape = (64, 64))
    env = env_wrappers.MiniHackGymnasiumWrapper(resized_mh, env_obs_key='pixel_crop')
    # env = env_wrappers.SuccessWrapper(env_wrappers.GymWrapper(minihack_utils.MiniHackRegister(task), env_obs_key='pixel_crop'))
    # env = env_wrappers.OneHotAction(env)
  else:
    raise NotImplementedError(suite)
  for name, space in env.act_space.items():
    if name == 'reset':
      continue
    if space.discrete:
      env = embodied.wrappers.OneHotAction(env, name)
    elif discretize:
      env = embodied.wrappers.DiscretizeAction(env, name, discretize)
    else:
      env = embodied.wrappers.NormalizeAction(env, name)
  if length:
    env = embodied.wrappers.TimeLimit(env, length)
  env = embodied.wrappers.ExpandScalars(env)
  if checks:
    env = embodied.wrappers.CheckSpaces(env)
  return env


__all__ = [
    k for k, v in list(locals().items())
    if type(v).__name__ in ('type', 'function') and not k.startswith('_')]
