import collections

import embodied
import numpy as np


class PinPad(embodied.Env):

  COLORS = {
      '1': (255,   0,   0),
      '2': (  0, 255,   0),
      '3': (  0,   0, 255),
      '4': (255, 255,   0),
      '5': (255,   0, 255),
      '6': (  0, 255, 255),
      '7': (128,   0, 128),
      '8': (  0, 128, 128),
  }

  # Exogenous noise colors: visually distinct from all pad colors, walls
  # (gray), background (white/light-green), and player (black).
  # Chosen to avoid: red, green, blue, yellow, magenta, cyan, purple, teal.
  NOISE_COLORS = np.array([
      (255, 140,   0),   # orange
      (210, 105,  30),   # chocolate brown
      ( 75,   0, 130),   # indigo
      (255,  99,  71),   # coral
  ], dtype=np.uint8)

  def __init__(self, task, length=10000, noise=True, noise_period=4):
    """
    Args:
      task:         one of 'three', 'four', ..., 'eight'
      length:       episode length in steps
      noise:        whether to render exogenous background noise
      noise_period: how many steps each color is held before advancing.
                    1 = change every step, 4 = hold each color for 4 steps.
                    The cycle order is randomised once per episode reset, but
                    is then fully deterministic: knowing the current color
                    uniquely determines the next color.
    """
    assert length > 0
    layout = {
        'three': LAYOUT_THREE,
        'four': LAYOUT_FOUR,
        'five': LAYOUT_FIVE,
        'six': LAYOUT_SIX,
        'seven': LAYOUT_SEVEN,
        'eight': LAYOUT_EIGHT,
    }[task]
    self.layout = np.array([list(line) for line in layout.split('\n')]).T
    assert self.layout.shape == (16, 14), self.layout.shape
    self.length = length
    self.noise = noise
    self.noise_period = noise_period
    self.random = np.random.RandomState()
    self.pads = set(self.layout.flatten().tolist()) - set('* #\n')
    self.target = tuple(sorted(self.pads))
    self.spawns = []
    for (x, y), char in np.ndenumerate(self.layout):
      if char != '#':
        self.spawns.append((x, y))
    print(f'Created PinPadDistractors env with sequence: {"->".join(self.target)}')
    self.sequence = collections.deque(maxlen=len(self.target))
    self.player = None
    self.steps = None
    self.done = None
    self.countdown = None
    # noise state
    self._noise_cycle = None  # length-N array of color indices (random permutation)
    self._noise_step = None   # counts up each env step; drives cycle position

  @property
  def act_space(self):
    return {
        'action': embodied.Space(np.int64, (), 0, 5),
        'reset': embodied.Space(bool),
    }

  @property
  def obs_space(self):
    return {
        'image': embodied.Space(np.uint8, (64, 64, 3)),
        'reward': embodied.Space(np.float32),
        'is_first': embodied.Space(bool),
        'is_last': embodied.Space(bool),
        'is_terminal': embodied.Space(bool),
    }

  def _reset_noise(self):
    """Sample a fresh random permutation of the noise colors for this episode."""
    n = len(self.NOISE_COLORS)
    self._noise_cycle = self.random.permutation(n).astype(np.int8)
    self._noise_step = 0
    cycle_names = ['orange', 'brown', 'indigo', 'coral']
    order = ' -> '.join(cycle_names[i] for i in self._noise_cycle)
    print(f'  Noise cycle for this episode: {order}')

  def _current_noise_color(self):
    """
    Return the RGB color for all background cells at the current step.

    The position in the cycle advances every `noise_period` steps, making the
    sequence fully deterministic given the current color: the next color is
    always cycle[(pos + 1) % N].
    """
    n = len(self._noise_cycle)
    cycle_pos = (self._noise_step // self.noise_period) % n
    color_idx = self._noise_cycle[cycle_pos]
    return self.NOISE_COLORS[color_idx]

  def step(self, action):
    if self.done or action['reset']:
      self.player = self.spawns[self.random.randint(len(self.spawns))]
      self.sequence.clear()
      self.steps = 0
      self.done = False
      self.countdown = 0
      if self.noise:
        self._reset_noise()
      return self._obs(reward=0.0, is_first=True)
    if self.countdown:
      self.countdown -= 1
      if self.countdown == 0:
        self.player = self.spawns[self.random.randint(len(self.spawns))]
        self.sequence.clear()
    reward = 0.0
    move = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)][action['action']]
    x = np.clip(self.player[0] + move[0], 0, 15)
    y = np.clip(self.player[1] + move[1], 0, 13)
    tile = self.layout[x][y]
    if tile != '#':
      self.player = (x, y)
    if tile in self.pads:
      if not self.sequence or self.sequence[-1] != tile:
        self.sequence.append(tile)
    if tuple(self.sequence) == self.target and not self.countdown:
      reward += 10.0
      self.countdown = 10
    self.steps += 1
    # Advance noise every step — exogenous, independent of agent actions
    if self.noise:
      self._noise_step += 1
    self.done = self.done or (self.steps >= self.length)
    return self._obs(reward=reward, is_last=self.done)

  def render(self):
    white = np.array([255, 255, 255], dtype=np.uint8)
    bg = np.array([223, 255, 223], dtype=np.uint8) if self.countdown else white
    grid = np.tile(bg, (16, 16, 1)).astype(np.uint8)

    # Background noise: all open cells share the same color this step
    if self.noise and self._noise_cycle is not None:
      noise_color = self._current_noise_color()
    else:
      noise_color = None

    white_i = white.astype(np.int32)
    current = self.layout[self.player[0]][self.player[1]]
    for (x, y), char in np.ndenumerate(self.layout):
      if char == '#':
        grid[x, y] = (192, 192, 192)
      elif char in self.pads:
        color = np.array(self.COLORS[char], dtype=np.int32)
        grid[x, y] = color if char == current else (10 * color + 90 * white_i) // 100
      elif char == ' ' and noise_color is not None:
        grid[x, y] = noise_color

    grid[self.player] = (0, 0, 0)
    grid[:, -2:] = (192, 192, 192)
    for i, char in enumerate(self.sequence):
      grid[2 * i + 1, -2] = self.COLORS[char]

    image = np.repeat(np.repeat(grid, 4, 0), 4, 1)
    return image.transpose((1, 0, 2))

  def _obs(self, reward, is_first=False, is_last=False, is_terminal=False):
    return dict(
        image=self.render(), reward=reward, is_first=is_first, is_last=is_last,
        is_terminal=is_terminal)


LAYOUT_THREE = """
################
#1111      3333#
#1111      3333#
#1111      3333#
#1111      3333#
#              #
#              #
#              #
#              #
#     2222     #
#     2222     #
#     2222     #
#     2222     #
################
""".strip('\n')

LAYOUT_FOUR = """
################
#1111      4444#
#1111      4444#
#1111      4444#
#1111      4444#
#              #
#              #
#              #
#              #
#3333      2222#
#3333      2222#
#3333      2222#
#3333      2222#
################
""".strip('\n')

LAYOUT_FIVE = """
################
#          4444#
#111       4444#
#111       4444#
#111           #
#111        555#
#           555#
#           555#
#333        555#
#333           #
#333       2222#
#333       2222#
#          2222#
################
""".strip('\n')

LAYOUT_SIX = """
################
#111        555#
#111        555#
#111        555#
#              #
#33          66#
#33          66#
#33          66#
#33          66#
#              #
#444        222#
#444        222#
#444        222#
################
""".strip('\n')

LAYOUT_SEVEN = """
################
#111        444#
#111        444#
#11          44#
#              #
#33          55#
#33          55#
#33          55#
#33          55#
#              #
#66          22#
#666  7777  222#
#666  7777  222#
################
""".strip('\n')

LAYOUT_EIGHT = """
################
#111  8888  444#
#111  8888  444#
#11          44#
#              #
#33          55#
#33          55#
#33          55#
#33          55#
#              #
#66          22#
#666  7777  222#
#666  7777  222#
################
""".strip('\n')