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

  # Diamond distractor colors: distinct from all pad colors (red, green, blue,
  # yellow, magenta, cyan, purple, teal), walls (gray), background (white),
  # and player (black). Also distinct from each other.
  DIAMOND_COLORS = np.array([
      (255, 140,   0),   # orange
      (210, 105,  30),   # brown
      ( 75,   0, 130),   # indigo
      (255,  99,  71),   # coral
      (  0, 180,  90),   # spring green  (distinct from pure green)
      (180,   0, 180),   # deep magenta-rose (distinct from magenta)
      (255, 215,   0),   # gold           (distinct from yellow)
      ( 30, 144, 255),   # dodger blue    (distinct from pure blue)
      (160,  82,  45),   # sienna
      (220,  20,  60),   # crimson        (distinct from pure red)
  ], dtype=np.uint8)

  # Each diamond moves by (dx, dy) in *grid* coords every step.
  # We use a fixed set of unit/diagonal velocities so motion is varied but
  # simple — one grid cell per step, wrapping at the image boundary.
  _VELOCITIES = np.array([
      ( 1,  0), (-1,  0), ( 0,  1), ( 0, -1),
      ( 1,  1), (-1,  1), ( 1, -1), (-1, -1),
      ( 1,  0), ( 0,  1),   # extras so we have ≥10
  ], dtype=np.int32)

  # Diamond half-size in *pixel* coords (after the 4× upscale).
  # 3 → diamond 7 px across (|dx| + |dy| <= 3); roughly agent-sized.
  DIAMOND_HALF = 3

  NUM_DIAMONDS = 7

  def __init__(self, task, length=10000, noise=True, env_alpha=0.0):
    """
    Args:
      task:      one of 'three', 'four', ..., 'eight'
      length:    episode length in steps
      noise:     whether to render the moving diamond distractors
      env_alpha: fade, same convention as the video distractor: fraction of
                 the env image kept where a diamond is drawn. 0 = opaque
                 diamonds, 0.7 = diamonds at 30% strength. Pads and player
                 are always redrawn on top at full strength.
    """
    assert length > 0
    layout = {
        'three': LAYOUT_THREE,
        'four':  LAYOUT_FOUR,
        'five':  LAYOUT_FIVE,
        'six':   LAYOUT_SIX,
        'seven': LAYOUT_SEVEN,
        'eight': LAYOUT_EIGHT,
    }[task]
    self.layout = np.array([list(line) for line in layout.split('\n')]).T
    assert self.layout.shape == (16, 14), self.layout.shape
    self.length = length
    self.noise = noise
    self.env_alpha = float(env_alpha)
    self.random = np.random.RandomState()
    self.pads = set(self.layout.flatten().tolist()) - set('* #\n')
    self.target = tuple(sorted(self.pads))
    self.spawns = []
    for (x, y), char in np.ndenumerate(self.layout):
      if char != '#':
        self.spawns.append((x, y))
    print(f'Created PinPadDiamonds env with sequence: {"->".join(self.target)}')
    self.sequence = collections.deque(maxlen=len(self.target))
    self.player = None
    self.steps = None
    self.done = None
    self.countdown = None
    # diamond distractor state (all in *pixel* space, post 4× upscale, 64×64)
    self._diamond_pos    = None   # (N, 2) float positions in pixel space
    self._diamond_vel    = None   # (N, 2) int pixel velocities per step
    self._diamond_colors = None   # (N, 3) uint8 RGB, random permutation each ep

  # ── spaces ────────────────────────────────────────────────────────────────

  @property
  def act_space(self):
    return {
        'action': embodied.Space(np.int64, (), 0, 5),
        'reset':  embodied.Space(bool),
    }

  @property
  def obs_space(self):
    return {
        'image':       embodied.Space(np.uint8, (64, 64, 3)),
        'reward':      embodied.Space(np.float32),
        'is_first':    embodied.Space(bool),
        'is_last':     embodied.Space(bool),
        'is_terminal': embodied.Space(bool),
    }

  # ── diamond helpers ────────────────────────────────────────────────────────

  def _reset_diamonds(self):
    """
    Initialise diamonds for a new episode:
      - Random starting positions anywhere in the 64×64 image.
      - Random permutation of the velocity set (one velocity per diamond).
      - Random permutation of the color palette (one color per diamond).
    After this call the entire trajectory is deterministic.
    """
    n = self.NUM_DIAMONDS
    img_size = 64

    # Positions: random float in [half, img_size-half) so diamonds start fully
    # inside the image.
    h = self.DIAMOND_HALF
    self._diamond_pos = self.random.uniform(
        h, img_size - h, size=(n, 2)).astype(np.float32)

    # Velocities: random permutation of the predefined set, scaled to pixels.
    # Each grid cell = 4 pixels after upscale; we move 4 px/step so diamonds
    # move at the same apparent speed as the player.
    vel_indices = self.random.permutation(len(self._VELOCITIES))[:n]
    self._diamond_vel = (self._VELOCITIES[vel_indices] * 4).astype(np.int32)

    # Colors: random permutation of the palette.
    color_indices = self.random.permutation(len(self.DIAMOND_COLORS))[:n]
    self._diamond_colors = self.DIAMOND_COLORS[color_indices]

  def _step_diamonds(self):
    """Advance all diamond positions by their fixed velocities, wrapping."""
    img_size = 64
    self._diamond_pos = (
        self._diamond_pos + self._diamond_vel
    ).astype(np.float32) % img_size

  def _draw_diamond(self, image, cx, cy, color):
    """Paint a filled diamond (|dx| + |dy| <= h) centred at (cx, cy)."""
    h = self.DIAMOND_HALF
    H, W = image.shape[:2]
    cx, cy = int(round(cx)), int(round(cy))
    for dy in range(-h, h + 1):
      for dx in range(-(h - abs(dy)), h - abs(dy) + 1):
        px, py = cx + dx, cy + dy
        if 0 <= px < W and 0 <= py < H:
          image[py, px] = color

  # ── core env ──────────────────────────────────────────────────────────────

  def step(self, action):
    if self.done or action['reset']:
      self.player = self.spawns[self.random.randint(len(self.spawns))]
      self.sequence.clear()
      self.steps = 0
      self.done = False
      self.countdown = 0
      if self.noise:
        self._reset_diamonds()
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
    # Advance diamonds every step — exogenous, independent of agent actions
    if self.noise:
      self._step_diamonds()
    self.done = self.done or (self.steps >= self.length)
    return self._obs(reward=reward, is_last=self.done)

  def render(self):
    white  = np.array([255, 255, 255], dtype=np.uint8)
    bg     = np.array([223, 255, 223], dtype=np.uint8) if self.countdown else white
    # grid is in (x, y) / (col, row) order internally, shape (16, 16)
    grid   = np.tile(bg, (16, 16, 1)).astype(np.uint8)
    white_i = white.astype(np.int32)

    current = self.layout[self.player[0]][self.player[1]]
    for (x, y), char in np.ndenumerate(self.layout):
      if char == '#':
        grid[x, y] = (192, 192, 192)
      elif char in self.pads:
        color = np.array(self.COLORS[char], dtype=np.int32)
        grid[x, y] = color if char == current else (10 * color + 90 * white_i) // 100

    grid[self.player] = (0, 0, 0)
    grid[:, -2:] = (192, 192, 192)
    for i, char in enumerate(self.sequence):
      grid[2 * i + 1, -2] = self.COLORS[char]

    # Upscale: (16, 16, 3) → (64, 64, 3), note grid is (W, H) so transpose first
    image = np.repeat(np.repeat(grid, 4, 0), 4, 1)  # (64, 64, 3) in (x, y) order
    image = image.transpose((1, 0, 2))               # → (H=64, W=64, 3)

    # Superimpose moving diamonds BEFORE redrawing foreground elements so those
    # always take visual precedence over any distractor that passes through them.
    if self.noise and self._diamond_pos is not None:
      background = image.copy()
      for i in range(self.NUM_DIAMONDS):
        cx, cy = self._diamond_pos[i]
        self._draw_diamond(image, cx, cy, self._diamond_colors[i])
      if self.env_alpha > 0:
        a = self.env_alpha
        image = (a * background.astype(np.float32)
                 + (1 - a) * image.astype(np.float32)).astype(np.uint8)

    # Coordinate system after upscale + transpose(1,0,2):
    # grid[x, y] → image[row=y*4, col=x*4]
    # i.e. grid x → image col, grid y → image row.

    # Redraw all pad cells so distractors never obscure them.
    white_i = np.array([255, 255, 255], dtype=np.int32)
    for (x, y), char in np.ndenumerate(self.layout):
      if char in self.pads:
        color = np.array(self.COLORS[char], dtype=np.int32)
        cell_color = color if char == current else (10 * color + 90 * white_i) // 100
        img_row = y * 4   # grid y → image row
        img_col = x * 4   # grid x → image col
        image[img_row:img_row+4, img_col:img_col+4] = cell_color

    # Redraw player (black dot) so distractors never obscure it.
    img_row = self.player[1] * 4  # grid y → image row
    img_col = self.player[0] * 4  # grid x → image col
    image[img_row:img_row+4, img_col:img_col+4] = (0, 0, 0)

    # Redraw memory strip (bottom 2 grid rows = image rows 56-63).
    image[56:, :] = (192, 192, 192)
    for i, char in enumerate(self.sequence):
      mem_col = (2 * i + 1) * 4   # grid x=2*i+1 → image col
      image[56:60, mem_col:mem_col+4] = self.COLORS[char]

    return image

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