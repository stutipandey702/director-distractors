import embodied
import numpy as np


ROOM_COLORS = {
    1: (255,   0,   0),   # Red
    2: (  0, 255,   0),   # Green
    3: (  0,   0, 255),   # Blue
    4: (255, 255,   0),   # Yellow
}

ROOM_PATTERNS = {
    1: 'bounce_h',
    2: 'bounce_v',
    3: 'bounce_v',
    4: 'bounce_h',
}

GOAL_COLOR = (0, 200, 0)

ACTION_MOVES = {
    0: ( 0, -1),   # up
    1: ( 0,  1),   # down
    2: (-1,  0),   # left
    3: ( 1,  0),   # right
}


class Rooms(embodied.Env):

  DISTRACTOR_COLOR = (255, 165, 0)  # orange

  def __init__(self, distractors_per_room=6, grid_size=16, length=10000, seed=0,
               random_distractor_colors=True, distractor_speed=1,
               visual_distractors=True, goal_tol=1):
    assert length > 0
    assert grid_size == 16, f'grid_size must be 16, got {grid_size}'
    self.distractors_per_room = distractors_per_room
    self.gs = grid_size
    self.repeat = 4  # 16 * 4 = 64
    self.length = length
    self.random_distractor_colors = random_distractor_colors
    self.distractor_speed = distractor_speed
    self.visual_distractors = visual_distractors
    self.goal_tol = goal_tol
    self.random = np.random.RandomState(seed)
    self.distractor_random = np.random.RandomState(seed + 1000)
    self.color_random = np.random.RandomState(seed + 2000)

    # Build grid: 0 = open, -1 = wall, 1..4 = room id
    # 16x16 layout:
    #   Columns: x=1..6  (room 1/3),  x=9..14 (room 2/4)
    #   Rows:    y=1..6  (room 1/2),  y=9..14 (room 3/4)
    #   Vertical wall:   x=7, 8
    #   Horizontal wall: y=7, 8
    self.grid = np.zeros((self.gs, self.gs), dtype=np.int32)

    # Border walls
    self.grid[0, :]          = -1
    self.grid[self.gs - 1, :] = -1
    self.grid[:, 0]           = -1
    self.grid[:, self.gs - 1] = -1

    # Internal walls (2 cells thick)
    self.grid[7, :] = -1
    self.grid[8, :] = -1
    self.grid[:, 7] = -1
    self.grid[:, 8] = -1

    # Room assignments
    self.grid[1:7,  1:7]  = 1   # Room 1 (top-left,     spawn)
    self.grid[9:15, 1:7]  = 2   # Room 2 (top-right)
    self.grid[1:7,  9:15] = 3   # Room 3 (bottom-left)
    self.grid[9:15, 9:15] = 4   # Room 4 (bottom-right, goal)

    # Doors (2 cells wide, all adjacent room pairs connected)
    self.door_cells = set()
    # 1↔2: through x=7,8 at y=3,4
    for dy in (3, 4):
      self.grid[7, dy] = 2;  self.door_cells.add((7, dy))
      self.grid[8, dy] = 2;  self.door_cells.add((8, dy))
    # 3↔4: through x=7,8 at y=11,12
    for dy in (11, 12):
      self.grid[7, dy] = 4;  self.door_cells.add((7, dy))
      self.grid[8, dy] = 4;  self.door_cells.add((8, dy))
    # 1↔3: through y=7,8 at x=3,4
    for dx in (3, 4):
      self.grid[dx, 7] = 3;  self.door_cells.add((dx, 7))
      self.grid[dx, 8] = 3;  self.door_cells.add((dx, 8))
    # 2↔4: through y=7,8 at x=11,12
    for dx in (11, 12):
      self.grid[dx, 7] = 4;  self.door_cells.add((dx, 7))
      self.grid[dx, 8] = 4;  self.door_cells.add((dx, 8))

    # Goal: center of room 4
    self.goal_cells = {(11, 11)}

    # Spawns: all room 1 cells
    self.spawns = [(x, y) for x in range(self.gs)
                   for y in range(self.gs) if self.grid[x, y] == 1]

    # Pre-compute room cell sets (excluding door cells)
    self.num_distractors = 4 * self.distractors_per_room
    self.room_cells = {}
    for room_id in range(1, 5):
      self.room_cells[room_id] = [
          (x, y) for x in range(self.gs) for y in range(self.gs)
          if self.grid[x, y] == room_id and (x, y) not in self.door_cells
      ]

    self.player = None
    self.steps  = None
    self.done   = None
    self.env_step = 0

    self.distractor_paths = []
    self.distractor_steps = []
    self.distractor_pos   = []
    self.distractor_colors = None

    print(f'Created Rooms env with distractors_per_room={self.distractors_per_room}, grid={self.gs}')

  # ---------------------------------------------------------------------------
  # Distractor helpers
  # ---------------------------------------------------------------------------

  def _precompute_distractor_paths(self):
    """Build deterministic bounce paths per room; randomize start positions."""
    self.distractor_paths = []

    for room_id in range(1, 5):
      pattern    = ROOM_PATTERNS[room_id]
      room_cells = self.room_cells[room_id]
      xs = sorted(set(x for x, y in room_cells))
      ys = sorted(set(y for x, y in room_cells))
      x_min, x_max = xs[0], xs[-1]
      y_min, y_max = ys[0], ys[-1]

      if pattern == 'bounce_h':
        rows = list(ys)
        self.distractor_random.shuffle(rows)
        for d in range(self.distractors_per_room):
          row  = rows[d % len(rows)]
          path = ([(x, row) for x in range(x_min, x_max + 1)] +
                  [(x, row) for x in range(x_max - 1, x_min, -1)])
          self.distractor_paths.append(path)

      elif pattern == 'bounce_v':
        cols = list(xs)
        self.distractor_random.shuffle(cols)
        for d in range(self.distractors_per_room):
          col  = cols[d % len(cols)]
          path = ([(col, y) for y in range(y_min, y_max + 1)] +
                  [(col, y) for y in range(y_max - 1, y_min, -1)])
          self.distractor_paths.append(path)

    # Randomize starting positions, avoiding goal cells
    self.distractor_steps = [0] * len(self.distractor_paths)
    self.distractor_pos   = [None] * len(self.distractor_paths)
    reserved = set(self.goal_cells)
    for i, path in enumerate(self.distractor_paths):
      valid = [j for j, pos in enumerate(path) if pos not in reserved]
      if not valid:
        valid = list(range(len(path)))
      step = valid[self.distractor_random.randint(len(valid))]
      self.distractor_steps[i] = step
      self.distractor_pos[i]   = path[step]

    self._ensure_paths_clear()

    # Pre-compute random color sequences (one per distractor)
    if self.random_distractor_colors:
      self.distractor_colors = [
          self.color_random.randint(0, 256, size=(10000, 3)).astype(np.uint8)
          for _ in range(self.num_distractors)
      ]
    else:
      self.distractor_colors = None

  def _path_exists(self, start, goal, blocked):
    from collections import deque
    start, goal = tuple(start), tuple(goal)
    if start == goal:
      return True
    visited = {start}
    q = deque([start])
    while q:
      x, y = q.popleft()
      for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nx, ny = x + dx, y + dy
        if (nx, ny) == goal:
          return True
        if (0 <= nx < self.gs and 0 <= ny < self.gs
            and self.grid[nx, ny] > 0
            and (nx, ny) not in blocked
            and (nx, ny) not in visited):
          visited.add((nx, ny))
          q.append((nx, ny))
    return False

  def _ensure_paths_clear(self):
    """Remove minimum distractors so a path from room-1 to goal exists."""
    goal    = next(iter(self.goal_cells))
    spawn   = self.spawns[0]
    blocked = set(p for p in self.distractor_pos if p is not None)
    while not self._path_exists(spawn, goal, blocked):
      removed = False
      for i, pos in enumerate(self.distractor_pos):
        if pos is None:
          continue
        test = blocked - {pos}
        if self._path_exists(spawn, goal, test):
          blocked.discard(pos)
          self.distractor_pos[i] = None
          removed = True
          break
      if not removed:
        break

  def _distractor_positions(self):
    return set(p for p in self.distractor_pos if p is not None)

  def _safe_spawn(self):
    distractor_pos = self._distractor_positions()
    safe = [s for s in self.spawns if s not in distractor_pos]
    if safe:
      return safe[self.random.randint(len(safe))]
    return self.spawns[self.random.randint(len(self.spawns))]

  # ---------------------------------------------------------------------------
  # Embodied interface
  # ---------------------------------------------------------------------------

  @property
  def act_space(self):
    return {
        'action': embodied.Space(np.int32, (), 0, 3),
        'reset':  embodied.Space(bool),
    }

  @property
  def obs_space(self):
    sz = self.gs * self.repeat
    return {
        'image':       embodied.Space(np.uint8, (sz, sz, 3)),
        'reward':      embodied.Space(np.float32),
        'is_first':    embodied.Space(bool),
        'is_last':     embodied.Space(bool),
        'is_terminal': embodied.Space(bool),
    }

  def step(self, action):
    if self.done or action['reset']:
      self.steps    = 0
      self.done     = False
      self.env_step = 0
      self._precompute_distractor_paths()
      self.player = self._safe_spawn()
      return self._obs(reward=0.0, is_first=True)

    # 1. Advance distractors every distractor_speed steps
    self.env_step += 1
    if self.env_step % self.distractor_speed == 0:
      for i, path in enumerate(self.distractor_paths):
        if self.distractor_pos[i] is None:
          continue
        next_step = (self.distractor_steps[i] + 1) % len(path)
        next_pos  = path[next_step]
        if self.visual_distractors or next_pos != self.player:
          self.distractor_steps[i] = next_step
          self.distractor_pos[i]   = next_pos

    distractor_pos = self._distractor_positions()

    # 2. Apply agent move — wall blocking; distractor blocking only if not visual
    a = int(action['action'])
    move_x, move_y = ACTION_MOVES[a]
    x = int(np.clip(self.player[0] + move_x, 0, self.gs - 1))
    y = int(np.clip(self.player[1] + move_y, 0, self.gs - 1))
    if self.grid[x, y] != -1 and (self.visual_distractors or (x, y) not in distractor_pos):
      self.player = (x, y)

    # 3. Check goal
    reward     = 0.0
    terminated = False
    goal = next(iter(self.goal_cells))
    dist = abs(self.player[0] - goal[0]) + abs(self.player[1] - goal[1])
    if dist <= self.goal_tol:
      reward     = 1.0
      self.done  = True
      terminated = True

    self.steps += 1
    self.done = self.done or (self.steps >= self.length)
    return self._obs(reward=reward, is_last=self.done, is_terminal=terminated)

  def render(self):
    grid_img = np.zeros((self.gs, self.gs, 3), np.uint8)
    white    = np.array([255, 255, 255])

    for x in range(self.gs):
      for y in range(self.gs):
        cell = self.grid[x, y]
        if cell == -1:
          grid_img[x, y] = (192, 192, 192)
        elif cell > 0:
          color = np.array(ROOM_COLORS[cell])
          grid_img[x, y] = (10 * color + 90 * white) / 100

    for gx, gy in self.goal_cells:
      grid_img[gx, gy] = GOAL_COLOR

    for i, pos in enumerate(self.distractor_pos):
      if pos is None or pos == self.player:
        continue
      if self.distractor_colors is not None:
        grid_img[pos] = self.distractor_colors[i][self.distractor_steps[i] % 10000]
      else:
        grid_img[pos] = self.DISTRACTOR_COLOR

    grid_img[self.player] = (0, 0, 0)

    image = np.repeat(np.repeat(grid_img, self.repeat, 0), self.repeat, 1)
    return image.transpose((1, 0, 2))

  def _obs(self, reward, is_first=False, is_last=False, is_terminal=False):
    return dict(
        image=self.render(),
        reward=np.float32(reward),
        is_first=is_first,
        is_last=is_last,
        is_terminal=is_terminal,
    )
