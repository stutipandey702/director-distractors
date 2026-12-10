import embodied
import numpy as np


COLORS = {
    1: (255,   0,   0),
    2: (  0, 255,   0),
    3: (  0,   0, 255),
    4: (255, 255,   0),
    5: (255,   0, 255),
    6: (  0, 255, 255),
    7: (128,   0, 128),
    8: (  0, 128, 128),
}

TASK_TO_NUM_ROOMS = {
    'three': 3,
    'four': 4,
    'five': 5,
    'six': 6,
    'seven': 7,
    'eight': 8,
}


class Hallway(embodied.Env):

  DISTRACTOR_COLOR = (255, 165, 0)  # orange

  def __init__(self, task, walls=True, distractors=True, distractors_per_room=4, grid_size=32, length=10000, seed=0, episodic=True):
    assert length > 0
    assert grid_size in (16, 32), f'grid_size must be 16 or 32, got {grid_size}'
    self.num_rooms = TASK_TO_NUM_ROOMS[task]
    self.walls = walls
    self.distractors_enabled = distractors
    self.distractors_per_room = distractors_per_room
    self.episodic = episodic
    self.gs = grid_size
    self.repeat = 64 // self.gs
    self.length = length
    self.random = np.random.RandomState(seed)
    self.distractor_random = np.random.RandomState(seed + 1000)

    # Build grid: 0 = open, -1 = wall, 1..N = room id
    self.grid = np.zeros((self.gs, self.gs), dtype=np.int32)

    # Border walls
    self.grid[0, :] = -1
    self.grid[self.gs - 1, :] = -1
    self.grid[:, 0] = -1
    self.grid[:, self.gs - 1] = -1

    # Interior dimensions
    interior_width = self.gs - 2
    num_interior_walls = (self.num_rooms - 1) if self.walls else 0
    usable_width = interior_width - num_interior_walls
    room_width = usable_width // self.num_rooms
    remainder = usable_width % self.num_rooms

    # Assign room ids with wall columns in between
    x_start = 1
    self.room_ranges = []
    for room_id in range(1, self.num_rooms + 1):
      w = room_width + (1 if room_id <= remainder else 0)
      x_end = x_start + w
      self.grid[x_start:x_end, 1:self.gs - 1] = room_id
      self.room_ranges.append((x_start, x_end))
      x_start = x_end
      if self.walls and room_id < self.num_rooms:
        for y in range(1, self.gs - 1):
          self.grid[x_start, y] = -1
        # Open a gap: alternating top/bottom placement
        gap_size = 6 if self.gs == 32 else 3
        if room_id % 2 == 1:
          gap_start = 1  # top
        else:
          gap_start = self.gs - 1 - gap_size  # bottom
        for gy in range(gap_start, gap_start + gap_size):
          self.grid[x_start, gy] = room_id + 1
        x_start += 1

    # Compute spawns: bottom row of room 1 (farthest from top door)
    bottom_y = self.gs - 2
    self.spawns = [(x, bottom_y) for x in range(self.gs) if self.grid[x, bottom_y] == 1]

    self.last_room_id = self.num_rooms
    self.player = None
    self.steps = None
    self.done = None
    self.countdown = None

    # Pre-compute open cells for distractor path generation
    self.open_cells = []
    for x in range(self.gs):
      for y in range(self.gs):
        if self.grid[x, y] != -1:
          self.open_cells.append((x, y))

    self.num_distractors = (self.num_rooms * self.distractors_per_room) if self.distractors_enabled else 0
    self.distractor_paths = []
    self._precompute_distractor_paths()

    print(f'Created Hallway env with {self.num_rooms} rooms, walls={self.walls}, distractors={self.distractors_enabled}')

  def _precompute_distractor_paths(self, path_length=10000):
    """Pre-compute random walk paths for distractors, confined to their room, no two sharing a cell."""
    self.distractor_paths = []
    moves = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0),
             (1, 1), (1, -1), (-1, 1), (-1, -1)]
    for room_id in range(1, self.num_rooms + 1):
      room_cells = [(x, y) for x in range(self.gs) for y in range(self.gs) if self.grid[x, y] == room_id]
      room_set = set(room_cells)
      available = list(room_cells)
      starts = []
      for _ in range(self.distractors_per_room):
        idx = self.distractor_random.randint(len(available))
        starts.append(available.pop(idx))
      paths = [[s] for s in starts]
      positions = list(starts)
      for _ in range(path_length):
        for i in range(len(positions)):
          move = moves[self.distractor_random.randint(len(moves))]
          nx, ny = positions[i][0] + move[0], positions[i][1] + move[1]
          occupied = set(positions[j] for j in range(len(positions)) if j != i)
          if (nx, ny) in room_set and (nx, ny) not in occupied:
            positions[i] = (nx, ny)
          paths[i].append(positions[i])
      self.distractor_paths.extend(paths)
    self.distractor_step = 0

  def _bump_player(self, distractor_pos):
    """Bump the player to a random adjacent open cell that isn't a wall or distractor, staying in the same room."""
    px, py = self.player
    current_room = self.grid[px, py]
    neighbors = []
    for dx in [-1, 0, 1]:
      for dy in [-1, 0, 1]:
        if dx == 0 and dy == 0:
          continue
        nx, ny = px + dx, py + dy
        if 0 <= nx < self.gs and 0 <= ny < self.gs and self.grid[nx, ny] == current_room and (nx, ny) not in distractor_pos:
          neighbors.append((nx, ny))
    if neighbors:
      self.player = neighbors[self.random.randint(len(neighbors))]

  def _distractor_positions(self):
    """Return set of current distractor positions."""
    positions = set()
    for path in self.distractor_paths:
      idx = self.distractor_step % len(path)
      positions.add(path[idx])
    return positions

  @property
  def act_space(self):
    return {
        'action': embodied.Space(np.float32, (2,), np.full(2, -1.0), np.full(2, 1.0)),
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

  @staticmethod
  def _continuous_to_move(action):
    dx, dy = float(action[0]), float(action[1])
    move_x = 1 if dx > 0.33 else (-1 if dx < -0.33 else 0)
    move_y = 1 if dy > 0.33 else (-1 if dy < -0.33 else 0)
    return (move_x, move_y)

  def _safe_spawn(self):
    """Pick a spawn cell not occupied by a distractor."""
    distractor_pos = self._distractor_positions()
    safe = [s for s in self.spawns if s not in distractor_pos]
    if safe:
      return safe[self.random.randint(len(safe))]
    return self.spawns[self.random.randint(len(self.spawns))]

  def step(self, action):
    if self.done or action['reset']:
      self.steps = 0
      self.done = False
      self.countdown = 0
      self.distractor_step = 0
      self.player = self._safe_spawn()
      return self._obs(reward=0.0, is_first=True)

    if self.countdown:
      self.countdown -= 1
      if self.countdown == 0:
        self.player = self._safe_spawn()

    # Advance distractors and bump agent if a distractor lands on it
    self.distractor_step += 1
    distractor_pos = self._distractor_positions()
    bumped = False
    if self.player in distractor_pos:
      self._bump_player(distractor_pos)
      bumped = True

    reward = 0.0
    # Agent loses turn if bumped
    if not bumped:
      move_x, move_y = self._continuous_to_move(action['action'])
      x = np.clip(self.player[0] + move_x, 0, self.gs - 1)
      y = np.clip(self.player[1] + move_y, 0, self.gs - 1)
      tile = self.grid[x, y]
      if tile != -1 and (x, y) not in distractor_pos:
        self.player = (x, y)

    terminated = False
    if self.grid[self.player[0], self.player[1]] == self.last_room_id and not self.countdown:
      reward = 10.0
      if self.episodic:
        self.done = True
        terminated = True
      else:
        self.countdown = 10

    self.steps += 1
    self.done = self.done or (self.steps >= self.length)
    return self._obs(reward=reward, is_last=self.done, is_terminal=terminated)

  def render(self):
    grid_img = np.zeros((self.gs, self.gs, 3), np.uint8) + 255
    white = np.array([255, 255, 255])
    if self.countdown:
      grid_img[:] = (223, 255, 223)

    current_room = self.grid[self.player[0], self.player[1]]

    for x in range(self.gs):
      for y in range(self.gs):
        cell = self.grid[x, y]
        if cell == -1:
          grid_img[x, y] = (192, 192, 192)
        elif cell > 0:
          color = np.array(COLORS[cell])
          if cell == current_room:
            grid_img[x, y] = color
          else:
            grid_img[x, y] = (10 * color + 90 * white) / 100

    # Render distractors
    for path in self.distractor_paths:
      idx = self.distractor_step % len(path)
      pos = path[idx]
      if pos != self.player:
        grid_img[pos] = self.DISTRACTOR_COLOR

    # Render player on top
    grid_img[self.player] = (0, 0, 0)

    image = np.repeat(np.repeat(grid_img, self.repeat, 0), self.repeat, 1)
    return image.transpose((1, 0, 2))

  def _obs(self, reward, is_first=False, is_last=False, is_terminal=False):
    return dict(
        image=self.render(), reward=reward, is_first=is_first, is_last=is_last,
        is_terminal=is_terminal)
