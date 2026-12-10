import embodied
import numpy as np


ROOM_COLORS = {
    1: (255,   0,   0),   # Red
    2: (  0, 255,   0),   # Green
    3: (  0,   0, 255),   # Blue
    4: (255, 255,   0),   # Yellow
    5: (  0, 255, 255),   # Cyan
    6: (255,   0, 255),   # Magenta
    7: (255, 128,   0),   # Orange
    8: (128,   0, 255),   # Purple
    9: (  0, 128, 128),   # Teal
}

GOAL_COLOR = (0, 200, 0)

# Discrete actions: 0=up, 1=down, 2=left, 3=right
ACTION_MOVES = {
    0: (0, -1),   # up
    1: (0,  1),   # down
    2: (-1, 0),   # left
    3: ( 1, 0),   # right
}

ROOM_CENTERS = {
    1: (5,  5),
    2: (16, 5),
    3: (26, 5),
    4: (5,  16),
    5: (16, 16),
    6: (26, 16),
    7: (5,  26),
    8: (16, 26),
    9: (26, 26),
}


class Rooms9(embodied.Env):

    DISTRACTOR_COLOR = (255, 165, 0)  # orange

    def __init__(self, distractors_per_room=2, length=10000, seed=0,
                 distractor_speed=2, ob_type='pixels'):
        assert length > 0
        self.distractors_per_room = distractors_per_room
        self.gs = 32
        self.repeat = 2   # 32 * 2 = 64
        self.length = length
        self.distractor_speed = distractor_speed
        self.ob_type = ob_type
        self.random = np.random.RandomState(seed)
        self.distractor_random = np.random.RandomState(seed + 1000)

        # Build grid: 0 = open, -1 = wall, 1..9 = room id
        # 32x32 layout:
        #   Columns x: [1..9], [12..20], [23..30]
        #   Rows    y: [1..9], [12..20], [23..30]
        #   Vertical walls:   x=10,11 and x=21,22
        #   Horizontal walls: y=10,11 and y=21,22
        self.grid = np.zeros((self.gs, self.gs), dtype=np.int32)

        # Border walls
        self.grid[0, :] = -1
        self.grid[self.gs - 1, :] = -1
        self.grid[:, 0] = -1
        self.grid[:, self.gs - 1] = -1

        # Internal vertical walls
        self.grid[10, :] = -1
        self.grid[11, :] = -1
        self.grid[21, :] = -1
        self.grid[22, :] = -1

        # Internal horizontal walls
        self.grid[:, 10] = -1
        self.grid[:, 11] = -1
        self.grid[:, 21] = -1
        self.grid[:, 22] = -1

        # Room assignments
        self.grid[1:10,  1:10]  = 1   # Room 1 (top-left)
        self.grid[12:21, 1:10]  = 2   # Room 2 (top-middle)
        self.grid[23:31, 1:10]  = 3   # Room 3 (top-right)
        self.grid[1:10,  12:21] = 4   # Room 4 (middle-left)
        self.grid[12:21, 12:21] = 5   # Room 5 (middle-middle)
        self.grid[23:31, 12:21] = 6   # Room 6 (middle-right)
        self.grid[1:10,  23:31] = 7   # Room 7 (bottom-left)
        self.grid[12:21, 23:31] = 8   # Room 8 (bottom-middle)
        self.grid[23:31, 23:31] = 9   # Room 9 (bottom-right, goal)

        # Doors (2 cells wide each), assigned to the higher-numbered room
        self.door_cells = set()

        # Through vertical walls at x=10,11 (col0 <-> col1)
        for dy in (4, 5):    # 1 <-> 2
            self.grid[10, dy] = 2; self.grid[11, dy] = 2
            self.door_cells |= {(10, dy), (11, dy)}
        for dy in (15, 16):  # 4 <-> 5
            self.grid[10, dy] = 5; self.grid[11, dy] = 5
            self.door_cells |= {(10, dy), (11, dy)}
        for dy in (26, 27):  # 7 <-> 8
            self.grid[10, dy] = 8; self.grid[11, dy] = 8
            self.door_cells |= {(10, dy), (11, dy)}

        # Through vertical walls at x=21,22 (col1 <-> col2)
        for dy in (4, 5):    # 2 <-> 3
            self.grid[21, dy] = 3; self.grid[22, dy] = 3
            self.door_cells |= {(21, dy), (22, dy)}
        for dy in (15, 16):  # 5 <-> 6
            self.grid[21, dy] = 6; self.grid[22, dy] = 6
            self.door_cells |= {(21, dy), (22, dy)}
        for dy in (26, 27):  # 8 <-> 9
            self.grid[21, dy] = 9; self.grid[22, dy] = 9
            self.door_cells |= {(21, dy), (22, dy)}

        # Through horizontal walls at y=10,11 (row0 <-> row1)
        for dx in (4, 5):    # 1 <-> 4
            self.grid[dx, 10] = 4; self.grid[dx, 11] = 4
            self.door_cells |= {(dx, 10), (dx, 11)}
        for dx in (15, 16):  # 2 <-> 5
            self.grid[dx, 10] = 5; self.grid[dx, 11] = 5
            self.door_cells |= {(dx, 10), (dx, 11)}
        for dx in (26, 27):  # 3 <-> 6
            self.grid[dx, 10] = 6; self.grid[dx, 11] = 6
            self.door_cells |= {(dx, 10), (dx, 11)}

        # Through horizontal walls at y=21,22 (row1 <-> row2)
        for dx in (4, 5):    # 4 <-> 7
            self.grid[dx, 21] = 7; self.grid[dx, 22] = 7
            self.door_cells |= {(dx, 21), (dx, 22)}
        for dx in (15, 16):  # 5 <-> 8
            self.grid[dx, 21] = 8; self.grid[dx, 22] = 8
            self.door_cells |= {(dx, 21), (dx, 22)}
        for dx in (26, 27):  # 6 <-> 9
            self.grid[dx, 21] = 9; self.grid[dx, 22] = 9
            self.door_cells |= {(dx, 21), (dx, 22)}

        # Fixed goal at center of room 9
        self.goal_cell = ROOM_CENTERS[9]  # (26, 26)

        # All open cells (for spawning)
        self.all_open_cells = [
            (x, y) for x in range(self.gs) for y in range(self.gs)
            if self.grid[x, y] > 0
        ]

        # Pre-compute room cell sets (used for distractor path generation each reset)
        self.num_distractors = 9 * self.distractors_per_room
        self.room_cells = {}
        for room_id in range(1, 10):
            cells = [
                (x, y) for x in range(self.gs) for y in range(self.gs)
                if self.grid[x, y] == room_id and (x, y) not in self.door_cells
            ]
            if room_id == 9:
                cells = [c for c in cells if c != self.goal_cell]
            self.room_cells[room_id] = cells

        self.player = None
        self.steps = None
        self.done = None
        self.env_step = None
        self.distractor_paths = []
        self.distractor_step = 0

        print(f'Created Rooms9 env with distractors_per_room={self.distractors_per_room}, '
              f'grid={self.gs}, distractor_speed={self.distractor_speed}, ob_type={self.ob_type}')

    def _precompute_distractor_paths(self, path_length=2000):
        """Compute random walk paths per reset, each distractor confined to its room."""
        self.distractor_paths = []
        moves = [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0),
                 (1, 1), (1, -1), (-1, 1), (-1, -1)]
        for room_id in range(1, 10):
            room_cells = self.room_cells[room_id]
            if not room_cells or self.distractors_per_room == 0:
                continue
            room_set = set(room_cells)
            available = list(room_cells)
            starts = []
            for _ in range(self.distractors_per_room):
                if not available:
                    break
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

    def _distractor_positions(self):
        positions = set()
        for path in self.distractor_paths:
            idx = self.distractor_step % len(path)
            positions.add(path[idx])
        return positions

    def _safe_spawn(self):
        """Pick a random open cell that is not the goal and not currently a distractor."""
        distractor_pos = self._distractor_positions()
        safe = [c for c in self.all_open_cells
                if c != self.goal_cell and c not in distractor_pos]
        if safe:
            return safe[self.random.randint(len(safe))]
        # Fallback: any open cell except goal
        candidates = [c for c in self.all_open_cells if c != self.goal_cell]
        return candidates[self.random.randint(len(candidates))]

    @property
    def act_space(self):
        return {
            'action': embodied.Space(np.int32, (), 0, 4),
            'reset': embodied.Space(bool),
        }

    @property
    def obs_space(self):
        base = {
            'reward': embodied.Space(np.float32),
            'is_first': embodied.Space(bool),
            'is_last': embodied.Space(bool),
            'is_terminal': embodied.Space(bool),
        }
        if self.ob_type == 'pixels':
            base['image'] = embodied.Space(np.uint8, (64, 64, 3))
        else:
            obs_dim = 2 + 2 * self.num_distractors
            base['state'] = embodied.Space(np.float32, (obs_dim,))
        return base

    def step(self, action):
        if self.done or action['reset']:
            self.steps = 0
            self.done = False
            self.env_step = 0
            self._precompute_distractor_paths()
            self.player = self._safe_spawn()
            return self._obs(reward=0.0, is_first=True)

        # 1. Advance distractors every distractor_speed steps
        self.env_step += 1
        if self.env_step % self.distractor_speed == 0:
            self.distractor_step += 1
        distractor_pos = self._distractor_positions()

        # 2. Apply discrete move; blocked by walls and distractors
        move_x, move_y = ACTION_MOVES[int(action['action'])]
        x = int(np.clip(self.player[0] + move_x, 0, self.gs - 1))
        y = int(np.clip(self.player[1] + move_y, 0, self.gs - 1))
        tile = self.grid[x, y]
        if tile != -1 and (x, y) not in distractor_pos:
            self.player = (x, y)

        # 3. Check if agent reached the goal
        success = (self.player == self.goal_cell)
        reward = 1.0 if success else 0.0

        self.steps += 1
        self.done = success or (self.steps >= self.length)
        return self._obs(reward=reward, is_last=self.done, is_terminal=success)

    def _render_at(self, player_pos, distractor_step):
        """Render a 64x64 RGB image with player at player_pos and distractors at given step."""
        grid_img = np.zeros((self.gs, self.gs, 3), np.uint8)
        white = np.array([255, 255, 255])

        for x in range(self.gs):
            for y in range(self.gs):
                cell = self.grid[x, y]
                if cell == -1:
                    grid_img[x, y] = (192, 192, 192)
                elif cell > 0:
                    color = np.array(ROOM_COLORS[cell])
                    grid_img[x, y] = (10 * color + 90 * white) // 100

        # Goal cell (always visible, green)
        grid_img[self.goal_cell] = GOAL_COLOR

        # Distractors (orange)
        for path in self.distractor_paths:
            idx = distractor_step % len(path)
            pos = path[idx]
            if pos != player_pos:
                grid_img[pos] = self.DISTRACTOR_COLOR

        # Player (black)
        grid_img[player_pos] = (0, 0, 0)

        image = np.repeat(np.repeat(grid_img, self.repeat, 0), self.repeat, 1)
        return image.transpose((1, 0, 2))

    def render(self):
        return self._render_at(self.player, self.distractor_step)

    def _get_state_obs(self, player_pos, distractor_step):
        norm = float(self.gs - 1)  # = 31.0
        state = [player_pos[0] / norm, player_pos[1] / norm]
        for path in self.distractor_paths:
            idx = distractor_step % len(path)
            pos = path[idx]
            state.extend([pos[0] / norm, pos[1] / norm])
        return np.array(state, dtype=np.float32)

    def _obs(self, reward, is_first=False, is_last=False, is_terminal=False):
        obs = dict(
            reward=np.float32(reward),
            is_first=is_first,
            is_last=is_last,
            is_terminal=is_terminal,
        )
        if self.ob_type == 'pixels':
            obs['image'] = self.render()
        else:
            obs['state'] = self._get_state_obs(self.player, self.distractor_step)
        return obs
