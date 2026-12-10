import numpy as np


class VideoDistractor:
    """
    Wraps any embodied env and blends a looping video into obs['image']
    as a background layer.

    If the wrapped env has a `background_mask()` method (DMC does, via
    MuJoCo segmentation), the video is blended only into those pixels (the
    skybox), so the agent, floor and scenery are always in front of it.
    Otherwise the video is blended over the whole image.

    obs_final = env_alpha * env_image + (1 - env_alpha) * video_frame

    Args:
        env:        any embodied env
        video_path: path to an .mp4 file
        env_alpha:  how much of the original env image to keep (0-1).
                    0.8 = env is 80% visible, video 20% in background.
                    Higher = less visible video.
    """

    def __init__(self, env, video_path, env_alpha=0.8):
        self._env = env
        self._env_alpha = env_alpha
        self._video_idx = 0
        self._size = env.obs_space['image'].shape[:2]  # (H, W)
        self._video_frames = self._load_video(video_path)
        print(f'[VideoDistractor] Loaded {len(self._video_frames)} frames, '
              f'env_alpha={env_alpha}')

    def __len__(self):
        return len(self._env)

    def __bool__(self):
        return bool(self._env)

    def __getattr__(self, name):
        return getattr(self._env, name)

    @property
    def obs_space(self):
        return self._env.obs_space

    @property
    def act_space(self):
        return self._env.act_space

    def _load_video(self, path, max_frames=500):
        import cv2
        print(f'[VideoDistractor] Opening {path} ...')
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise IOError(f'Could not open video: {path}')
        H, W = self._size
        frames = []
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame.shape[:2] != (H, W):
                frame = cv2.resize(frame, (W, H),
                                   interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
        cap.release()
        if not frames:
            raise IOError(f'No frames read from {path}')
        return np.array(frames, dtype=np.uint8)

    def _blend(self, env_img, video_frame):
        """Alpha-composite env image over video frame."""
        a = self._env_alpha
        blended = (a * env_img.astype(np.float32)
                   + (1 - a) * video_frame.astype(np.float32)
                   ).clip(0, 255).astype(np.uint8)
        if hasattr(self._env, 'background_mask'):
            mask = self._env.background_mask()
            out = env_img.copy()
            out[mask] = blended[mask]
            return out
        return blended

    def step(self, action):
        obs = self._env.step(action)
        frame = self._video_frames[self._video_idx]
        self._video_idx = (self._video_idx + 1) % len(self._video_frames)
        obs['image'] = self._blend(obs['image'], frame)
        return obs


class VideoPoolDistractor(VideoDistractor):
    """
    VideoDistractor with a less predictable background, closer to the
    natural-video setting of DBC (Zhang et al. 2021).

    VideoDistractor loops the first <=500 frames of one clip, which with
    501-frame episodes replays almost the same video every episode, and all
    parallel envs of a run show the same frames in lockstep. Instead, this
    builds a pool of `total_frames` frames from random segments (<=
    `segment_frames` long) of shuffled clips, using the env's own seed so each
    parallel env gets a different pool, and starts every episode at a random
    frame of the pool.

    Args:
        env:            any embodied env
        video_dir:      folder of .mp4 clips to sample from
        env_alpha:      as in VideoDistractor (0 = video fully replaces bg)
        seed:           seed for clip order, segments and episode offsets
        total_frames:   frames in the pool
        segment_frames: max contiguous frames taken from one clip
    """

    def __init__(self, env, video_dir, env_alpha=0.0, seed=None,
                 total_frames=1000, segment_frames=250):
        import glob
        import os
        self._env = env
        self._env_alpha = env_alpha
        self._size = env.obs_space['image'].shape[:2]  # (H, W)
        self._random = np.random.RandomState(seed)
        files = sorted(glob.glob(os.path.join(video_dir, '*.mp4')))
        if not files:
            raise FileNotFoundError(f'No .mp4 files in {video_dir}')
        self._video_frames = self._load_pool(files, total_frames, segment_frames)
        self._video_idx = 0
        print(f'[VideoPoolDistractor] Pool of {len(self._video_frames)} frames '
              f'from {len(files)} clips, env_alpha={env_alpha}')

    def _load_pool(self, files, total_frames, segment_frames):
        import cv2
        H, W = self._size
        frames = []
        order = []
        pass_start = None
        while len(frames) < total_frames:
            if not order:
                if pass_start is not None and len(frames) == pass_start:
                    raise IOError(f'No frames could be read from {files}')
                pass_start = len(frames)
                order = list(self._random.permutation(files))
            cap = cv2.VideoCapture(order.pop())
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            start = self._random.randint(max(1, count - segment_frames + 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            for _ in range(min(segment_frames, total_frames - len(frames))):
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(cv2.resize(
                    frame, (W, H), interpolation=cv2.INTER_LINEAR))
            cap.release()
        return np.array(frames, dtype=np.uint8)

    def step(self, action):
        obs = self._env.step(action)
        if obs['is_first']:
            self._video_idx = self._random.randint(len(self._video_frames))
        frame = self._video_frames[self._video_idx]
        self._video_idx = (self._video_idx + 1) % len(self._video_frames)
        obs['image'] = self._blend(obs['image'], frame)
        return obs


class ColorDistractor:
    """
    Wraps any embodied env and fills the background with a solid colour that
    drifts over time: every `period` steps a new random target colour is drawn
    and the colour blends linearly toward it (DBC's 'color' background, made to
    change within episodes). Fully exogenous: depends only on the step count
    and the seeded colour sequence.

    Background pixels are the env's `background_mask()` if it has one (DMC: the
    skybox, so agent, floor and scenery stay in front), else pure white pixels
    (pinpad: pads, walls, player and memory strip stay on top).

    Args:
        env:       any embodied env
        seed:      seed for the colour sequence
        env_alpha: fraction of the env image kept (0 = solid colour)
        period:    steps between colour targets (smaller = faster changes)
    """

    def __init__(self, env, seed=None, env_alpha=0.0, period=50):
        self._env = env
        self._env_alpha = float(env_alpha)
        self._period = int(period)
        self._random = np.random.RandomState(seed)
        self._color = None
        self._prev = self._next = None
        self._t = 0

    def __len__(self):
        return len(self._env)

    def __bool__(self):
        return bool(self._env)

    def __getattr__(self, name):
        return getattr(self._env, name)

    @property
    def obs_space(self):
        return self._env.obs_space

    @property
    def act_space(self):
        return self._env.act_space

    def step(self, action):
        obs = self._env.step(action)
        if obs['is_first'] or self._next is None:
            self._prev = self._random.randint(0, 256, size=3).astype(np.float32)
            self._next = self._random.randint(0, 256, size=3).astype(np.float32)
            self._t = 0
        elif self._t % self._period == 0:
            self._prev = self._next
            self._next = self._random.randint(0, 256, size=3).astype(np.float32)
        frac = (self._t % self._period) / self._period
        self._color = (1 - frac) * self._prev + frac * self._next
        self._t += 1
        img = obs['image']
        if hasattr(self._env, 'background_mask'):
            mask = self._env.background_mask()
        else:
            mask = (img == 255).all(-1)
        a = self._env_alpha
        blended = (a * img.astype(np.float32) + (1 - a) * self._color
                   ).clip(0, 255).astype(np.uint8)
        out = img.copy()
        out[mask] = blended[mask]
        obs['image'] = out
        return obs


class SaturationDistractor:
    """
    Wraps any embodied env and oscillates the saturation of obs['image']
    between sat_low and sat_high on a sine wave of the given period.
    Fully exogenous — depends only on step count, not on actions or reward.

    Args:
        env:      any embodied env
        sat_low:  minimum saturation scale (0 = grayscale)
        sat_high: maximum saturation scale (1 = unchanged, >1 = oversaturated)
        period:   steps per full oscillation cycle
    """

    def __init__(self, env, sat_low=0.3, sat_high=1.0, period=30):
        self._env = env
        self._sat_low = sat_low
        self._sat_high = sat_high
        self._period = period
        self._step_count = 0

    def __len__(self):
        return len(self._env)

    def __bool__(self):
        return bool(self._env)

    def __getattr__(self, name):
        return getattr(self._env, name)

    @property
    def obs_space(self):
        return self._env.obs_space

    @property
    def act_space(self):
        return self._env.act_space

    def step(self, action):
        import cv2
        obs = self._env.step(action)
        phase = (2 * np.pi * self._step_count) / self._period
        t = (np.sin(phase) + 1.0) / 2.0
        scale = self._sat_low + t * (self._sat_high - self._sat_low)
        self._step_count += 1
        img = obs['image']
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * scale, 0, 255)
        obs['image'] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return obs

class DiamondsDistractor:
    """
    Wraps any embodied env and draws moving colored diamonds on top of
    obs['image']. Ports the pinpad-diamonds distractor to arbitrary envs.
    Fully exogenous: every diamond moves with a fixed velocity (wrapping at
    the image border); positions, velocities and colors are resampled at
    the start of each episode and never depend on actions or reward.

    If the wrapped env has a `foreground_mask()` method (DMC does, via
    MuJoCo segmentation), diamonds are only drawn on background pixels so the
    agent always stays visible, like pinpad-diamonds redrawing the player.
    Otherwise diamonds are drawn over everything.

    Args:
        env:          any embodied env
        num_diamonds: number of diamonds
        half:         diamond half-width (|dx| + |dy| <= half) in pixels at
                      64x64 (scaled with size)
        speed:        pixels moved per step at 64x64 (scaled with size)
        seed:         seed for the distractor's own random state
        env_alpha:    fade, same convention as VideoDistractor: fraction of
                      the env image kept under a diamond (0 = opaque)
    """

    COLORS = np.array([
        (255, 140,   0),   # orange
        (210, 105,  30),   # brown
        ( 75,   0, 130),   # indigo
        (255,  99,  71),   # coral
        (  0, 180,  90),   # spring green
        (180,   0, 180),   # deep magenta-rose
        (255, 215,   0),   # gold
        ( 30, 144, 255),   # dodger blue
        (160,  82,  45),   # sienna
        (220,  20,  60),   # crimson
    ], dtype=np.uint8)

    VELOCITIES = np.array([
        ( 1,  0), (-1,  0), ( 0,  1), ( 0, -1),
        ( 1,  1), (-1,  1), ( 1, -1), (-1, -1),
        ( 1,  0), ( 0,  1),
    ], dtype=np.int32)

    def __init__(self, env, num_diamonds=7, half=3, speed=4, seed=None,
                 env_alpha=0.0):
        self._env = env
        self._env_alpha = float(env_alpha)
        self._size = env.obs_space['image'].shape[:2]  # (H, W)
        scale = self._size[0] / 64
        self._num = num_diamonds
        self._half = max(1, int(round(half * scale)))
        self._speed = max(1, int(round(speed * scale)))
        h = self._half
        dy, dx = np.mgrid[-h:h + 1, -h:h + 1]
        self._stencil = (np.abs(dx) + np.abs(dy)) <= h  # diamond shape
        self._random = np.random.RandomState(seed)
        self._pos = None
        self._vel = None
        self._colors = None

    def __len__(self):
        return len(self._env)

    def __bool__(self):
        return bool(self._env)

    def __getattr__(self, name):
        return getattr(self._env, name)

    @property
    def obs_space(self):
        return self._env.obs_space

    @property
    def act_space(self):
        return self._env.act_space

    def _reset_diamonds(self):
        H, W = self._size
        n = self._num
        self._pos = self._random.uniform(
            0, 1, size=(n, 2)) * np.array([W, H])
        self._vel = self.VELOCITIES[self._pick(len(self.VELOCITIES))] * self._speed
        self._colors = self.COLORS[self._pick(len(self.COLORS))]

    def _pick(self, k):
        """Distinct indices when possible, like pinpad-diamonds."""
        if self._num <= k:
            return self._random.permutation(k)[:self._num]
        return self._random.randint(k, size=self._num)

    def _draw(self, image):
        H, W = self._size
        h = self._half
        canvas = image.copy()
        for (cx, cy), color in zip(self._pos.astype(np.int32), self._colors):
            y0, y1 = max(0, cy - h), min(H, cy + h + 1)
            x0, x1 = max(0, cx - h), min(W, cx + h + 1)
            if y0 >= y1 or x0 >= x1:
                continue
            stencil = self._stencil[y0 - (cy - h):y1 - (cy - h),
                                    x0 - (cx - h):x1 - (cx - h)]
            canvas[y0:y1, x0:x1][stencil] = color
        if self._env_alpha > 0:
            a = self._env_alpha
            canvas = (a * image.astype(np.float32)
                      + (1 - a) * canvas.astype(np.float32)).astype(np.uint8)
        if hasattr(self._env, 'foreground_mask'):
            mask = self._env.foreground_mask()
            canvas[mask] = image[mask]
        return canvas

    def step(self, action):
        obs = self._env.step(action)
        if obs['is_first'] or self._pos is None:
            self._reset_diamonds()
        else:
            H, W = self._size
            self._pos = (self._pos + self._vel) % np.array([W, H])
        obs['image'] = self._draw(obs['image'])
        return obs
