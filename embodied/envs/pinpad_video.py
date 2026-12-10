import os
import numpy as np
from . import pinpad


class PinPad(pinpad.PinPad):

    def __init__(
        self,
        task='three',
        length=300,
        noise=True,
        video_path=None,
        fade_alpha=0.65,
        **kwargs,
    ):
        """
        Args:
            task:       layout variant ('three', 'four', etc.)
            length:     episode length in steps
            noise:      whether to apply video background
            video_path: absolute path to a single .mp4 file, selected in the
                        main process before workers are spawned
            fade_alpha: blend factor toward white (0=full video, 1=white)
        """
        super().__init__(task=task, length=length, **kwargs)
        self._noise = noise
        self._fade_alpha = fade_alpha
        self._size = (64, 64)
        self._video_frames = None
        self._video_idx = 0

        if self._noise:
            if video_path is None:
                raise ValueError("video_path must be provided")
            self._video_frames = self._load_video(video_path)

    def _load_video(self, path, max_frames=500):
        """Load up to max_frames from an mp4 into a uint8 array (T, H, W, 3)."""
        import cv2
        print(f"[PinPadVideo] Opening {path} ...")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise IOError(f"Could not open video: {path}")
        frames = []
        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]
            if (h, w) != self._size:
                frame = cv2.resize(frame, (self._size[1], self._size[0]),
                                   interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
        cap.release()
        if not frames:
            raise IOError(f"No frames read from video: {path}")
        print(f"[PinPadVideo] Loaded {len(frames)} frames from {path}")
        return np.array(frames, dtype=np.uint8)

    def step(self, action):
        obs = super().step(action)

        if self._noise and self._video_frames is not None:
            orig_img = obs['image']  # (H, W, 3) uint8

            bg_frame = self._video_frames[self._video_idx]
            self._video_idx = (self._video_idx + 1) % len(self._video_frames)

            # Identify pure white background pixels only.
            # The light-green (223,255,223) countdown flash is intentional
            # game feedback and should NOT be replaced by video.
            is_bg = (orig_img == 255).all(axis=-1)

            # Fade video toward white
            faded_bg = (
                bg_frame.astype(np.float32) * (1.0 - self._fade_alpha)
                + 255.0 * self._fade_alpha
            ).astype(np.uint8)

            # Composite: replace white background pixels with faded video
            combined = orig_img.copy()
            combined[is_bg] = faded_bg[is_bg]
            obs['image'] = combined

        return obs