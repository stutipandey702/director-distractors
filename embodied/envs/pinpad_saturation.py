import numpy as np
from . import pinpad


class PinPad(pinpad.PinPad):
    """
    PinPad with exogenous saturation/value oscillation applied to the entire
    observation every step. The oscillation is a sine wave between two
    saturation scale factors, fully deterministic given the step count —
    independent of agent actions and reward.

    Saturation scaling works in HSV space:
      - scale > 1.0 → more vivid colors
      - scale < 1.0 → more washed out / desaturated
      - scale = 0.0 → grayscale

    Args:
      sat_low:   lower saturation scale (e.g. 0.3 = very washed out)
      sat_high:  upper saturation scale (e.g. 1.0 = full saturation)
      period:    number of steps for one full oscillation cycle
    """

    def __init__(
        self,
        task='three',
        length=10000,
        noise=True,
        sat_low=0.3,
        sat_high=1.0,
        period=30,
        **kwargs,
    ):
        super().__init__(task=task, length=length, **kwargs)
        self._noise = noise
        self._sat_low = sat_low
        self._sat_high = sat_high
        self._period = period
        self._osc_step = 0

    def _apply_saturation(self, image, scale):
        """
        Scale the saturation of an RGB image by `scale`.
        Converts to HSV, multiplies S channel, converts back.
        Works entirely in float32 to avoid uint8 overflow.
        """
        import cv2
        # cv2 HSV: H in [0,179], S in [0,255], V in [0,255]
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * scale, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def step(self, action):
        obs = super().step(action)

        if self._noise:
            # Sine oscillation between sat_low and sat_high
            # phase in [0, 2π] over `period` steps
            phase = (2 * np.pi * self._osc_step) / self._period
            t = (np.sin(phase) + 1.0) / 2.0   # t in [0, 1]
            scale = self._sat_low + t * (self._sat_high - self._sat_low)
            self._osc_step += 1

            obs['image'] = self._apply_saturation(obs['image'], scale)

        return obs