"""Online correction of the interface forecast with the community meter.

After every slot the coordinator knows how much the members really used. The
(actual - forecast) residual of the *uncorrected* interface forecast is smoothed
into one offset that is added to the next forecast and fades over the window:

    e <- (1 - gain) e + gain (metered - forecast),    offset_k = e * decay**(k+1).

The offset does not depend on the surcharge, so own- and cross-price effects (and
with them the floor's gross-substitutes argument) are untouched. A per-class
correction with the same gain and decay adds up to exactly this community offset.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Predict = Callable[[np.ndarray], np.ndarray]


class ResidualFeedback:
    """``gain = 0`` switches the correction off."""

    def __init__(self, gain: float = 0.0, decay: float = 1.0):
        if not 0.0 <= gain <= 1.0 or not 0.0 <= decay <= 1.0:
            raise ValueError("gain and decay must be in [0, 1]")
        self.gain, self.decay = float(gain), float(decay)
        self.error = 0.0

    def correct(self, predict: Predict) -> Predict:
        """The forecast plus the current offset."""
        if self.gain == 0.0:
            return predict
        error, decay = self.error, self.decay

        def corrected(U: np.ndarray) -> np.ndarray:
            power = predict(U)
            return power + error * decay ** np.arange(1, power.shape[-1] + 1)

        return corrected

    def update(self, metered_kw: float, forecast_kw: float) -> None:
        """``forecast_kw``: the uncorrected forecast of the slot just executed, at the posted surcharges."""
        self.error += self.gain * (float(metered_kw) - float(forecast_kw) - self.error)
