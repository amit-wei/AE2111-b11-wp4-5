"""Internal wing box layout. One WingBoxDesign object describes one design option."""

from dataclasses import dataclass

import numpy as np

import geometry as geo


@dataclass(frozen=True)
class WingBoxDesign:
    # (root, tip) pairs, varying linearly along the span
    t_front: tuple  # front spar thickness (m)
    t_rear: tuple  # rear spar thickness (m)
    t_top: tuple  # top skin thickness (m)
    t_bot: tuple  # bottom skin thickness (m)
    a_stringer: tuple  # area of one stringer (m^2)

    # stringer count per skin: n_top[i] applies from y = n_y[i] outboard
    n_y: tuple  # spanwise positions (m), starting at 0
    n_top: tuple
    n_bot: tuple

    x_front: float = geo.sp_front_pos  # front spar position as x/c
    x_rear: float = geo.sp_rear_pos  # rear spar position as x/c

    def along_span(self, root_tip, y):
        return float(np.interp(y, (0, geo.b / 2), root_tip))

    def stringer_counts(self, y):
        i = max(np.searchsorted(self.n_y, y, side="right") - 1, 0)
        return self.n_top[i], self.n_bot[i]


# PLACEHOLDER sizing, to be replaced by the WP4.3 design options
BASELINE = WingBoxDesign(
    t_front=(0.006, 0.004),
    t_rear=(0.005, 0.003),
    t_top=(0.008, 0.003),
    t_bot=(0.006, 0.0025),
    a_stringer=(400e-6, 150e-6),
    n_y=(0, 4, 8),
    n_top=(16, 12, 8),
    n_bot=(16, 12, 8),
)
