"""T3-09: listening files put silence between the parts, not at the ends."""

import numpy as np

from task3_uvr.listen_degraded import GAP_SECONDS, SR
from task3_uvr.small_nn_gui import with_gaps


def test_with_gaps_joins_parts_with_silence():
    a, b = np.ones((2, 10), np.float32), np.full((2, 20), 0.5, np.float32)
    joined = with_gaps([a, b])
    gap = int(GAP_SECONDS * SR)
    assert joined.shape == (2, 30 + gap)
    np.testing.assert_array_equal(joined[:, :10], a)
    assert not joined[:, 10 : 10 + gap].any()
    np.testing.assert_array_equal(joined[:, 10 + gap :], b)
