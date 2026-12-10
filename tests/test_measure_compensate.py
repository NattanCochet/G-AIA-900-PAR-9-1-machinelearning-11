"""T3-12: the compensate factor's closed-form SDR and its choice."""

import numpy as np
import pytest

from task3_uvr.measure_compensate import ClipSums, best_mean_sdr_scale, pooled_scale
from task3_uvr.sdr import sdr


def clip(rng, scale, quantise=False):
    """A clip whose model output y is s / scale plus a little noise."""
    s = rng.normal(size=(2, 4000))
    v = rng.normal(size=(2, 4000))
    mix = s + v
    if quantise:  # degraded copies: mixture != s + v by up to 1 LSB
        mix = mix + rng.choice([-1, 0, 1], size=mix.shape) / 32768
    y = s / scale + 0.01 * rng.normal(size=s.shape)
    return y, s, v, mix


@pytest.mark.parametrize("quantise", [False, True])
def test_closed_form_matches_sdr_on_the_waveforms(quantise):
    y, s, v, mix = clip(np.random.default_rng(0), 1.05, quantise)
    sums = ClipSums.of(y, s, v, mix)
    for c in (0.9, 1.0, 1.022, 1.1):
        assert sums.sdr(c, "primary") == pytest.approx(sdr(s, c * y), abs=1e-9)
        assert sums.sdr(c, "secondary") == pytest.approx(sdr(v, mix - c * y), abs=1e-9)


def test_finds_the_scale_the_output_lost():
    rng = np.random.default_rng(1)
    clips = [ClipSums.of(*clip(rng, 1.05)) for _ in range(5)]
    assert best_mean_sdr_scale(clips) == pytest.approx(1.05, abs=0.002)
    assert pooled_scale(clips) == pytest.approx(1.05, abs=0.002)
    assert all(c.best == pytest.approx(1.05, abs=0.005) for c in clips)


def test_pooled_scale_follows_the_loudest_clip():
    rng = np.random.default_rng(2)
    quiet = ClipSums.of(*(a * 0.01 for a in clip(rng, 1.0)))
    loud = ClipSums.of(*(a * 10 for a in clip(rng, 0.7)))
    assert pooled_scale([quiet, loud]) == pytest.approx(0.7, abs=0.01)
