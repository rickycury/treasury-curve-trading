from datetime import date

import pytest

import fed


def test_guide_example():
    r = fed.post_meeting_rate(4.08, 4.00, 31, 20)
    assert r == pytest.approx(4.2255, abs=1e-4)
    assert (r - 4.00) / 0.25 == pytest.approx(0.90, abs=0.01)


def test_path_recovers_known_rates():
    mt = [date(2027, 1, 27), date(2027, 3, 17), date(2027, 4, 28)]
    r0, r1, r2, r3 = 4.0, 4.25, 4.5, 4.4
    avg = {(2027, 1): (27 * r0 + 4 * r1) / 31, (2027, 2): r1, (2027, 3): (17 * r1 + 14 * r2) / 31,
           (2027, 4): (28 * r2 + 2 * r3) / 30, (2027, 5): r3}
    path, err = fed.implied_path(avg, r0, mt)
    assert path == pytest.approx([r1, r2, r3], abs=1e-9) and abs(err).max() < 1e-9
