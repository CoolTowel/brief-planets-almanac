"""Time-grid contracts for the additional lunar display sampler."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from almanac import moonlight
from almanac.topo import TopoContext


class MoonlightInputTests(unittest.TestCase):
    def test_leap_year_fractional_offset_grid_and_last_minute(self):
        topo = TopoContext(2028, 345, -30, 40)
        times = []

        def equator(body, instant, observer, ofdate, aberration):
            times.append(instant.ut)
            self.assertEqual((observer.latitude, observer.longitude, observer.height),
                             (-30, 86.25, 40))
            return SimpleNamespace(ra=0, dec=0)

        def horizon(instant, observer, ra, dec, refraction):
            self.assertEqual(refraction, moonlight.astronomy.Refraction.Airless)
            elapsed_days = instant.ut - topo.origin_utc.ut
            return SimpleNamespace(altitude=-20 + elapsed_days / 10)

        def illumination(body, instant):
            return SimpleNamespace(phase_fraction=0.5)

        # Sparse mocked linear inputs make any date/reset/interpolation error
        # visible independently of an astronomical reference implementation.
        with patch.object(moonlight, "MOON_SAMPLE_MINUTES", 1440), \
                patch.object(moonlight.astronomy, "Equator", side_effect=equator), \
                patch.object(moonlight.astronomy, "Horizon", side_effect=horizon), \
                patch.object(moonlight.astronomy, "Illumination", side_effect=illumination):
            altitude, fraction = moonlight.compute_moonlight_inputs(topo)
        self.assertEqual(altitude.shape, (366, 1440))
        self.assertEqual(fraction.shape, altitude.shape)
        expected = -20 + np.arange(366 * 1440).reshape(366, 1440) / 14400
        np.testing.assert_allclose(altitude, expected, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(fraction, np.full_like(fraction, 0.5))
        self.assertEqual(times[0], topo.time_at_minute(0).ut)
        self.assertEqual(times[-1], topo.time_at_minute(366 * 1440 - 1).ut)


if __name__ == "__main__":
    unittest.main()
