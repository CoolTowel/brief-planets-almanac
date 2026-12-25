"""Moonlight shading boundaries and preservation of the existing solar layer."""
import unittest

import numpy as np

from almanac.background import (
    MOONLIGHT_MAX_STRENGTH, MOON_VERTICAL_SAMPLES_PER_DAY,
    _interpolate_display_rows, getbackground, moonlight_strength,
)


class MoonlightBackgroundTests(unittest.TestCase):
    def test_phase_and_horizon_endpoints(self):
        strength = moonlight_strength(
            np.full(6, -25.0), np.array([-10, 0, 6.25, 12.5, 25, 60]), np.ones(6),
        )
        np.testing.assert_allclose(
            strength / MOONLIGHT_MAX_STRENGTH, [0, 0, 0.103515625, 0.5, 1, 1],
        )
        phases = moonlight_strength(np.full(3, -25), np.full(3, 40), [0, 0.5, 1])
        np.testing.assert_allclose(phases / MOONLIGHT_MAX_STRENGTH, [0, 0.25, 1])

    def test_twilight_suppression_is_monotonic_and_bounded(self):
        sun = np.linspace(-25, 5, 301)
        strength = moonlight_strength(sun, np.full(sun.shape, 40), np.ones(sun.shape))
        self.assertTrue(np.all(np.diff(strength) <= 0))
        self.assertTrue(np.all(strength[sun <= -18] == MOONLIGHT_MAX_STRENGTH))
        self.assertTrue(np.all(strength[sun >= -6] == 0))

    def test_absent_moon_preserves_solar_background_bit_for_bit(self):
        sun = np.tile(np.linspace(-30, 10, 1440), (2, 1))
        original = getbackground(sun)
        for altitude, fraction in ((40, 0), (-1, 1)):
            with self.subTest(altitude=altitude, fraction=fraction):
                actual = getbackground(
                    sun, moon_alts=np.full_like(sun, altitude),
                    illuminated_fraction=np.full_like(sun, fraction),
                )
                np.testing.assert_array_equal(actual, original)

    def test_same_blue_hue_adds_light_without_dimming_any_channel(self):
        sun = np.full((2, 1440), -25.0)
        original = getbackground(sun)
        moon = getbackground(sun, moon_alts=np.full_like(sun, 40),
                             illuminated_fraction=np.ones_like(sun))
        self.assertEqual(moon.shape, (2 * MOON_VERTICAL_SAMPLES_PER_DAY, 1440, 3))
        self.assertTrue(np.all(moon[..., 0] == 0))
        self.assertTrue(np.all(moon[..., 1:] > original[0, 0, 1:]))
        self.assertTrue(np.all(np.isfinite(moon)))
        self.assertTrue(np.all((moon >= 0) & (moon <= 1)))

    def test_invalid_inputs_are_rejected(self):
        for moon, fraction in (([20], [1, 1]), ([20], [1.1]), ([np.nan], [1])):
            with self.subTest(moon=moon, fraction=fraction):
                with self.assertRaises(ValueError):
                    moonlight_strength([-20], moon, fraction)
        with self.assertRaisesRegex(ValueError, "together"):
            getbackground(np.full((2, 1440), -20), moon_alts=np.zeros((2, 1440)))

    def test_display_interpolation_preserves_daily_centres_and_bounds(self):
        daily = np.array([[0, 1], [0, 0.4], [1, 0], [0.5, 0]])
        samples = MOON_VERTICAL_SAMPLES_PER_DAY
        display = _interpolate_display_rows(daily, len(daily) * samples)
        np.testing.assert_allclose(display[samples // 2::samples], daily, atol=1e-14)
        self.assertTrue(np.all((display >= 0) & (display <= 1)))
        # Two zero knots stay zero between them, without a blurred lunar halo.
        self.assertTrue(np.all(display[samples // 2:samples + samples // 2 + 1, 0] == 0))
        np.testing.assert_array_equal(display[0], daily[0])
        np.testing.assert_array_equal(display[-1], daily[-1])

    def test_one_day_display_input_is_constant_without_boundary_wrap(self):
        daily = np.array([[0.2, 0.8]])
        display = _interpolate_display_rows(daily, 17)
        np.testing.assert_array_equal(display, np.broadcast_to(daily, (17, 2)))

    def test_reconstructed_background_keeps_original_night_centres_and_horizon(self):
        from almanac.background import srgb_gamma, twilight_color

        sun = np.full((4, 1440), -25.0)
        moon = np.broadcast_to(np.array([-20, -1, 10, 40])[:, None], sun.shape)
        fraction = np.ones_like(sun)
        image = getbackground(sun, moon_alts=moon, illuminated_fraction=fraction)
        samples = MOON_VERTICAL_SAMPLES_PER_DAY
        weight = moonlight_strength(sun[:, 0], moon[:, 0], fraction[:, 0])
        hue = twilight_color(np.full((1, 1), -12.0))[0, 0]
        expected = np.vectorize(srgb_gamma)(
            np.array([0, 0, 0.01298303]) + weight[:, None] * hue)
        np.testing.assert_allclose(image[samples // 2::samples, 0], expected, atol=1e-13)
        # The interval bracketed by two below-horizon nights remains moon-free.
        np.testing.assert_allclose(image[:samples + samples // 2 + 1, 0],
                                   np.broadcast_to(expected[0], (samples + samples // 2 + 1, 3)),
                                   atol=1e-13)

    def test_interpolation_uses_post_gamma_rgb_increment_not_altitude_or_strength(self):
        from almanac.background import srgb_gamma, twilight_color

        sun = np.full((2, 1440), -25.0)
        moon = np.broadcast_to(np.array([-5, 40])[:, None], sun.shape)
        image = getbackground(sun, moon_alts=moon, illuminated_fraction=np.ones_like(sun))
        hue = twilight_color(np.full((1, 1), -12.0))[0, 0]
        base = np.array([0, 0, 0.01298303])
        dark = np.vectorize(srgb_gamma)(base)
        bright = np.vectorize(srgb_gamma)(base + MOONLIGHT_MAX_STRENGTH * hue)
        # Two source knots make PCHIP linear. The displayed color must blend
        # their already-encoded RGB values, including the zero-light knot.
        index = MOON_VERTICAL_SAMPLES_PER_DAY
        fraction = (index + 0.5) / MOON_VERTICAL_SAMPLES_PER_DAY - 0.5
        np.testing.assert_allclose(image[index, 0], dark + fraction * (bright - dark),
                                   atol=1e-13, rtol=0)


if __name__ == "__main__":
    unittest.main()
