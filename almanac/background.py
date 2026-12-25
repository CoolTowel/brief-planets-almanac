"""Background colors from explicitly supplied altitude arrays.

The original coloring and gamma expressions are intentionally retained.
"""
import numpy as np


MOONLIGHT_MAX_STRENGTH = 0.60
MOON_PHASE_EXPONENT = 2.0
MOON_FADE_ALTITUDE_DEGREES = 25.0
MOON_VERTICAL_SAMPLES_PER_DAY = 17


def _smoothstep(value):
    value = np.clip(value, 0.0, 1.0)
    return value * value * (3 - 2 * value)


def _smootherstep(value):
    """Quintic display fade with zero first/second derivatives at both ends."""
    value = np.clip(value, 0.0, 1.0)
    return value**3 * (10 - 15 * value + 6 * value**2)


def _interpolate_display_rows(values, height):
    """Interpolate pixel-centred date rows for shading only, without overshoot.

    The original daily samples remain knots of the interpolant. Endpoint
    values are extended to the image edge; December never wraps to January.
    This is image reconstruction, not a new astronomical time sampling scheme.
    """
    from scipy.interpolate import PchipInterpolator

    days = values.shape[0]
    rows = np.clip((np.arange(height) + 0.5) * days / height - 0.5, 0, days - 1)
    if days == 1:
        return np.broadcast_to(values, (height, *values.shape[1:])).copy()
    return PchipInterpolator(np.arange(days), values, axis=0)(rows)


def moonlight_strength(sun_alts, moon_alts, illuminated_fraction):
    """Return a dimensionless display weight, not physical sky brightness.

    Inputs must share a shape and contain finite values. Altitudes are airless
    degrees; the illuminated fraction is in [0, 1]. Moonlight uses a quintic
    fade below 25 degrees, vanishing at/below the geometric centre's horizon.
    Twilight suppresses its display smoothly between solar altitudes -18 and -6 degrees.
    Invalid shapes, fractions or non-finite inputs raise ValueError.
    """
    sun, moon, fraction = (np.asarray(value, dtype=float) for value in
                           (sun_alts, moon_alts, illuminated_fraction))
    if sun.shape != moon.shape or sun.shape != fraction.shape:
        raise ValueError("Moonlight inputs must have matching shapes")
    if not all(np.isfinite(value).all() for value in (sun, moon, fraction)):
        raise ValueError("Moonlight inputs must contain only finite values")
    if np.any((fraction < 0) | (fraction > 1)):
        raise ValueError("Moon illuminated fraction must be in [0, 1]")
    altitude_weight = _smootherstep(moon / MOON_FADE_ALTITUDE_DEGREES)
    darkness_weight = 1 - _smoothstep((sun + 18) / 12)
    return MOONLIGHT_MAX_STRENGTH * fraction**MOON_PHASE_EXPONENT * altitude_weight * darkness_weight


def srgb_gamma(linear):
    if linear <= 0:  #gamut clip
        srgb = 0.0
    elif linear >= 1:
        srgb = 1.0
    else:
        a = 0.055
        gamma = 2.4

        if linear < 0.00304:
            srgb = 12.92 * linear
        else:
            srgb = (1 + a) * linear**(1 / gamma) - a
        
        srgb = linear**(1 / gamma)

    return srgb


def twilight_color(sun_alt):
    # R = R_func(sun_alt)
    # G = G_func(sun_alt)
    # B = B_func(sun_alt)

    factor = (sun_alt / 18 + 1)**2 *3
    R = factor * 0.0
    G = factor * 0.07227185
    B = factor * 0.22541454
    R[sun_alt <= -18] = 0
    G[sun_alt <= -18] = 0
    B[sun_alt <= -18] = 0
    R[sun_alt >= 0] = 1
    G[sun_alt >= 0] = 1
    B[sun_alt >= 0] = 1

    RGB = np.dstack([R, G, B])
    return RGB


def moon_twilight_color(moon_alt):
    color_adjustment = 0.8
    factor = abs(moon_alt / 18 + 1)
    R_max = 0.81484657 * color_adjustment
    B_max = 0.80695226 * color_adjustment
    G_max = 0.54572446 * color_adjustment

    R_max = 0. * color_adjustment
    B_max = 0.07227185 * color_adjustment
    G_max = 0.22541454 * color_adjustment
    R = factor * R_max
    G = factor * B_max
    B = factor * G_max
    R[moon_alt < -18] = 0
    G[moon_alt < -18] = 0
    B[moon_alt < -18] = 0
    R[moon_alt > 0] = R_max
    G[moon_alt > 0] = B_max
    B[moon_alt > 0] = G_max

    RGB = np.dstack([R, G, B])
    return RGB


def getbackground(sun_alts, *, moon_alts=None, illuminated_fraction=None,
                  y_scale_factor=14):
    """Return RGB background from a (night count, 1440) solar altitude array.

    Altitudes are airless degrees. Optional lunar arrays must have the same
    shape and be provided together; fractions are in [0, 1]. Moonlight uses
    exactly the twilight linear RGB proportions before the existing gamma
    transform. No date, location, or data path is inferred. Invalid inputs
    raise ValueError. Omitting lunar inputs preserves the original background.
    Active moonlight is reconstructed at 17 display rows per day. Compute the
    daily lunar RGB increment after the unchanged gamma transform, then use
    shape-preserving interpolation on that increment, without interpolating
    altitudes. The original solar image is retained as the base. Original daily
    colors are interpolation knots; no Gaussian blur averages adjacent nights.
    """
    import cv2

    sun_alts = np.asarray(sun_alts)
    if sun_alts.ndim != 2 or sun_alts.shape[1] != 1440 or not sun_alts.shape[0]:
        raise ValueError("Solar altitude array must have shape (night count, 1440)")
    if not np.isfinite(sun_alts).all():
        raise ValueError("Solar altitude array contains non-finite values")
    background = np.tile([0, 0, 0.01298303], (*sun_alts.shape, 1))
    linear_color = background + twilight_color(sun_alts)
    sky_color = np.vectorize(srgb_gamma)(linear_color)
    width = sky_color.shape[1]
    aspect_factor = (sun_alts.shape[0] / y_scale_factor) / 24
    solar_image = cv2.resize(sky_color, (width, int(width * aspect_factor)))
    if (moon_alts is None) != (illuminated_fraction is None):
        raise ValueError("Moon altitudes and illuminated fraction must be supplied together")
    if moon_alts is not None:
        strength = moonlight_strength(sun_alts, moon_alts, illuminated_fraction)
        if not np.any(strength):
            return solar_image
        height = max(solar_image.shape[0], sun_alts.shape[0] * MOON_VERTICAL_SAMPLES_PER_DAY)
        # Sample the existing twilight hue, rather than maintaining another palette.
        twilight_hue = twilight_color(np.zeros((1, 1)) - 12)[0, 0]
        # Interpolating the final display increment keeps the first faint edge
        # soft, whereas applying gamma after interpolation steepens that edge.
        lunar_increment = (np.vectorize(srgb_gamma)(linear_color + strength[..., None] * twilight_hue)
                           - sky_color)
        lunar_increment = _interpolate_display_rows(lunar_increment, height)
        return np.clip(cv2.resize(solar_image, (width, height)) + lunar_increment, 0, 1)
    return solar_image
