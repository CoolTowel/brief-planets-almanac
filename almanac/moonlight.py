"""Additional lunar inputs for the display-only moonlight background."""

import numpy as np

from ._vendor import astronomy
from .topo import TopoContext


MOON_SAMPLE_MINUTES = 5


def compute_moonlight_inputs(topo: TopoContext) -> tuple[np.ndarray, np.ndarray]:
    """Return (airless lunar altitude degrees, illuminated fraction) arrays.

    Both arrays have shape (topo.days_in_year, 1440), on the existing local
    noon-to-noon minute grid. The fixed engine evaluates topocentric centre
    altitude and geocentric illuminated fraction every five minutes, including
    the last minute; linear interpolation supplies intervening display samples.
    These approximations serve only the smooth shading, never event searches
    or moon-symbol selection. No files are read or written. Invalid context
    raises TypeError; engine errors propagate to the caller.
    """
    if not isinstance(topo, TopoContext):
        raise TypeError("topo must be a TopoContext")
    count = topo.days_in_year * 1440
    indices = np.unique(np.r_[np.arange(0, count, MOON_SAMPLE_MINUTES), count - 1])
    altitudes = np.empty(len(indices))
    fractions = np.empty(len(indices))
    observer = topo.observer
    for sample, index in enumerate(indices):
        instant = topo.time_at_minute(int(index))
        equatorial = astronomy.Equator(astronomy.Body.Moon, instant, observer, True, False)
        altitudes[sample] = astronomy.Horizon(
            instant, observer, equatorial.ra, equatorial.dec,
            astronomy.Refraction.Airless,
        ).altitude
        fractions[sample] = astronomy.Illumination(astronomy.Body.Moon, instant).phase_fraction
    minutes = np.arange(count)
    shape = (topo.days_in_year, 1440)
    return (np.interp(minutes, indices, altitudes).reshape(shape),
            np.interp(minutes, indices, fractions).reshape(shape))
