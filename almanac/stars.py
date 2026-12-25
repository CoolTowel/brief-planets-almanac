"""The shared four-target catalogue used by calculation and plotting."""
from dataclasses import dataclass

from ._vendor import astronomy


@dataclass(frozen=True)
class StarDefinition:
    """J2000 coordinates: right ascension in hours, declination in degrees."""

    body: astronomy.Body
    name: str
    ra: float
    dec: float
    distance_light_years: float = 1000.0


# SIMBAD ICRS positions at epoch J2000; RA is hours and declination is degrees.
# Sources and exact sexagesimal inputs: README.md, "绘制目标与赤道坐标".
# 昴宿 uses the catalogue centre of M45 as a single representative direction.
# Keep the existing nominal 1000-light-year distance convention for all slots.
STARS = (
    StarDefinition(astronomy.Body.Star1, "心宿二",
                   16 + 29 / 60 + 24.45970 / 3600, -(26 + 25 / 60 + 55.2094 / 3600)),
    StarDefinition(astronomy.Body.Star2, "角宿一",
                   13 + 25 / 60 + 11.57937 / 3600, -(11 + 9 / 60 + 40.7501 / 3600)),
    StarDefinition(astronomy.Body.Star3, "轩辕十四",
                   10 + 8 / 60 + 22.31099 / 3600, 11 + 58 / 60 + 1.9516 / 3600),
    StarDefinition(astronomy.Body.Star4, "昴宿",
                   3 + 46 / 60 + 24.2 / 3600, 24 + 6 / 60 + 50 / 3600),
)
STAR_NAMES = tuple(star.body.name for star in STARS)


def register_stars():
    """Reset the vendor library's star slots to the shared catalogue."""
    for star in STARS:
        astronomy.DefineStar(
            star.body, star.ra, star.dec, star.distance_light_years
        )


def star_manifest():
    """Return a JSON-compatible record of the exact catalogue."""
    return [
        {
            "body": star.body.name,
            "name": star.name,
            "ra_hours_j2000": star.ra,
            "dec_degrees_j2000": star.dec,
            "distance_light_years": star.distance_light_years,
        }
        for star in STARS
    ]
