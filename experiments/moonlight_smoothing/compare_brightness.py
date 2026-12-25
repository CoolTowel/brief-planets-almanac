"""Compare interpolation before/after lunar shading and gamma, without writes to production.

All cases use the existing D height formula, phase cubed and a common 17-row
display grid. Only the stage of interpolation changes. Run with Conda almanac.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from almanac import background
from almanac.dataset import load_dataset
from compare_four import make_profile, render_four, sample_region, sample_vertical_profile


CASES = (
    ("height", "① 当前 D：插值高度，再算强度与 gamma", "#1B80AE", "-"),
    ("linear_strength", "② 插值线性月光强度，再做 gamma", "#BF7D19", "-"),
    ("display_delta", "③ gamma 后，插值月光颜色增量", "#9656AA", "-"),
    ("rgb_linear", "④ gamma 后，线性放大颜色增量", "#78848E", "--"),
)


def normalized_hour(hour):
    """Map the cropped physical interval [-2, 4] to a helper's [-12, 12]."""
    return -12 + (hour + 2) * 4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "output/moonlight_smoothing/brightness")
    args = parser.parse_args()
    data = load_dataset(ROOT / "data/runs/2026_UTCp0800_N40_E120_H0m_20261029T021846751852Z_5f378f44")
    lunar_file = ROOT / "output/visual-update-20261102/moonlight_inputs_2026.npz"
    if (background.MOON_FADE_ALTITUDE_DEGREES != 25
            or background.MOONLIGHT_MAX_STRENGTH != 0.6):
        raise ValueError("This experiment requires the recorded D display settings")
    manifest_file = data.run_dir / "manifest.json"
    manifest_hash = hashlib.sha256(manifest_file.read_bytes()).hexdigest()
    # Three extra nights at each end keep PCHIP endpoint choices outside panels.
    day_offset, last = 289, 310  # Source night centres 290 through 310 inclusive.
    x_slice = slice(600, 960)  # Original one-minute columns, midnight -2 to +4 h.
    sun = data.arrays["sun_alts"][day_offset:last, x_slice]
    with np.load(lunar_file) as archive:
        if archive["altitude"].shape != data.arrays["sun_alts"].shape:
            raise ValueError("Cached lunar inputs do not match the explicit dataset")
        moon = archive["altitude"][day_offset:last, x_slice]
        fraction = archive["fraction"][day_offset:last, x_slice]
    days, width = sun.shape
    samples = background.MOON_VERTICAL_SAMPLES_PER_DAY
    height = days * samples
    def interp(values):
        return background._interpolate_display_rows(values, height)
    gamma = np.vectorize(background.srgb_gamma)
    base_linear = np.tile([0, 0, 0.01298303], (*sun.shape, 1)) + background.twilight_color(sun)
    base_fine = interp(base_linear)
    encoded_base = gamma(base_linear)
    solar_image = cv2.resize(encoded_base, (width, height))
    hue = background.twilight_color(np.full((1, 1), -12.0))[0, 0]
    native_strength = background.moonlight_strength(sun, moon, fraction)
    native_delta = gamma(base_linear + native_strength[..., None] * hue) - encoded_base

    height_strength = background.moonlight_strength(interp(sun), interp(moon), interp(fraction))
    height_delta = gamma(base_fine + height_strength[..., None] * hue) - gamma(base_fine)
    strength_delta = (gamma(base_fine + interp(native_strength)[..., None] * hue)
                      - gamma(base_fine))
    images = {
        "height": solar_image + height_delta,
        "linear_strength": solar_image + strength_delta,
        "display_delta": solar_image + interp(native_delta),
        "rgb_linear": solar_image + cv2.resize(native_delta, (width, height)),
    }
    # Keep exact per-night values with any method; interpolated display samples
    # are not observations and are never fed back into event searches.
    expected_centres = encoded_base + native_delta
    centre_errors = {}
    for key, image in images.items():
        if not np.isfinite(image).all():
            raise ValueError(f"Non-finite display RGB in {key}")
        centre_errors[key] = float(np.max(np.abs(
            image[samples // 2::samples] - expected_centres)))
        if centre_errors[key] > 1e-12:
            raise ValueError(f"Original date-centre colors changed in {key}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    font = FontProperties(fname=str(ROOT / "fonts/SourceHanSansSC-Regular.otf"))
    panels, wide, profiles = {}, {}, {}
    for key, image in images.items():
        panels[key] = sample_region(image, days, (normalized_hour(-1), normalized_hour(4)),
                                    (293.5 - day_offset, 298 - day_offset))
        wide[key] = sample_region(image, days, (-12, 12), (293 - day_offset, 307 - day_offset))
        profiles[key] = sample_vertical_profile(image, days, hour=normalized_hour(2),
                                                y_bounds=(292 - day_offset, 300 - day_offset))
    note = "同一 25° 五次高度公式、月相权重、最大强度、显示网格和 RGB 标尺；只改变插值发生的阶段。"
    render_four(panels, args.output_dir, font, (-1, 4), (293.5, 298), "brightness_edge.png",
                "高度插值与亮度插值：同一边缘", cases=CASES, footnote=note)
    render_four(wide, args.output_dir, font, (-2, 4), (293, 307), "brightness_context.png",
                "高度插值与亮度插值：同一满月附近区域", cases=CASES, footnote=note)
    metrics = make_profile(profiles, args.output_dir, font, (292, 300), cases=CASES)
    report = {
        "topo": data.topo.to_dict(), "source_run": str(data.run_dir),
        "height_threshold_degrees": 25, "height_weight": "quintic smootherstep",
        "phase_exponent": 3, "maximum_strength": 0.6, "display_rows_per_day": samples,
        "interpolation": "PCHIP for cases 1/2/3; bilinear RGB enlargement for case 4",
        "max_original_date_center_rgb_errors": centre_errors,
        "profile": metrics,
        "profile_metric": "Green display channel on one local edge, not physical sky brightness",
        "formal_settings_changed": False,
        "source_manifest_unchanged": hashlib.sha256(manifest_file.read_bytes()).hexdigest() == manifest_hash,
    }
    (args.output_dir / "brightness_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(args.output_dir / "local_variants.npz", **images)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
