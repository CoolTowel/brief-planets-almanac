"""Compare lunar background display interpolation; never writes source data.

Run in the project's Conda almanac environment. All figures go under output/.
This experiment is separate from the production astronomical/rendering modules.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from almanac import background
from almanac.dataset import load_dataset


def height_weight(altitude, threshold, *, gentle=False):
    """Dimensionless display weight; altitude and threshold are in degrees."""
    u = np.clip(np.asarray(altitude) / threshold, 0, 1)
    if gentle:
        return u**3 * (10 - 15 * u + 6 * u**2)
    return u * u * (3 - 2 * u)


def interpolate_lunar_delta(delta, height):
    """Upsample display RGB increments along dates, with no overshoot or wrap."""
    days = delta.shape[0]
    rows = np.clip((np.arange(height) + 0.5) * days / height - 0.5, 0, days - 1)
    if days == 1:
        return np.broadcast_to(delta, (height, *delta.shape[1:])).copy()
    return PchipInterpolator(np.arange(days), delta, axis=0)(rows)


def make_variants(sun, moon, fraction):
    """Return display RGB images and diagnostics, without moving event samples."""
    base_linear = np.tile([0, 0, 0.01298303], (*sun.shape, 1))
    base_linear += background.twilight_color(sun)
    gamma = np.vectorize(background.srgb_gamma)
    base_encoded = gamma(base_linear)
    original_solar = background.getbackground(sun)
    target_height, width = original_solar.shape[:2]
    dark = 1 - background._smoothstep((sun + 18) / 12)
    hue = background.twilight_color(np.full((1, 1), -12.0))[0, 0]
    definitions = [
        ("current", 12.5, False, 0, False),
        ("gaussian", 12.5, False, 0.45, False),
        ("pchip", 12.5, False, 0, True),
        ("alt25", 25.0, True, 0, False),
        ("pchip25", 25.0, True, 0, True),
    ]
    variants, report = {}, {}
    for name, threshold, gentle, sigma, pchip in definitions:
        strength = background.MOONLIGHT_MAX_STRENGTH * fraction**3 * height_weight(
            moon, threshold, gentle=gentle) * dark
        original_strength = strength.copy()
        if sigma:
            strength = gaussian_filter1d(strength, sigma, axis=0, mode="nearest", truncate=3)
        delta = gamma(base_linear + strength[..., None] * hue) - base_encoded
        if pchip:
            lunar = interpolate_lunar_delta(delta, target_height)
            variants[name] = original_solar + lunar
        else:
            variants[name] = cv2.resize(base_encoded + delta, (width, target_height))
        report[name] = {
            "height_threshold_degrees": threshold, "gentle_quintic": gentle,
            "gaussian_sigma_days": sigma, "pchip_lunar_rgb_increment": pchip,
            "previously_zero_daily_samples_brightened": int(np.count_nonzero(
                (original_strength == 0) & (strength > 1e-12))),
            "max_weight_added_to_zero_daily_samples": float(np.max(
                np.where(original_strength == 0, strength, 0))),
        }
    # Interpolate smooth geometric inputs before applying the clipped nonlinear
    # height fade. Interpolating already-clipped light loses sub-row crossings.
    height = max(target_height, sun.shape[0] * 17)
    lunar_rows = interpolate_lunar_delta(moon, height)
    phase_rows = interpolate_lunar_delta(fraction, height)
    solar_rows = interpolate_lunar_delta(sun, height)
    linear_rows = interpolate_lunar_delta(base_linear, height)
    for name, threshold, gentle in (("input_interp", 12.5, False),
                                    ("input_interp25", 25, True)):
        strength = (background.MOONLIGHT_MAX_STRENGTH * phase_rows**3
                    * height_weight(lunar_rows, threshold, gentle=gentle)
                    * (1 - background._smoothstep((solar_rows + 18) / 12)))
        delta = gamma(linear_rows + strength[..., None] * hue) - gamma(linear_rows)
        variants[name] = cv2.resize(original_solar, (width, height)) + delta
        report[name] = {
            "height_threshold_degrees": threshold, "gentle_quintic": gentle,
            "interpolation": "PCHIP inputs before height weighting; lunar display increment only",
            "previously_zero_daily_samples_brightened": 0,
        }
    return variants, report


def make_height_plot(output):
    """Plot the height-only weight, holding lunar phase and darkness fixed."""
    font = FontProperties(fname=str(ROOT / "fonts/SourceHanSansSC-Regular.otf"))
    h = np.linspace(-2, 35, 1000)
    figure = Figure(figsize=(9, 5), dpi=180, facecolor="white")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    for threshold, gentle, color, label in (
        (12.5, False, "#087DB5", "当前：12.5°，三次平滑过渡"),
        (25, False, "#B98218", "对照：25°，三次平滑过渡"),
        (25, True, "#9A4CC2", "候选：25°，五次平滑过渡（起点更平缓）"),
    ):
        ax.plot(h, height_weight(h, threshold, gentle=gentle), color=color,
                lw=2.3, label=label)
    ax.axvline(12.5, color="#087DB5", ls=":", lw=0.8, alpha=0.6)
    ax.axvline(25, color="#9A4CC2", ls=":", lw=0.8, alpha=0.6)
    ax.set(xlim=(-2, 35), ylim=(-0.03, 1.06), xticks=[0, 5, 10, 12.5, 15, 20, 25, 30, 35])
    ax.set_xlabel("月球中心几何高度角（度）；月落时从右向左读", fontproperties=font)
    ax.set_ylabel("高度权重（尚未乘月相权重）", fontproperties=font)
    ax.set_title("月光随高度角的衰减", fontproperties=font, fontsize=16, pad=15)
    ax.grid(alpha=0.18)
    ax.legend(prop=font, loc="lower right", framealpha=0.94)
    ax.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "height_fade.png")
    np.savetxt(output / "height_weights.csv", np.column_stack((
        h, height_weight(h, 12.5), height_weight(h, 25), height_weight(h, 25, gentle=True))),
        delimiter=",", header="altitude_deg,current_12_5,smoothstep_25,smootherstep_25", comments="")


def make_comparison(variants, output, days):
    """Use one fixed full-moon region, the same RGB scale and the same crop."""
    font = FontProperties(fname=str(ROOT / "fonts/SourceHanSansSC-Regular.otf"))
    figure = Figure(figsize=(17, 9), dpi=180)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 4)
    names = [("current", "原版 12.5° / 双线性"),
             ("gaussian", "12.5° / 竖直高斯 σ=0.45 天"),
             ("pchip", "12.5° / 月光增量保形插值"),
             ("alt25", "25° 五次过渡 / 双线性"),
             ("pchip25", "25° 五次过渡 / 保形插值"),
             ("input_interp", "采用：12.5° / 加密并先插高度再着色"),
             ("input_interp25", "25° 五次过渡 / 先插高度再着色")]
    for ax, (name, title) in zip(axes.flat, names):
        ax.imshow(variants[name], extent=(-12, 12, days + 0.5, 0.5),
                  interpolation="nearest", aspect="auto")
        ax.set(xlim=(-2, 4), ylim=(307, 293))
        ax.set_title(title, fontproperties=font, fontsize=12)
        ax.set_xlabel("相对午夜小时", fontproperties=font)
        ax.set_ylabel("夜晚行号", fontproperties=font)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.03, 0.8,
                      "固定同一数据与配色\n只比较月光背景\n\n高斯平滑会混合相邻夜晚\n保形插值保留原始日期行采样值\n25° 只改变高度过渡范围",
                      fontproperties=font, fontsize=13, va="top", linespacing=1.8)
    figure.tight_layout()
    figure.savefig(output / "smoothing_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "output/moonlight_smoothing")
    parser.add_argument("--run-dir", type=Path, default=ROOT /
                        "data/runs/2026_UTCp0800_N40_E120_H0m_20261029T021846751852Z_5f378f44")
    parser.add_argument("--moon-inputs", type=Path, default=ROOT /
                        "output/visual-update-20261102/moonlight_inputs_2026.npz")
    args = parser.parse_args()
    data = load_dataset(args.run_dir)
    with np.load(args.moon_inputs) as saved:
        moon, fraction = saved["altitude"], saved["fraction"]
    if moon.shape != data.arrays["sun_alts"].shape or fraction.shape != moon.shape:
        raise ValueError("Lunar input dimensions must match the explicitly chosen dataset")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with rc_context({"font.size": 10}):
        make_height_plot(args.output_dir)
        variants, report = make_variants(data.arrays["sun_alts"], moon, fraction)
        make_comparison(variants, args.output_dir, data.topo.days_in_year)
    np.savez_compressed(args.output_dir / "variants.npz", **variants)
    report["topo"] = data.topo.to_dict()
    report["source_run"] = str(data.run_dir)
    (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
