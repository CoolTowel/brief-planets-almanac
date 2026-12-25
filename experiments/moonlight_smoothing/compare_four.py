"""Compare the four requested display methods on identical axes and RGB scale.

Consumes the explicitly recorded seven-way experiment arrays; does not import
or modify astronomical computations or the production renderer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from almanac import background
from plot_moonlight import height_weight


CASES = (
    ("current", "A｜12.5° 原公式，未做高度插值", "#177BA9", "-"),
    ("alt25", "B｜25° 平缓公式，未做高度插值", "#A37022", "-"),
    ("input_interp", "C｜12.5° 原公式，高度保形插值", "#177BA9", "--"),
    ("input_interp25", "D｜25° 平缓公式，高度保形插值", "#A37022", "--"),
)


def sample_region(image, days, x_bounds, y_bounds, width=1000, height=800):
    """Reproject RGB to an identical display grid without normalizing colors."""
    x = np.linspace(*x_bounds, width, endpoint=False) + (x_bounds[1] - x_bounds[0]) / width / 2
    y = np.linspace(*y_bounds, height, endpoint=False) + (y_bounds[1] - y_bounds[0]) / height / 2
    map_x = np.broadcast_to(((x + 12) / 24 * image.shape[1] - 0.5).astype(np.float32),
                            (height, width)).copy()
    map_y = np.broadcast_to(((y - 0.5) / days * image.shape[0] - 0.5).astype(np.float32)[:, None],
                            (height, width)).copy()
    return cv2.remap(image.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def render_four(panels, output, font, x_bounds, y_bounds, filename, title,
                cases=CASES, footnote=None):
    """Use matching physical axes, exposure, output size and interpolation."""
    figure = Figure(figsize=(13, 10), dpi=180, facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2, sharex=True, sharey=True)
    for ax, (key, label, _, _) in zip(axes.flat, cases):
        ax.imshow(np.clip(panels[key], 0, 1),
                  extent=(*x_bounds, y_bounds[1], y_bounds[0]),
                  interpolation="nearest", aspect="auto", vmin=0, vmax=1)
        ax.set_title(label, fontproperties=font, fontsize=14, pad=10)
        ax.set_xlabel("相对午夜小时", fontproperties=font)
        ax.set_ylabel("夜晚行号", fontproperties=font)
        ax.tick_params(labelbottom=True, labelleft=True)
    figure.suptitle(title, fontproperties=font, fontsize=19, y=0.98)
    if footnote is None:
        footnote = "同一区域、同一画布尺寸、同一 RGB 标尺；未做高度插值的版本仍沿用原有颜色图双线性放大。"
    figure.text(0.5, 0.025, footnote,
                fontproperties=font, fontsize=11, ha="center")
    figure.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.09, wspace=0.14, hspace=0.23)
    figure.savefig(output / filename)


def sample_vertical_profile(image, days, hour=2, y_bounds=(292, 300), count=2400):
    """Bilinearly sample green in float64, avoiding OpenCV's map quantization."""
    x = (hour + 12) / 24 * image.shape[1] - 0.5
    left = int(np.floor(x))
    green = image[:, left, 1] * (1 - (x - left)) + image[:, left + 1, 1] * (x - left)
    y = np.linspace(*y_bounds, count, endpoint=False) + (y_bounds[1] - y_bounds[0]) / count / 2
    source_rows = (y - 0.5) / days * image.shape[0] - 0.5
    return np.interp(source_rows, np.arange(image.shape[0]), green)


def make_profile(profiles, output, font, y_bounds, cases=CASES):
    """Measure the visible green channel, rather than claiming sky brightness."""
    y = np.linspace(*y_bounds, len(next(iter(profiles.values()))), endpoint=False)
    y += (y_bounds[1] - y_bounds[0]) / len(y) / 2
    figure = Figure(figsize=(11, 5.5), dpi=180)
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    common_peak = max(float(value.max()) for value in profiles.values())
    report = {}
    for key, label, color, style in cases:
        values = profiles[key]
        ax.plot(y, values * 255, c=color, ls=style, lw=2, label=label)
        thresholds = []
        for fraction in (0.1, 0.9):
            indices = np.flatnonzero(values >= common_peak * fraction)
            if len(indices) and indices[0] > 0:
                index = indices[0]
                thresholds.append(float(np.interp(common_peak * fraction,
                                                  values[index - 1:index + 1], y[index - 1:index + 1])))
            else:
                thresholds.append(None)
        report[key] = {
            "green_10pct_day": thresholds[0], "green_90pct_day": thresholds[1],
            "green_10_90_width_days": (thresholds[1] - thresholds[0]
                                        if None not in thresholds else None),
            "maximum_green_slope_8bit_per_day": float(np.max(np.diff(values) / np.diff(y)) * 255),
        }
    ax.set_xlabel("夜晚行号（局部竖直剖面）", fontproperties=font)
    ax.set_ylabel("画面绿色通道值（0–255）", fontproperties=font)
    ax.set_title("同一钟点（午夜后 2 小时）的明暗边缘", fontproperties=font, fontsize=16)
    ax.grid(alpha=0.2)
    ax.legend(prop=font, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output / "vertical_profile.png")
    np.savetxt(output / "vertical_profile.csv", np.column_stack((y, *profiles.values())),
               delimiter=",", header="night_row," + ",".join(profiles), comments="")
    return report


def make_formula_plot(output, font):
    """Separate height weights from the nonlinear final RGB transformation."""
    figure = Figure(figsize=(12, 5), dpi=180)
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    h = np.linspace(0, 30, 1501)
    hue_g = background.twilight_color(np.full((1, 1), -12.0))[0, 0, 1]
    for threshold, gentle, color, name in ((12.5, False, "#177BA9", "12.5° 原三次公式"),
                                          (25, True, "#A37022", "25° 平缓五次公式")):
        weight = height_weight(h, threshold, gentle=gentle)
        axes[0].plot(h, weight, c=color, lw=2.5, label=name)
        green = np.vectorize(background.srgb_gamma)(background.MOONLIGHT_MAX_STRENGTH * weight * hue_g)
        axes[1].plot(h, green * 255, c=color, lw=2.5, label=name)
    for ax, title, ylabel in zip(axes, ("高度权重本身", "经过现有 gamma 后的画面变化"),
                                 ("高度权重", "绿色通道增量（0–255）")):
        ax.set_xlabel("月球高度角（度）", fontproperties=font)
        ax.set_ylabel(ylabel, fontproperties=font)
        ax.set_title(title, fontproperties=font, fontsize=15)
        ax.grid(alpha=0.2)
        ax.legend(prop=font)
        ax.spines[["top", "right"]].set_visible(False)
    figure.suptitle("固定满月与深夜背景；不包含日期行插值", fontproperties=font, fontsize=17)
    figure.tight_layout()
    figure.savefig(output / "formula_and_display.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=Path,
                        default=ROOT / "output/moonlight_smoothing/final/variants.npz")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "output/moonlight_smoothing/four_way")
    args = parser.parse_args()
    metadata_file = args.variants.with_name("comparison.json")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    dataset_manifest = Path(metadata["source_run"]) / "manifest.json"
    manifest_bytes = dataset_manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    days = manifest["derived"]["days_in_year"]
    if metadata["topo"] != manifest["topo"]:
        raise ValueError("Experiment metadata does not match the recorded dataset")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    font = FontProperties(fname=str(ROOT / "fonts/SourceHanSansSC-Regular.otf"))
    panels, closeups, profiles, shapes = {}, {}, {}, {}
    with np.load(args.variants) as archive:
        for key, _, _, _ in CASES:
            image = archive[key]
            if not np.isfinite(image).all():
                raise ValueError(f"Non-finite RGB data in {key}")
            shapes[key] = list(image.shape)
            panels[key] = sample_region(image, days, (-2, 4), (293, 307))
            closeups[key] = sample_region(image, days, (-1, 4), (293.5, 298))
            profiles[key] = sample_vertical_profile(image, days)
    render_four(panels, args.output_dir, font, (-2, 4), (293, 307),
                "four_way.png", "月光背景：两种高度公式 × 是否做高度保形插值")
    render_four(closeups, args.output_dir, font, (-1, 4), (293.5, 298),
                "four_way_edge.png", "同一明暗边缘放大；上排未做高度插值，下排做高度插值")
    measures = make_profile(profiles, args.output_dir, font, (292, 300))
    make_formula_plot(args.output_dir, font)
    report = {
        "source_variants": str(args.variants), "source_grid_shapes": shapes,
        "topo": metadata["topo"], "maximum_linear_strength": 0.6, "phase_exponent": 3,
        "height_formulas": {"12.5": "3u^2-2u^3; u=clip(h/12.5,0,1)",
                            "25": "6u^5-15u^4+10u^3; u=clip(h/25,0,1)"},
        "panels": "Identical RGB range, axes, remapping kernel and canvas size; no independent normalization",
        "profile_metric": "Displayed green channel; common 10/90 thresholds, one local edge, not physical luminance",
        "profile": measures,
        "formal_parameters_modified": False,
        "source_manifest_unchanged": dataset_manifest.read_bytes() == manifest_bytes,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    (args.output_dir / "four_way.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
