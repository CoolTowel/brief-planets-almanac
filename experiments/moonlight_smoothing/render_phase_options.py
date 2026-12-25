"""Render phase-weight alternatives without changing astronomical inputs."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from PIL import Image
from almanac import background, moonlight
from almanac.dataset import load_dataset
from almanac.render import render_almanac


def main():
    dataset = load_dataset(ROOT / "data/runs/2027_UTCp0800_N40_E120_H0m_20261029T053645495152Z_03dbe66d")
    output = ROOT / "output/phase-options-2027"
    lunar_inputs = moonlight.compute_moonlight_inputs(dataset.topo)
    original_compute = moonlight.compute_moonlight_inputs
    original_exponent = background.MOON_PHASE_EXPONENT
    reports = []
    try:
        moonlight.compute_moonlight_inputs = lambda topo: lunar_inputs
        for label, exponent in (("B", 2.5), ("C", 2.0), ("D", 1.5)):
            background.MOON_PHASE_EXPONENT = exponent
            paths = render_almanac(dataset, output / label)
            with Image.open(paths["png"]) as image:
                image.thumbnail((1600, 1600))
                image.save(output / f"{label}_preview.png")
            reports.append({"option": label, "exponent": exponent,
                            "paths": {key: str(path) for key, path in paths.items()}})
            print(json.dumps(reports[-1]), flush=True)
        (output / "options.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    finally:
        background.MOON_PHASE_EXPONENT = original_exponent
        moonlight.compute_moonlight_inputs = original_compute


if __name__ == "__main__":
    main()
