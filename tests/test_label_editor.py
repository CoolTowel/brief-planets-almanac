"""Display-only layout identity, projection, and renderer round-trip checks."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from almanac.cli import build_parser
from almanac.label_editor import glyph_tile
from almanac.label_layout import load_layout, project_fraction, save_layout, validate_positions
from almanac.labels import CurveLabel, CurveLabels
from almanac.render import ROOT


class LabelEditorTests(unittest.TestCase):
    def make_artist(self, dpi=72, reverse=False, positions=None):
        figure = Figure(figsize=(15, 15), dpi=dpi)
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        ax.set_xlim(-12, 12)
        ax.set_ylim(365, 1)
        days = np.arange(1, 366)
        points = np.column_stack((-5 + days / 90, days))
        if reverse:
            points = points[::-1]
        spec = CurveLabel("角宿一上中天", points, "white", label_id="transit:Star2:0")
        artist = CurveLabels([spec], ROOT / "fonts/SourceHanSansSC-Regular.otf",
                             np.column_stack((days, days * 0 - 11, days * 0 + 11)), positions=positions)
        ax.add_artist(artist)
        figure.canvas.draw()
        self.addCleanup(figure.clear)
        return figure, artist

    def test_projection_clamps_to_own_segment_and_ignores_zero_edges(self):
        points = [[0, 0], [0, 0], [3, 0], [3, 4]]
        self.assertAlmostEqual(project_fraction(points, [2, -9]), 2/7)
        self.assertEqual(project_fraction(points, [-10, 0]), 0)
        self.assertEqual(project_fraction(points, [3, 100]), 1)
        self.assertAlmostEqual(project_fraction(points[::-1], [2, -9]), 5/7)
        with self.assertRaises(ValueError):
            project_fraction([[0, 0], [0, 0]], [1, 1])
        with self.assertRaises(ValueError):
            project_fraction([[0, 0], [np.nan, 1]], [1, 1])

    def test_snapshot_reproduces_automatic_positions_in_both_curve_orders(self):
        for reverse in (False, True):
            figure, artist = self.make_artist(reverse=reverse)
            before = {key: np.array([g.get_position() for g in r["glyphs"]])
                      for key, r in artist.editable_labels.items()}
            self.assertTrue(before)
            artist.positions = {key: r["fraction"] for key, r in artist.editable_labels.items()}
            figure.canvas.draw()
            self.assertEqual(set(before), set(artist.editable_labels))
            for key, expected in before.items():
                np.testing.assert_allclose([g.get_position() for g in artist.editable_labels[key]["glyphs"]],
                                           expected, atol=1e-8, rtol=0)

    def test_manual_position_survives_dpi_and_repeat_slot_without_mutating_curve(self):
        results = []
        for dpi in (72, 144):
            key = "transit:Star2:0:1"
            figure, artist = self.make_artist(dpi=dpi, positions={key: .35})
            before = artist.labels[0].points.copy()
            record = artist.editable_labels[key]
            self.assertEqual(set(artist.editable_labels), {key})
            self.assertEqual(record["fraction"], .35)
            results.append(np.array([g.get_position() for g in record["glyphs"]]) * 72 / dpi)
            tile, bounds = glyph_tile(record["glyphs"], figure.canvas.get_renderer(), dpi)
            self.assertEqual(tile.mode, "RGBA")
            self.assertGreater(np.asarray(tile)[:, :, 3].max(), 0)
            self.assertEqual(tile.size, (bounds[2]-bounds[0], bounds[3]-bounds[1]))
            np.testing.assert_array_equal(artist.labels[0].points, before)
        np.testing.assert_allclose(*results, atol=.5, rtol=0)

    def test_empty_snapshot_hides_all_editable_labels_and_endpoint_is_rejected(self):
        figure, artist = self.make_artist(positions={})
        self.assertEqual(artist.editable_labels, {})
        artist.positions = {"transit:Star2:0:0": 0}
        with self.assertRaisesRegex(ValueError, "端点"):
            figure.canvas.draw()

    def test_layout_round_trip_and_dataset_binding(self):
        dataset = SimpleNamespace(manifest=dict(run_id="one", topo={"year": 2027}, stars=[],
                                                algorithm={}, files={"rise": {"sha256": "a"}}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.json"
            positions = {"rise:Venus:0:0": .42, "transit:Star2:0:1": .61}
            save_layout(path, dataset, positions)
            self.assertEqual(load_layout(path, dataset), positions)
            dataset.manifest["files"]["rise"]["sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "其他数据集"):
                load_layout(path, dataset)
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "格式"):
                load_layout(path, dataset)
            path.write_text("{broken", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON"):
                load_layout(path, dataset)

    def test_invalid_layout_values_and_unknown_segments(self):
        for value in (-.1, 1.1, float("nan"), True, "0.5"):
            with self.assertRaises(ValueError):
                validate_positions({"rise:Mars:0:0": value})
        with self.assertRaises(ValueError):
            validate_positions({"rise:Moon:0:0": .5})
        with self.assertRaisesRegex(ValueError, "不存在"):
            validate_positions({"rise:Mars:99:0": .5}, [])

    def test_cli_editor_and_saved_layout_options(self):
        args = build_parser().parse_args(["edit-labels", "--run-dir", "dataset"])
        self.assertEqual(args.run_dir, Path("dataset"))
        args = build_parser().parse_args(["render", "--run-dir", "dataset", "--label-layout", "labels.json"])
        self.assertEqual(args.label_layout, Path("labels.json"))


if __name__ == "__main__":
    unittest.main()
