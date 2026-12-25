"""Sunday-night date labels, shared weekly grid, and month-rule clearance."""
from datetime import date, timedelta
import unittest
from unittest.mock import Mock

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.path import Path

from almanac.date_layout import DateLayout
from almanac.labels import CurveLabels
from almanac.render import RenderOptions, _AlmanacPlot
from tests.test_render import dataset_fixture


class WeeklyDateTests(unittest.TestCase):
    # First Sunday night and last Sunday row, fixed independently of rendering.
    # These cases cover all seven weekdays for January 1, both year lengths,
    # and the non-leap century 2100.
    CASES = ((2023, 1, 365), (2024, 7, 364), (2025, 5, 362),
             (2026, 4, 361), (2027, 3, 360), (2028, 2, 366),
             (2030, 6, 363), (2100, 3, 360))

    def make_plot(self, year):
        return _AlmanacPlot(dataset_fixture(year), RenderOptions(moon=False))

    def test_sunday_anchor_and_inclusive_last_night_across_years(self):
        covered_weekdays = set()
        for year, first, last in self.CASES:
            with self.subTest(year=year):
                plot = self.make_plot(year)
                covered_weekdays.add(date(year, 1, 1).weekday())
                self.assertEqual(plot.days_7[0], first)
                self.assertEqual(plot.days_7[-1], last)
                np.testing.assert_array_equal(np.diff(plot.days_7), np.full(len(plot.days_7) - 1, 7))
                for day in plot.days_7:
                    evening = date(year, 1, 1) + timedelta(days=int(day) - 1)
                    self.assertEqual(evening.weekday(), 6)
                    self.assertEqual((evening + timedelta(days=1)).weekday(), 0)
                self.assertLessEqual(plot.topo.days_in_year - last, 6)
        self.assertEqual(covered_weekdays, set(range(7)))

    def test_date_labels_and_horizontal_grid_share_sunday_rows(self):
        for year, _, _ in self.CASES:
            with self.subTest(year=year):
                plot = self.make_plot(year)
                ax = Mock()
                plot.text(ax)
                plot.grid(ax)
                calls = ax.text.call_args_list[:2 * len(plot.days_7)]
                self.assertEqual(len(calls), 2 * len(plot.days_7))
                for index, row in enumerate(plot.days_7):
                    evening = plot.topo.dates[row - 1]
                    morning = evening + timedelta(days=1)
                    left, right = calls[2 * index:2 * index + 2]
                    self.assertEqual(left.args[2], str(evening.day))
                    self.assertEqual(right.args[2], str(morning.day))
                    self.assertEqual(left.args[1], row + 0.5)
                    self.assertEqual(right.args[1], row + 0.5)
                    _, grid_days = ax.scatter.call_args_list[index].args
                    np.testing.assert_array_equal(grid_days, np.full(len(grid_days), row))
                # Vertical daily dots still cover every actual night; only the
                # weekly horizontal rows change their calendar anchor.
                for call in ax.scatter.call_args_list[len(plot.days_7):]:
                    np.testing.assert_array_equal(call.args[1], np.arange(1, plot.days + 1))

    def test_december_31_sunday_labels_next_year_monday(self):
        for year in (2023, 2028):
            with self.subTest(year=year):
                plot = self.make_plot(year)
                ax = Mock()
                plot.text(ax)
                count = len(plot.days_7)
                pair = ax.text.call_args_list[2 * count - 2:2 * count]
                self.assertEqual([call.args[2] for call in pair], ["31", "1"])
                self.assertEqual(plot.days_7[-1], plot.days)

    def test_first_of_month_sunday_keeps_left_and_right_month_boundaries(self):
        for year, month in ((2026, 2), (2026, 3), (2026, 11), (2028, 10)):
            with self.subTest(year=year, month=month):
                plot = self.make_plot(year)
                row = (date(year, month, 1) - date(year, 1, 1)).days + 1
                self.assertIn(row, plot.days_7)
                ax = Mock()
                ax.plot.return_value = []
                plot.frame(ax)
                # Two outer top/bottom rules precede two rules per month.
                left = ax.plot.call_args_list[6 + (month - 2) * 2]
                right = ax.plot.call_args_list[7 + (month - 2) * 2]
                self.assertEqual(left.args[1], [row, row])
                self.assertEqual(right.args[1], [row - 1, row - 1])

    def test_sunday_number_ink_clears_month_lines_and_names_at_export_scales(self):
        for year in (2023, 2026, 2028):
            for dpi in (72, 300):
                with self.subTest(year=year, dpi=dpi):
                    figure = Figure(figsize=(15, 15), dpi=dpi)
                    FigureCanvasAgg(figure)
                    try:
                        options = RenderOptions(moon=False, moonlight=False, background=False,
                                                lines=False, eot=False, meridian_ra=False)
                        plot = _AlmanacPlot(dataset_fixture(year), options)
                        plot.draw(figure)
                        figure.canvas.draw()
                        ax = figure.axes[0]
                        renderer = figure.canvas.get_renderer()
                        layout = next(artist for artist in ax.artists if isinstance(artist, DateLayout))
                        labels = next(artist for artist in ax.artists if isinstance(artist, CurveLabels))
                        boxes = [layout.ink_box(text, renderer) for text, _, _ in plot.date_labels]
                        for line, _, _ in layout.rules:
                            points = ax.transData.transform(np.column_stack(line.get_data()))
                            # Check finite strokes individually: Path's bbox
                            # intersection can bridge NaN separators in a rule.
                            for start, end in zip(points[:-1], points[1:]):
                                if not np.isfinite([start, end]).all():
                                    continue
                                path = Path([start, end])
                                for box in boxes:
                                    self.assertFalse(path.intersects_bbox(
                                        box.padded(0.2 * dpi / 72), filled=False))
                        month_boxes = [box for text, group in labels.placed_labels
                                       if text.endswith("月") for box in group]
                        self.assertEqual(sum(text.endswith("月") for text, _ in labels.placed_labels), 24)
                        self.assertFalse(any(number.overlaps(month)
                                             for number in boxes for month in month_boxes))
                    finally:
                        figure.clear()


if __name__ == "__main__":
    unittest.main()
