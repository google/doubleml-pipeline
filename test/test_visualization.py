# Copyright 2026 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the ``visualization`` package: ``plots`` and ``html_extraction``.

* ``plot_incremental_kpi_line``, the alpha profile chart (its 1x2 default
  layout, the grid-construction / curve / stats panels and the FINAL curve
  colour scheme) and the value formatting of the stats table.
* The CATE scatter matrix and the CATE response curves: square cells, large
  fonts, wrapped long names that stay inside the figure, the aligned right
  column of the scatter matrix, the grid of the scatter matrix that is never
  wider than tall, the suptitle that stays above the titles of the first
  cells, the response curves drawn on the layout of
  the scatter matrix (the cells in a column, the legend beside it), the
  "total" row / cell that only several treatments get, the text column that
  may be taller than a single row, the legend font size the two charts share
  and the 95 % prediction band.
* The report file name of ``html_extraction``, the rows of its header (the
  CATE settings on one row and the Phase 0 rows ``Selected family`` /
  ``Decision``), the tiles of the two CATE charts, and the conversion of
  names that contain ``<``, ``&`` or quotes wherever the report writes them.

``plot_sensitivity_contour`` is covered with the sensitivity analysis in
test_sensitivity.py.
"""

import html as html_lib
import json
import os
import re
import tempfile
import unittest
from unittest import mock

from doubleml_pipeline.utils import io as pipeline_io
from doubleml_pipeline.visualization import html_extraction
from doubleml_pipeline.visualization import plots
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class PlotsTest(unittest.TestCase):
  """The plotting functions."""

  @mock.patch("matplotlib.pyplot.savefig")
  def test_plot_incremental_kpi_line(self, mock_savefig):
    """Tests plot_incremental_kpi_line."""
    df = pd.DataFrame({
        "date": ["2023-01-01", "2023-01-02"],
        "kpi": [10, 20],
        "lower": [5, 10],
        "upper": [15, 30],
    })

    plots.plot_incremental_kpi_line(
        df=df,
        date_col="date",
        kpi_col="kpi",
        lower_col="lower",
        upper_col="upper",
        out_path="/tmp/plot.png",
        title="Test Plot",
    )

    mock_savefig.assert_called_once()

  def test_generate_roi_charts_matches_configured_dimensions(self):
    """Generates only the ROI chart subdirectories whose columns exist."""
    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-01-08"]),
        "geo": ["East", "West"],
        "item": ["Tea", "Coffee"],
        "sales": [100.0, 120.0],
        "spend": [10.0, 15.0],
        "est": [20.0, 30.0],
    })
    with tempfile.TemporaryDirectory() as tmp:
      out_no_dims = os.path.join(tmp, "no_dims")
      plots.generate_roi_charts(
          df,
          date_col="date",
          geo_col=None,
          sales_col="sales",
          spend_col="spend",
          est_col="est",
          out_dir=out_no_dims,
          item_col=None,
      )
      self.assertEqual(
          sorted(os.listdir(out_no_dims)),
          [
              "001_time_series_charts",
              "002_result_in_sale_periods",
              "003_roi_by_month",
          ],
      )

      out_both = os.path.join(tmp, "both_dims")
      plots.generate_roi_charts(
          df,
          date_col="date",
          geo_col="geo",
          sales_col="sales",
          spend_col="spend",
          est_col="est",
          out_dir=out_both,
          item_col="item",
      )
      self.assertEqual(
          sorted(os.listdir(out_both)),
          [
              "001_time_series_charts",
              "002_result_in_sale_periods",
              "003_roi_by_month",
              "004_roi_by_geo",
              "005_roi_by_item",
          ],
      )
      self.assertIn(
          "total_roi_by_geo_matrix.png",
          os.listdir(os.path.join(out_both, "004_roi_by_geo")),
      )
      self.assertIn(
          "total_roi_by_item_matrix.png",
          os.listdir(os.path.join(out_both, "005_roi_by_item")),
      )

      out_no_date = os.path.join(tmp, "no_date")
      plots.generate_roi_charts(
          df,
          date_col=None,
          geo_col="geo",
          sales_col="sales",
          spend_col="spend",
          est_col="est",
          out_dir=out_no_date,
          item_col="item",
      )
      self.assertFalse(os.path.exists(out_no_date))

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_plot_alpha_profile_two_panels_by_default(
      self, mock_savefig, mock_close
  ):
    """Without the optional args the chart keeps its original 1x2 layout."""
    del mock_close
    plots.plot_alpha_profile(
        alpha_grid=[0.2, 0.5, 0.8],
        mean_loss=[0.9, 0.7, 0.8],
        per_seed_loss=[[0.9, 0.7, 0.8]],
        per_seed_alpha=[0.5],
        alpha_hat=0.5,
        one_se_set=[False, True, False],
        out_path="/tmp/alpha_profile.png",
        title="Test",
    )

    mock_savefig.assert_called_once()
    self.assertEqual(len(plt.gcf().axes), 2)

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_plot_alpha_profile_adds_curve_and_stats_panels(
      self, mock_savefig, mock_close
  ):
    """`family`/`t_normalized`/`stats_dict` add the two extra panels."""
    del mock_close
    plots.plot_alpha_profile(
        alpha_grid=[0.2, 0.5, 0.8],
        mean_loss=[0.9, 0.7, 0.8],
        per_seed_loss=[[0.9, 0.7, 0.8]],
        per_seed_alpha=[0.5],
        alpha_hat=0.5,
        one_se_set=[False, True, False],
        out_path="/tmp/alpha_profile.png",
        title="Test",
        family="power",
        t_normalized=np.linspace(0.0, 4.0, 50),
        stats_dict={
            "alpha_hat": 0.5,
            "weak identification": False,
            "dispersion ratio": float("nan"),
            "ML model Y": "rf",
        },
        stats_tags={"dispersion ratio": "diag2"},
    )

    mock_savefig.assert_called_once()
    fig = plt.gcf()
    # 2 + 2 + 1 panels (grid construction, seed-wise distribution, R-loss
    # curve, saturation curve, stats) + the twin axis carrying the treatment
    # histogram.
    self.assertEqual(len(fig.axes), 6)

    titles = [ax.get_title() for ax in fig.axes]
    self.assertIn("Grid construction", titles)
    self.assertIn("Seed-wise alpha distribution", titles)
    self.assertIn("Profiled R-loss curve", titles)
    self.assertIn("Fitted saturation curve", titles)
    self.assertIn("Key stats & process metrics", titles)
    # Row order of the 2 + 2 + 1 layout: grid construction and seed-wise
    # distribution on top, R-loss and the saturation curve below, stats last.
    grid_ax = fig.axes[titles.index("Grid construction")]
    loss_ax = fig.axes[titles.index("Profiled R-loss curve")]
    stats_ax = fig.axes[titles.index("Key stats & process metrics")]
    self.assertGreater(grid_ax.get_position().y0, loss_ax.get_position().y0)
    self.assertGreater(loss_ax.get_position().y0, stats_ax.get_position().y0)
    # The stats cell spans the full width (both columns of the grid above).
    self.assertGreater(
        stats_ax.get_position().width, 1.8 * grid_ax.get_position().width
    )

    curve_ax = fig.axes[titles.index("Fitted saturation curve")]
    # The saturation curve itself is the thick red (FINAL) line.
    curve = next(
        ln for ln in curve_ax.get_lines() if ln.get_linewidth() == 3
    )
    self.assertEqual(curve.get_color(), "red")
    x_vals, y_vals = curve.get_xdata(), curve.get_ydata()
    # f(T) = T ** 0.5 must pass through the origin and stay monotone.
    self.assertAlmostEqual(y_vals[0], 0.0)
    self.assertTrue(np.all(np.diff(y_vals) >= 0))
    np.testing.assert_allclose(y_vals, np.sqrt(x_vals), atol=1e-9)

    # `Cell.get_text()` hands back a Text artist, not the string itself.  The
    # full-width cell holds two side-by-side tables.
    self.assertEqual(len(stats_ax.tables), 2)
    rendered = set()
    for table in stats_ax.tables:
      rendered.update(
          cell.get_text().get_text() for cell in table.get_celld().values()
      )
    self.assertIn("alpha_hat", rendered)
    self.assertIn("0.5", rendered)
    # Booleans render as yes/no and non-finite values as n/a.
    self.assertIn("no", rendered)
    self.assertIn("n/a", rendered)
    # The third column names the diagnostic (Diag1-Diag6) of a row (blank
    # otherwise).
    self.assertIn("diagnostics", rendered)
    self.assertIn("diag2", rendered)
    # Every chart ends with an explanatory footnote.
    footnotes = [t.get_text() for t in fig.texts if "Notes" in t.get_text()]
    self.assertTrue(footnotes)
    self.assertIn("summary_alpha_grid.csv", footnotes[0])
    self.assertIn(
        "summary_alpha_seed-wise_alpha_distribution.csv", footnotes[0]
    )

  def test_format_stat_value(self):
    """Booleans, NaN and None get human-readable renderings."""
    # pylint: disable=protected-access
    # `_format_stat_value` is deliberately exercised directly: its NaN / bool /
    # None handling is the part most likely to regress, and going through a
    # rendered figure to assert on it would be far more brittle.
    self.assertEqual(plots._format_stat_value(True), "yes")
    self.assertEqual(plots._format_stat_value(False), "no")
    self.assertEqual(plots._format_stat_value(None), "n/a")
    self.assertEqual(plots._format_stat_value(float("nan")), "n/a")
    self.assertEqual(plots._format_stat_value(1234), "1,234")
    self.assertEqual(plots._format_stat_value(0.16666666666), "0.166667")
    self.assertEqual(plots._format_stat_value("rf"), "rf")

  def test_wrap_axis_label_breaks_on_underscores(self):
    """Labels break after underscores / spaces; unbreakable tokens are cut."""
    # pylint: disable=protected-access
    self.assertEqual(
        plots._wrap_axis_label("Inc. Effect: estimated_incremental_KPI_tv"),
        "Inc. Effect: estimated_\nincremental_KPI_tv",
    )
    self.assertEqual(plots._wrap_axis_label("short"), "short")
    # Spaces are break opportunities too, and a token without any break
    # opportunity is cut at the width instead of overflowing.
    self.assertEqual(
        plots._wrap_axis_label("Grouped by: average_shelf_price", 20),
        "Grouped by: average_\nshelf_price",
    )
    self.assertEqual(
        plots._wrap_axis_label("abcdefghijklmnopqrstuvwxyz", 10),
        "abcdefghij\nklmnopqrst\nuvwxyz",
    )
    # pylint: enable=protected-access

  @staticmethod
  def _unwrap(text):
    """Reverses the label wrapping (breaks happen after `_` or a space)."""
    out = ""
    for line in text.split("\n"):
      if out and not out.endswith("_"):
        out += " "
      out += line
    return out

  def test_fit_text_wraps_on_measured_width_and_shrinks_last(self):
    """Labels wrap to the physical length; the font only shrinks beyond the line budget."""
    # pylint: disable=protected-access
    short, fs = plots._fit_text("Grouped by: price", 5.0, 26, max_lines=2)
    self.assertEqual(short, "Grouped by: price")
    self.assertEqual(fs, 26.0)
    # A long name wraps (after underscores) and keeps the full font size as
    # long as it fits the line budget ...
    name = "Grouped by: average_shelf_price_index"
    wrapped, fs = plots._fit_text(name, 5.0, 26, max_lines=3)
    self.assertEqual(fs, 26.0)
    self.assertIn("\n", wrapped)
    self.assertLessEqual(wrapped.count("\n") + 1, 3)
    self.assertEqual(self._unwrap(wrapped), name)
    for line in wrapped.split("\n"):
      self.assertLessEqual(plots._text_width_in(line, fs), 5.0)
    # ... and shrinks (never below the floor) when it would need more lines.
    squeezed, fs_small = plots._fit_text(name, 5.0, 26, max_lines=1)
    self.assertLess(fs_small, 26.0)
    self.assertGreaterEqual(fs_small, plots._CATE_MIN_CELL_FS)
    for line in squeezed.split("\n"):
      self.assertLessEqual(plots._text_width_in(line, fs_small), 5.0)
    # Measured widths agree with the renderer to within a few percent.
    fig = plt.figure()
    txt = fig.text(0, 0, name, fontsize=26)
    rendered_in = (
        txt.get_window_extent(renderer=fig.canvas.get_renderer()).width
        / fig.dpi
    )
    self.assertAlmostEqual(
        plots._text_width_in(name, 26) / rendered_in, 1.03, delta=0.03
    )
    plt.close(fig)
    # pylint: enable=protected-access

  def _long_name_frame(self):
    """A frame whose column names are long enough to overflow a cell."""
    frame = self._scatter_frame()
    renames = {
        "tv_spend": "national_tv_campaign_spend_total_jpy",
        "digital_spend": "digital_display_and_search_spend_total_jpy",
        "price": "average_shelf_price_index_normalised_by_category",
        "holiday": "is_national_holiday_or_weekend_flag_for_region",
    }
    renames.update({
        f"estimated_incremental_KPI_{k}": f"estimated_incremental_KPI_{v}"
        for k, v in list(renames.items())[:2]
    })
    return frame.rename(columns=renames), renames

  @staticmethod
  def _all_axes(fig):
    """The figure's axes plus their inset (child) axes, e.g. colorbars."""
    out = []
    for ax in fig.axes:
      out.append(ax)
      out.extend(ax.child_axes)
    return out

  def _assert_texts_inside_figure(self, fig):
    """Every visible text of ``fig`` lies within the figure bounds."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_box = fig.bbox
    tol = 2.0  # pixels
    for ax in self._all_axes(fig):
      texts = [ax.title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts)
      for txt in texts:
        if not txt.get_text():
          continue
        box = txt.get_window_extent(renderer=renderer)
        self.assertGreaterEqual(box.x0, fig_box.x0 - tol, txt.get_text())
        self.assertLessEqual(box.x1, fig_box.x1 + tol, txt.get_text())
        self.assertGreaterEqual(box.y0, fig_box.y0 - tol, txt.get_text())
        self.assertLessEqual(box.y1, fig_box.y1 + tol, txt.get_text())
      leg = ax.get_legend()
      if leg is not None:
        box = leg.get_window_extent(renderer=renderer)
        self.assertLessEqual(box.x1, fig_box.x1 + tol)
        self.assertGreaterEqual(box.x0, fig_box.x0 - tol)
    for leg in fig.legends:
      box = leg.get_window_extent(renderer=renderer)
      self.assertLessEqual(box.x1, fig_box.x1 + tol)
      self.assertGreaterEqual(box.x0, fig_box.x0 - tol)
      self.assertGreaterEqual(box.y0, fig_box.y0 - tol)
      self.assertLessEqual(box.y1, fig_box.y1 + tol)

  def _assert_single_column_with_legend_beside(self, fig, n_cells):
    """The response chart: cells in one column, the legend beside them.

    Args:
      fig: The response-curve figure.
      n_cells: Expected number of cells (the treatments, plus the total when
        there are several).

    Returns:
      ``(cells, legend)``: the cells, top to bottom, and the legend.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    cells = [ax for ax in fig.axes if ax.get_box_aspect() == 1]
    self.assertEqual(len(cells), n_cells)
    # Besides the cells there is only the right-hand column with the legend.
    self.assertEqual(len(fig.axes), n_cells + 1)
    self.assertEqual(len({round(ax.get_position().x0, 6) for ax in cells}), 1)
    y_tops = [ax.get_position().y1 for ax in cells]
    self.assertEqual(y_tops, sorted(y_tops, reverse=True))
    # The legend is not under the cells: it lies to the right of every cell
    # and starts at the height of the first one.
    self.assertEqual(fig.legends, [])
    legend = fig.axes[-1].get_legend()
    self.assertIsNotNone(legend)
    leg_box = legend.get_window_extent(renderer=renderer)
    for ax in cells:
      self.assertGreater(
          leg_box.x0, ax.get_window_extent(renderer=renderer).x1
      )
    self.assertGreater(
        leg_box.y1, cells[0].get_window_extent(renderer=renderer).y0
    )
    return cells, legend

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_charts_keep_long_names_inside_the_figure(
      self, mock_savefig, mock_close
  ):
    """Long names wrap: nothing runs out of the figure, cells stay square."""
    del mock_savefig, mock_close
    frame, renames = self._long_name_frame()
    d_cols = [renames["tv_spend"], renames["digital_spend"]]
    cont_cols = [renames["price"]]
    bin_cols = [renames["holiday"]]
    eq = {d: f"CATE_{d} = 123456.789 + 25.123 * {cont_cols[0]}" for d in d_cols}
    stats = {
        d: {
            "coef": {cont_cols[0]: 123456789.123, bin_cols[0]: -0.000012},
            "pvalue": {cont_cols[0]: 0.0001, bin_cols[0]: 0.25},
            "stderr": {cont_cols[0]: 98765432.1, bin_cols[0]: 0.5},
        }
        for d in d_cols
    }
    limits = plots.plot_cate_scatter_matrix(
        frame, d_cols, cont_cols, bin_cols, eq, "unused.png", stats
    )["axis_limits"]
    scatter_fig = plt.gcf()
    self._assert_texts_inside_figure(scatter_fig)
    cells = [ax for ax in scatter_fig.axes if ax.get_box_aspect() == 1]
    self.assertEqual(len(cells), 3)
    # The returned scales are those of the cells.
    self.assertEqual(set(limits), {(0, 0), (1, 0), (2, 0)})
    self.assertEqual(limits[(0, 0)], (cells[0].get_xlim(), cells[0].get_ylim()))
    # Titles and x labels are wrapped (several lines) rather than cut, and
    # never drop below the readable floor.
    # pylint: disable=protected-access
    title = cells[0].title
    self.assertIn("\n", title.get_text())
    self.assertEqual(
        self._unwrap(title.get_text()), f"Grouped by: {cont_cols[0]}"
    )
    self.assertGreaterEqual(title.get_fontsize(), plots._CATE_MIN_CELL_FS)
    x_label = cells[0].xaxis.label
    self.assertIn("\n", x_label.get_text())
    self.assertEqual(
        self._unwrap(x_label.get_text()), f"Treatment: {d_cols[0]}"
    )
    self.assertGreaterEqual(x_label.get_fontsize(), plots._CATE_MIN_CELL_FS)
    # The colorbar label of the long covariate is wrapped too.
    cbar_labels = [
        ax.yaxis.label.get_text()
        for ax in self._all_axes(scatter_fig)
        if ax.yaxis.label.get_text().startswith("Covariate:")
    ]
    self.assertTrue(cbar_labels)
    self.assertIn("\n", cbar_labels[0])
    self.assertEqual(
        self._unwrap(cbar_labels[0]), f"Covariate: {cont_cols[0]}"
    )
    # The stats table formats the huge coefficient in scientific notation so
    # the row stays within the box width.
    stats_text = scatter_fig.axes[-1].texts[1].get_text()
    self.assertIn("1.235e+08", stats_text)
    self.assertNotIn("123456789.123", stats_text)
    for line in stats_text.split("\n"):
      self.assertLessEqual(len(line), plots._CATE_MAX_CHARS)

    plots.plot_cate_response_curves(frame, d_cols, bin_cols, "unused.png")
    fig = plt.gcf()
    self._assert_texts_inside_figure(fig)
    # One cell per treatment plus the total, stacked in one column.
    cells, _ = self._assert_single_column_with_legend_beside(fig, 3)
    # The long treatment name is wrapped in the cell title as well (and the
    # x label, as in the scatter matrix).
    title = cells[0].title
    self.assertIn("\n", title.get_text())
    self.assertEqual(self._unwrap(title.get_text()), d_cols[0])
    self.assertGreaterEqual(title.get_fontsize(), plots._CATE_MIN_CELL_FS)
    self.assertEqual(
        self._unwrap(cells[0].xaxis.label.get_text()),
        f"Treatment: {d_cols[0]}",
    )
    self.assertEqual(cells[-1].get_title(), "Total")
    # pylint: enable=protected-access
    # The response note sits in the lower-right corner of every cell, the
    # area the curves rising from the origin leave clear.
    for ax in cells:
      notes = [t for t in ax.texts if t.get_text().startswith("response:")]
      self.assertEqual(len(notes), 1)
      self.assertEqual(notes[0].get_position(), (0.98, 0.03))
      self.assertEqual(notes[0].get_ha(), "right")
      self.assertEqual(notes[0].get_va(), "bottom")

  def _scatter_frame(self):
    """Builds a small synthetic frame for the CATE scatter-matrix tests.

    Returns:
      A 40-row DataFrame with a binary `holiday` column, a continuous `price`
      column, two treatment columns (`tv_spend`, `digital_spend`), their
      `estimated_incremental_KPI_<treatment>` counterparts (1.5x the spend)
      and the summed `total_estimated_incremental_KPI` column.
    """
    rng = np.random.default_rng(0)
    n = 40
    data = {
        "holiday": rng.integers(0, 2, n),
        "price": rng.normal(10, 2, n),
    }
    total = np.zeros(n)
    for d in ["tv_spend", "digital_spend"]:
      data[d] = rng.gamma(2.0, 50.0, n)
      kpi = data[d] * 1.5
      data[f"estimated_incremental_KPI_{d}"] = kpi
      total = total + kpi
    data["total_estimated_incremental_KPI"] = total
    return pd.DataFrame(data)

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_scatter_matrix_cells_are_square(self, mock_savefig, mock_close):
    """Every scatter cell is square rather than stretched vertically."""
    del mock_savefig, mock_close
    d_cols = ["tv_spend", "digital_spend"]
    cont_cols = ["price"]
    plots.plot_cate_scatter_matrix(
        self._scatter_frame(),
        d_cols,
        cont_cols,
        ["holiday"],
        {d: f"CATE_{d} = 1.0" for d in d_cols},
        "unused.png",
    )
    fig = plt.gcf()
    squares = [ax for ax in fig.axes if ax.get_box_aspect() == 1]
    # One square cell per treatment row plus the trailing "total" row.
    self.assertEqual(len(squares), (len(d_cols) + 1) * len(cont_cols))

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_scatter_matrix_total_leaves_out_lagged_treatments(
      self, mock_savefig, mock_close
  ):
    """The total cell plots the sum of the treatments that are not lags."""
    del mock_savefig, mock_close
    frame = self._scatter_frame().rename(
        columns={
            "digital_spend": "tv_spend_l1",
            "estimated_incremental_KPI_digital_spend": (
                "estimated_incremental_KPI_tv_spend_l1"
            ),
        }
    )
    d_cols = ["tv_spend", "tv_spend_l1"]
    # Without a continuous covariate the cells hold the dots only.
    plots.plot_cate_scatter_matrix(
        frame,
        d_cols,
        [],
        ["holiday"],
        {d: f"CATE_{d} = 1.0" for d in d_cols},
        "unused.png",
    )
    total_cell = next(
        ax
        for ax in plt.gcf().axes
        if self._unwrap(ax.get_xlabel()) == "Total Treatment (Excl. Lags)"
    )
    x_values = np.concatenate([
        np.asarray(dots.get_offsets())[:, 0]
        for dots in total_cell.collections
    ])
    np.testing.assert_allclose(
        np.sort(x_values), np.sort(frame["tv_spend"].to_numpy())
    )

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_scatter_matrix_uses_large_fonts(self, mock_savefig, mock_close):
    """Labels are large enough to stay legible once the report scales the png."""
    del mock_savefig, mock_close
    d_cols = ["tv_spend"]
    plots.plot_cate_scatter_matrix(
        self._scatter_frame(),
        d_cols,
        ["price"],
        ["holiday"],
        {d: f"CATE_{d} = 1.0" for d in d_cols},
        "unused.png",
    )
    fig = plt.gcf()
    cell = [ax for ax in fig.axes if ax.get_box_aspect() == 1][0]
    self.assertGreaterEqual(cell.xaxis.label.get_fontsize(), 20)
    self.assertGreaterEqual(cell.yaxis.label.get_fontsize(), 20)
    self.assertGreaterEqual(cell.title.get_fontsize(), 20)

  def _right_column_boxes(self, fig):
    """Returns ``(legend_bbox, [text_bboxes])`` of the right column in pixels."""
    renderer = fig.canvas.get_renderer()
    ax_right = fig.axes[-1]
    leg = ax_right.get_legend()
    leg_box = leg.get_window_extent(renderer=renderer)
    text_boxes = []
    for txt in ax_right.texts:
      patch = txt.get_bbox_patch()
      extent = txt.get_window_extent(renderer=renderer)
      pad = patch.get_boxstyle().pad * txt.get_fontsize() * fig.dpi / 72.0
      text_boxes.append((extent.x0 - pad, extent.x1 + pad))
    return (leg_box.x0, leg_box.x1), text_boxes

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_scatter_matrix_right_column_is_aligned_and_filled(
      self, mock_savefig, mock_close
  ):
    """Legend and the two text boxes share their edges and fill the column."""
    del mock_savefig, mock_close
    d_cols = ["tv_spend", "digital_spend"]
    frame = self._scatter_frame()
    stats = {
        d: {
            "coef": {"holiday": 0.5, "price": -0.1},
            "pvalue": {"holiday": 0.01, "price": 0.2},
            "stderr": {"holiday": 0.1, "price": 0.05},
        }
        for d in d_cols
    }
    plots.plot_cate_scatter_matrix(
        frame,
        d_cols,
        ["price"],
        ["holiday"],
        {d: f"CATE_{d} = 1.0 + 0.5 * holiday" for d in d_cols},
        "unused.png",
        stats,
    )
    fig = plt.gcf()
    fig.canvas.draw()
    (leg_x0, leg_x1), text_boxes = self._right_column_boxes(fig)
    self.assertEqual(len(text_boxes), 2)
    width_px = fig.get_figwidth() * fig.dpi
    tol = 0.004 * width_px
    # The two text boxes are equally wide and the legend spans the same
    # horizontal extent (mode='expand' on the measured text-box width).
    for x0, x1 in text_boxes:
      self.assertAlmostEqual(x0, text_boxes[0][0], delta=tol)
      self.assertAlmostEqual(x1, text_boxes[0][1], delta=tol)
      self.assertAlmostEqual(leg_x0, x0, delta=tol)
      self.assertAlmostEqual(leg_x1, x1, delta=tol)
    # No blank column: the boxes end close to the right edge of the figure.
    self.assertGreater(text_boxes[0][1], 0.96 * width_px)
    # The monospace text is larger than before (19 pt unless it had to shrink
    # to fit the height; with two treatments it must not go below 12 pt).
    ax_right = fig.axes[-1]
    self.assertGreaterEqual(ax_right.texts[0].get_fontsize(), 12)

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_response_curves_one_cell_per_treatment_in_a_column(
      self, mock_savefig, mock_close
  ):
    """One column of cells on one scale from the origin; lines, no dots."""
    del mock_savefig, mock_close
    d_cols = ["tv_spend", "digital_spend"]
    frame = self._scatter_frame()

    # tv_spend follows a tanh saturation; digital_spend stays linear.
    alpha, t_ref = 0.02, 150.0
    t_norm = frame["tv_spend"].to_numpy(dtype=float)
    f_row = np.tanh(alpha * t_norm) / np.tanh(alpha * t_ref)
    specs = {
        "tv_spend": {
            "f_row": f_row,
            "divisor_row": np.ones(len(frame)),
            "curve_fn": lambda t: np.tanh(alpha * t) / np.tanh(alpha * t_ref),
            "label": "tanh saturation",
        }
    }
    fitted = plots.plot_cate_response_curves(
        frame, d_cols, ["holiday"], "unused.png", response_specs=specs
    )
    fig = plt.gcf()
    # Several treatments: one cell per treatment plus the total, stacked in a
    # single column (no column per continuous covariate: the curves do not
    # depend on them), and the legend in the column to the right.
    cells, legend = self._assert_single_column_with_legend_beside(
        fig, len(d_cols) + 1
    )
    self.assertEqual(
        [ax.get_title() for ax in cells], ["tv_spend", "digital_spend", "Total"]
    )
    self.assertEqual(
        [ax.get_xlabel() for ax in cells],
        [
            "Treatment: tv_spend",
            "Treatment: digital_spend",
            "Total Treatment (Excl. Lags)",
        ],
    )
    for ax in cells:
      # One translucent line per binary group, no scatter; the only
      # collections are the translucent 95% prediction bands, one per group,
      # drawn beneath the lines.
      self.assertEqual(len(ax.get_lines()), 2)
      for line in ax.get_lines():
        self.assertLess(line.get_alpha(), 1.0)
      self.assertEqual(len(ax.collections), 2)
      for band in ax.collections:
        self.assertIsInstance(band, matplotlib.collections.PolyCollection)
        self.assertLess(band.get_alpha(), 0.5)
        self.assertLess(band.get_zorder(), ax.get_lines()[0].get_zorder())
    # One scale from the origin for every cell: identical limits starting at
    # zero, wide enough for the largest treatment (the total) and the highest
    # curve or band drawn anywhere.
    self.assertEqual(len({ax.get_xlim() for ax in cells}), 1)
    self.assertEqual(len({ax.get_ylim() for ax in cells}), 1)
    (x0, x1), (y0, y1) = cells[0].get_xlim(), cells[0].get_ylim()
    self.assertEqual((x0, y0), (0.0, 0.0))
    inputs = [frame[d].to_numpy() for d in d_cols]
    inputs.append(frame[d_cols].sum(axis=1).to_numpy())
    self.assertGreater(x1, max(x.max() for x in inputs))
    y_drawn = max(
        max(ln.get_ydata().max() for ln in ax.get_lines()) for ax in cells
    )
    bands = []
    for ax in cells:
      bands.extend(ax.collections)
    band_top = max(band.get_paths()[0].vertices[:, 1].max() for band in bands)
    self.assertGreater(y1, max(y_drawn, band_top))
    self.assertLess(y1, 1.2 * max(y_drawn, band_top))
    # Every curve covers its own observed treatment range, from zero.
    for ax, x_data in zip(cells, inputs):
      for line in ax.get_lines():
        self.assertEqual(line.get_xdata().min(), 0.0)
        self.assertAlmostEqual(line.get_xdata().max(), x_data.max())
    # Group colours match the dots of the scatter matrix: both charts assign
    # tab10 colours in the order the binary patterns first appear.
    cmap = plt.get_cmap("tab10")
    for i, ln in enumerate(cells[0].get_lines()):
      np.testing.assert_allclose(
          matplotlib.colors.to_rgba(ln.get_color())[:3], cmap(i)[:3]
      )
    # KPI = 1.5 * spend in the fixture, so the linear treatment recovers 1.5
    # per group and the saturated one a positive slope.
    for theta in fitted["digital_spend"].values():
      self.assertAlmostEqual(theta, 1.5, places=6)
    for theta in fitted["tv_spend"].values():
      self.assertGreater(theta, 0.0)
    # The legend names every group (same labels and first-appearance order
    # as the scatter matrix) and explains the band; the equations / stats
    # boxes of the scatter matrix are not repeated.
    legend_texts = [t.get_text().strip() for t in legend.get_texts()]
    groups = [f"holiday={v}" for v in frame["holiday"].drop_duplicates()]
    self.assertEqual(
        legend_texts,
        groups + ["95% prediction interval (rows of the group)"],
    )
    self.assertEqual(legend.get_title().get_text(), "Binary Covariates")
    self.assertEqual(sum(len(ax.texts) for ax in fig.axes), len(cells))
    self.assertIn("Response Curves", fig._suptitle.get_text())  # pylint: disable=protected-access

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_charts_of_one_treatment_have_no_total(
      self, mock_savefig, mock_close
  ):
    """One treatment: its row / cell only, the legend still in the column."""
    del mock_savefig, mock_close
    frame = self._scatter_frame()
    d_cols = ["tv_spend"]
    limits = plots.plot_cate_scatter_matrix(
        frame,
        d_cols,
        ["price"],
        ["holiday"],
        {"tv_spend": "CATE_tv_spend = 1.0"},
        "unused.png",
    )["axis_limits"]
    fig = plt.gcf()
    self._assert_texts_inside_figure(fig)
    # The total would repeat the treatment: the matrix has its row only.
    cells = [ax for ax in fig.axes if ax.get_box_aspect() == 1]
    self.assertEqual([ax.get_xlabel() for ax in cells], ["Treatment: tv_spend"])
    self.assertEqual(set(limits), {(0, 0)})

    plots.plot_cate_response_curves(frame, d_cols, ["holiday"], "unused.png")
    fig = plt.gcf()
    self._assert_texts_inside_figure(fig)
    # One cell, and the legend to its right as in the scatter matrix.
    cells, legend = self._assert_single_column_with_legend_beside(fig, 1)
    self.assertEqual([ax.get_title() for ax in cells], ["tv_spend"])
    self.assertEqual([ax.get_xlabel() for ax in cells], ["Treatment: tv_spend"])
    self.assertEqual(len(cells[0].get_lines()), 2)
    self.assertEqual(len(cells[0].collections), 2)
    groups = [f"holiday={v}" for v in frame["holiday"].drop_duplicates()]
    self.assertEqual(
        [t.get_text().strip() for t in legend.get_texts()],
        groups + ["95% prediction interval (rows of the group)"],
    )
    self.assertEqual(legend.get_title().get_text(), "Binary Covariates")

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_scatter_matrix_grid_is_never_wider_than_tall(
      self, mock_savefig, mock_close
  ):
    """Fewer treatment rows than covariates: a covariate per row instead."""
    del mock_savefig, mock_close
    frame = self._scatter_frame()
    frame["temperature"] = np.linspace(5.0, 30.0, len(frame))
    frame["competitor_price"] = np.linspace(90.0, 130.0, len(frame))
    frame["store_count"] = np.linspace(200.0, 260.0, len(frame))

    def draw(d_cols, cont_cols):
      """Draws the matrix of ``d_cols`` x ``cont_cols``.

      Args:
        d_cols: The treatment columns.
        cont_cols: The continuous covariates.

      Returns:
        ``(rows, limits, colorbars)``: the cells as drawn, row by row from the
        top and left to right; the returned ``axis_limits``; and the colorbar
        labels in the order of their cells.
      """
      limits = plots.plot_cate_scatter_matrix(
          frame,
          d_cols,
          cont_cols,
          ["holiday"],
          {d: f"CATE_{d} = 1.0" for d in d_cols},
          "unused.png",
      )["axis_limits"]
      fig = plt.gcf()
      self._assert_texts_inside_figure(fig)
      cells = [ax for ax in fig.axes if ax.get_box_aspect() == 1]
      tops = sorted(
          {round(ax.get_position().y1, 6) for ax in cells}, reverse=True
      )
      rows = [
          sorted(
              (ax for ax in cells if round(ax.get_position().y1, 6) == top),
              key=lambda ax: ax.get_position().x0,
          )
          for top in tops
      ]
      colorbars = [
          self._unwrap(ax.yaxis.label.get_text())
          for ax in self._all_axes(fig)
          if ax.yaxis.label.get_text().startswith("Covariate:")
      ]
      return rows, limits, colorbars

    def scales(ax):
      return ax.get_xlim(), ax.get_ylim()

    def titles(row):
      return [self._unwrap(ax.get_title()) for ax in row]

    # One treatment and three covariates would be one row of three cells: the
    # grid is drawn as three rows of one cell, a covariate per row, and every
    # covariate has its colorbar.
    covariates = ["price", "temperature", "competitor_price"]
    rows, limits, colorbars = draw(["tv_spend"], covariates)
    self.assertEqual([len(row) for row in rows], [1, 1, 1])
    self.assertEqual(
        [titles(row) for row in rows],
        [[f"Grouped by: {c}"] for c in covariates],
    )
    for row in rows:
      self.assertEqual(row[0].get_xlabel(), "Treatment: tv_spend")
    self.assertEqual(colorbars, [f"Covariate: {c}" for c in covariates])
    # The returned scales stay keyed by (treatment, covariate).
    self.assertEqual(set(limits), {(0, 0), (0, 1), (0, 2)})
    for j, row in enumerate(rows):
      self.assertEqual(limits[(0, j)], scales(row[0]))

    # Two treatments and their total against three covariates: three rows of
    # three cells, as many rows as columns, so a treatment keeps its row.  Only
    # the covariate of the last column has a colorbar, one per row.
    rows, limits, colorbars = draw(["tv_spend", "digital_spend"], covariates)
    self.assertEqual([len(row) for row in rows], [3, 3, 3])
    self.assertEqual(titles(rows[0]), [f"Grouped by: {c}" for c in covariates])
    self.assertEqual(
        [row[0].get_xlabel() for row in rows],
        [
            "Treatment: tv_spend",
            "Treatment: digital_spend",
            "Total Treatment (Excl. Lags)",
        ],
    )
    self.assertEqual(colorbars, ["Covariate: competitor_price"] * 3)
    self.assertEqual(limits[(1, 2)], scales(rows[1][2]))

    # A fourth covariate makes the three treatment rows fewer than the
    # columns: four rows of three cells, a covariate per row and a treatment
    # (the total last) per column.
    covariates.append("store_count")
    rows, limits, colorbars = draw(["tv_spend", "digital_spend"], covariates)
    self.assertEqual([len(row) for row in rows], [3, 3, 3, 3])
    for row, covariate in zip(rows, covariates):
      # The cells of the total carry no title.
      self.assertEqual(titles(row), [f"Grouped by: {covariate}"] * 2 + [""])
      self.assertEqual(
          [ax.get_xlabel() for ax in row],
          [
              "Treatment: tv_spend",
              "Treatment: digital_spend",
              "Total Treatment (Excl. Lags)",
          ],
      )
    self.assertEqual(colorbars, [f"Covariate: {c}" for c in covariates])
    self.assertEqual(len(limits), 12)
    self.assertEqual(limits[(1, 0)], scales(rows[0][1]))
    self.assertEqual(limits[(2, 3)], scales(rows[3][2]))

  def test_cate_suptitle_stays_above_the_titles_of_the_first_cells(self):
    """The suptitle of a tall chart starts where that of a short chart does.

    A chart of ten rows of cells is about ten times as tall as a chart of one
    row.  Its suptitle keeps the distance from the top edge, in inches, of the
    chart of one row, so it stays above the title of the first cell.
    """
    # pylint: disable=protected-access
    texts = plots._cate_cell_texts(["tv_spend"], ["price"])
    suptitle_tops_in = []
    for n_rows in (1, 6, 10):
      layout = plots._cate_matrix_figure(
          n_rows,
          1,
          2,
          [],
          [],
          "CATE Scatter Matrix: Treatment vs Incremental Effect",
          texts,
      )
      fig = layout["fig"]
      first_cell = layout["axes"][0, 0]
      plots._style_cate_cell(
          layout,
          first_cell,
          texts["x"][0],
          texts["y"][0],
          texts["title"][0],
      )
      fig.canvas.draw()
      renderer = fig.canvas.get_renderer()
      suptitle = fig._suptitle.get_window_extent(renderer=renderer)
      cell_title = first_cell.title.get_window_extent(renderer=renderer)
      self.assertGreater(suptitle.y0, cell_title.y1, n_rows)
      suptitle_tops_in.append(fig.get_figheight() - suptitle.y1 / fig.dpi)
      plt.close(fig)
    # pylint: enable=protected-access
    # One distance from the top edge, within a fiftieth of an inch, in figures
    # of about 9, 50 and 83 inches.
    np.testing.assert_allclose(
        suptitle_tops_in, suptitle_tops_in[0], atol=0.02
    )

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_response_curves_legend_takes_the_given_font_size(
      self, mock_savefig, mock_close
  ):
    """`legend_fontsize` sets the legend entries; the title is 2 pt larger."""
    del mock_savefig, mock_close
    frame = self._scatter_frame()

    def legend_sizes(d_cols, **kwargs):
      """Font sizes of the legend entries and of the legend title.

      Args:
        d_cols: The treatment columns to plot.
        **kwargs: Passed on to `plot_cate_response_curves`.

      Returns:
        ``(entry sizes, title size)``.
      """
      # No binary covariate: the legend (one group and the band) is short
      # enough for the single row of one treatment at any of these sizes.
      plots.plot_cate_response_curves(frame, d_cols, [], "unused.png", **kwargs)
      legend = plt.gcf().axes[-1].get_legend()
      return (
          {t.get_fontsize() for t in legend.get_texts()},
          legend.get_title().get_fontsize(),
      )

    # One treatment and several follow the same rule.
    for d_cols in (["tv_spend"], ["tv_spend", "digital_spend"]):
      self.assertEqual(
          legend_sizes(d_cols, legend_fontsize=13.0), ({13.0}, 15.0), d_cols
      )
      # Without a size: that of the scatter matrix's legend before shrinking.
      # pylint: disable=protected-access
      self.assertEqual(
          legend_sizes(d_cols),
          ({plots._CATE_MONO_FS}, plots._CATE_MONO_FS + 2),
          d_cols,
      )
      # pylint: enable=protected-access

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_scatter_matrix_reports_its_legend_font_size(
      self, mock_savefig, mock_close
  ):
    """The reported size is the legend's, also after the column shrank."""
    del mock_savefig, mock_close
    frame = self._scatter_frame()
    # Two treatments: with the total, three rows of cells for the column.
    d_cols = ["tv_spend", "digital_spend"]

    def reported_and_drawn(n_covariates):
      """Legend font size the scatter matrix reports and the one it drew.

      Args:
        n_covariates: Number of rows of each "P-value & Std Err" table.

      Returns:
        ``(reported size, sizes of the legend entries)``.
      """
      names = [f"covariate_{i}" for i in range(n_covariates)]
      stats = {
          d: {
              "coef": dict.fromkeys(names, 0.5),
              "pvalue": dict.fromkeys(names, 0.01),
              "stderr": dict.fromkeys(names, 0.1),
          }
          for d in d_cols
      }
      reported = plots.plot_cate_scatter_matrix(
          frame,
          d_cols,
          ["price"],
          ["holiday"],
          {d: f"CATE_{d} = 1.0" for d in d_cols},
          "unused.png",
          stats,
      )["legend_fontsize"]
      legend = plt.gcf().axes[-1].get_legend()
      return reported, {t.get_fontsize() for t in legend.get_texts()}

    # Empty tables leave the legend at its full size.
    # pylint: disable=protected-access
    reported, drawn = reported_and_drawn(0)
    self.assertEqual(reported, plots._CATE_MONO_FS)
    self.assertEqual(drawn, {plots._CATE_MONO_FS})
    # Long tables shrink the whole column, the legend included.
    reported, drawn = reported_and_drawn(20)
    self.assertLess(reported, plots._CATE_MONO_FS)
    self.assertGreater(reported, plots._CATE_MONO_MIN_FS)
    self.assertEqual(drawn, {reported})
    # pylint: enable=protected-access
    # Given that size, the response curves draw their legend equally small.
    plots.plot_cate_response_curves(
        frame, d_cols, ["holiday"], "unused.png", legend_fontsize=reported
    )
    response_legend = plt.gcf().axes[-1].get_legend()
    self.assertEqual(
        {t.get_fontsize() for t in response_legend.get_texts()}, {reported}
    )

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_response_curves_draw_every_binary_combination(
      self, mock_savefig, mock_close
  ):
    """Two binary covariates: one curve, band and legend entry per group."""
    del mock_savefig, mock_close
    rng = np.random.default_rng(3)
    frame = self._scatter_frame()
    frame["promo_flag"] = rng.integers(0, 2, len(frame))
    bin_cols = ["holiday", "promo_flag"]
    d_cols = ["tv_spend"]
    plots.plot_cate_response_curves(frame, d_cols, bin_cols, "unused.png")
    fig = plt.gcf()
    self._assert_texts_inside_figure(fig)
    cells, legend = self._assert_single_column_with_legend_beside(
        fig, len(d_cols)
    )
    n_groups = len(frame[bin_cols].drop_duplicates())
    self.assertEqual(n_groups, 4)
    self.assertEqual(len(legend.get_texts()), n_groups + 1)
    # The cell carries one response curve and one 95% band per
    # binary-covariate combination, coloured like the dots of the scatter
    # matrix (tab10 in first-appearance order).
    cmap = plt.get_cmap("tab10")
    for ax in cells:
      self.assertEqual(len(ax.get_lines()), n_groups)
      self.assertEqual(len(ax.collections), n_groups)
      for i, ln in enumerate(ax.get_lines()):
        np.testing.assert_allclose(
            matplotlib.colors.to_rgba(ln.get_color())[:3], cmap(i)[:3]
        )

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_charts_share_the_cell_size_and_fonts(
      self, mock_savefig, mock_close
  ):
    """Scatter-matrix and response-curve cells are equal squares, same fonts.

    Both charts draw their cells at ``plots._CATE_CELL_IN`` inches whatever
    their number of columns, so that the report, which scales the two pngs by
    one common factor, shows equal squares with equal font sizes.
    """
    del mock_savefig, mock_close
    # pylint: disable=protected-access
    frame = self._scatter_frame()

    def cells_of(fig):
      """The square cells of ``fig``."""
      return [ax for ax in fig.axes if ax.get_box_aspect() == 1]

    def cell_edges_in(fig):
      """(width, height) in inches of every square cell of ``fig``."""
      return [
          (
              ax.get_position().width * fig.get_figwidth(),
              ax.get_position().height * fig.get_figheight(),
          )
          for ax in cells_of(fig)
      ]

    for d_cols in (["tv_spend"], ["tv_spend", "digital_spend"]):
      matrix = plots.plot_cate_scatter_matrix(
          frame,
          d_cols,
          ["price"],
          ["holiday"],
          {d: f"CATE_{d} = 1.0" for d in d_cols},
          "unused.png",
      )
      matrix_fig = plt.gcf()
      plots.plot_cate_response_curves(
          frame,
          d_cols,
          ["holiday"],
          "unused.png",
          legend_fontsize=matrix["legend_fontsize"],
      )
      response_fig = plt.gcf()
      self.assertIsNot(matrix_fig, response_fig)
      matrix_fig.canvas.draw()
      response_fig.canvas.draw()
      matrix_cells = cell_edges_in(matrix_fig)
      response_cells = cell_edges_in(response_fig)
      # 1 covariate column x one row per treatment (and one for the total of
      # several treatments), and as many response cells.
      n_rows = len(d_cols) + (1 if len(d_cols) > 1 else 0)
      self.assertEqual(len(matrix_cells), n_rows)
      self.assertEqual(len(response_cells), n_rows)
      for width, height in matrix_cells + response_cells:
        self.assertAlmostEqual(width, plots._CATE_CELL_IN, places=2)
        self.assertAlmostEqual(height, plots._CATE_CELL_IN, places=2)
      # Same fonts: the x labels fit at the full label font in both charts
      # and the tick labels share one size.
      matrix_cell = cells_of(matrix_fig)[0]
      response_cell = cells_of(response_fig)[0]
      self.assertEqual(
          matrix_cell.xaxis.label.get_fontsize(),
          response_cell.xaxis.label.get_fontsize(),
      )
      self.assertEqual(
          matrix_cell.get_xticklabels()[0].get_fontsize(),
          response_cell.get_xticklabels()[0].get_fontsize(),
      )
      # The response curves are drawn on the layout of the scatter matrix
      # (one covariate column here).  The two pngs have one size, their cells
      # are level row by row and their legends share their left, right and
      # top edges.
      self.assertAlmostEqual(
          matrix_fig.get_figwidth(), response_fig.get_figwidth()
      )
      self.assertAlmostEqual(
          matrix_fig.get_figheight(), response_fig.get_figheight()
      )
      for matrix_cell, response_cell in zip(
          cells_of(matrix_fig), cells_of(response_fig)
      ):
        np.testing.assert_allclose(
            matrix_cell.get_position().bounds,
            response_cell.get_position().bounds,
        )
      legend_boxes = [
          fig.axes[-1].get_legend().get_window_extent(
              renderer=fig.canvas.get_renderer()
          )
          for fig in (matrix_fig, response_fig)
      ]
      tol = 0.004 * matrix_fig.get_figwidth() * matrix_fig.dpi
      self.assertAlmostEqual(legend_boxes[0].x0, legend_boxes[1].x0, delta=tol)
      self.assertAlmostEqual(legend_boxes[0].x1, legend_boxes[1].x1, delta=tol)
      self.assertAlmostEqual(legend_boxes[0].y1, legend_boxes[1].y1, delta=tol)
    # pylint: enable=protected-access

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_cate_text_column_longer_than_the_cells_runs_on_below_them(
      self, mock_savefig, mock_close
  ):
    """A figure that grows for its text column grows at its bottom only.

    At the smallest font the text column of one treatment is still longer
    than its single row of cells.  The suptitle, the cell and the top of the
    column stay where they are without the growth, and the png ends under the
    column.
    """
    del mock_close
    frame = self._scatter_frame()
    d_cols = ["tv_spend"]
    names = [f"covariate_{i}" for i in range(60)]
    stats = {
        "tv_spend": {
            "coef": dict.fromkeys(names, 0.5),
            "pvalue": dict.fromkeys(names, 0.01),
            "stderr": dict.fromkeys(names, 0.1),
        }
    }
    matrix = plots.plot_cate_scatter_matrix(
        frame,
        d_cols,
        ["price"],
        ["holiday"],
        {"tv_spend": "CATE_tv_spend = 1.0"},
        "unused.png",
        stats,
    )
    grown_fig = plt.gcf()
    # The response curves carry a short legend only: their figure keeps the
    # height of the row, which makes it the reference for the positions.
    plots.plot_cate_response_curves(
        frame,
        d_cols,
        ["holiday"],
        "unused.png",
        legend_fontsize=matrix["legend_fontsize"],
    )
    plain_fig = plt.gcf()
    # pylint: disable=protected-access
    self.assertEqual(matrix["legend_fontsize"], plots._CATE_MONO_MIN_FS)
    self.assertGreater(grown_fig.get_figheight(), plain_fig.get_figheight())
    self._assert_texts_inside_figure(grown_fig)
    self._assert_texts_inside_figure(plain_fig)

    def from_top_left_in(fig):
      """Where the suptitle, the cell and the legend sit, in inches.

      Args:
        fig: A CATE figure with one cell.

      Returns:
        ``(suptitle top, cell left, cell top, cell width, cell height, legend
        left, legend top)``, measured from the top-left corner of ``fig``.
      """
      renderer = fig.canvas.get_renderer()
      width, height = fig.get_size_inches()
      cells = [ax for ax in fig.axes if ax.get_box_aspect() == 1]
      cell = cells[0].get_position()
      legend = fig.axes[-1].get_legend().get_window_extent(renderer=renderer)
      title = fig._suptitle.get_window_extent(renderer=renderer)
      # The column starts under the suptitle.
      self.assertLess(legend.y1, title.y0)
      return (
          height - title.y1 / fig.dpi,
          cell.x0 * width,
          (1.0 - cell.y1) * height,
          cell.width * width,
          cell.height * height,
          legend.x0 / fig.dpi,
          height - legend.y1 / fig.dpi,
      )

    # Within a twentieth of an inch, in a figure that grew by several inches.
    np.testing.assert_allclose(
        from_top_left_in(grown_fig), from_top_left_in(plain_fig), atol=0.05
    )
    # The grown figure is saved from its top down to the end of the column
    # (plus a margin) rather than with the unused space under it; the other
    # one is saved whole.
    grown_save, plain_save = mock_savefig.call_args_list
    saved = grown_save.kwargs["bbox_inches"]
    self.assertIsNotNone(saved)
    stats_box = grown_fig.axes[-1].texts[1].get_window_extent(
        renderer=grown_fig.canvas.get_renderer()
    )
    self.assertEqual((saved.x0, saved.x1), (0.0, grown_fig.get_figwidth()))
    self.assertEqual(saved.y1, grown_fig.get_figheight())
    self.assertGreater(saved.y0, 0.0)
    self.assertAlmostEqual(
        saved.y0, stats_box.y0 / grown_fig.dpi - plots._CATE_TRIM_MARGIN_IN
    )
    self.assertIsNone(plain_save.kwargs["bbox_inches"])
    # pylint: enable=protected-access

  def test_cate_cell_geometry_margins_grow_with_the_wrapped_label_lines(self):
    """Every extra line of a wrapped label adds one line height to its margin.

    The top margin holds the cell titles, the bottom margin the x labels:
    each grows by ``_CATE_EXTRA_LINE_IN`` per extra line its labels wrap to,
    and the row gap by both.  The left margin never grows (it holds the full
    y-label budget already).  The base margins themselves are layout
    constants and are deliberately not pinned here.
    """
    # pylint: disable=protected-access
    short = plots._cate_cell_geometry(
        2, plots._cate_cell_texts(["tv_spend", "digital_spend"], ["price"])
    )
    self.assertEqual(short["cell_in"], plots._CATE_CELL_IN)
    # Long names: the cell title (`Grouped by: <covariate>`) and the x label
    # (`Treatment: <treatment>`) wrap to two lines each.
    _, renames = self._long_name_frame()
    texts = plots._cate_cell_texts([renames["tv_spend"]], [renames["price"]])
    cell_in = short["cell_in"]
    title, _ = plots._fit_cell_label("title", texts["title"][0], cell_in)
    x_label, _ = plots._fit_cell_label("x", texts["x"][0], cell_in)
    self.assertEqual(title.count("\n"), 1)
    self.assertEqual(x_label.count("\n"), 1)
    wrapped = plots._cate_cell_geometry(1, texts)
    extra = plots._CATE_EXTRA_LINE_IN
    self.assertAlmostEqual(wrapped["top_in"] - short["top_in"], extra)
    self.assertAlmostEqual(wrapped["bottom_in"] - short["bottom_in"], extra)
    self.assertAlmostEqual(
        wrapped["hspace"] - short["hspace"], 2 * extra / plots._CATE_CELL_IN
    )
    self.assertEqual(wrapped["left_in"], short["left_in"])
    # The response-curve chart keeps the margins of the scatter matrix, the
    # colorbar gutter included, so that its legend column starts at the same
    # distance from the cells.
    response = plots._cate_cell_geometry(
        1, plots._cate_response_cell_texts(["tv_spend", "digital_spend"])
    )
    for margin in ("left_in", "right_in", "top_in", "bottom_in"):
      self.assertEqual(response[margin], short[margin], margin)
    # pylint: enable=protected-access

  def test_response_band_is_the_95pct_range_of_row_slopes(self):
    """The band is the 2.5-97.5% range of theta_i = KPI_i / f_i times the curve."""
    # pylint: disable=protected-access
    rng = np.random.default_rng(1)
    f_row = rng.gamma(2.0, 50.0, 400)
    # Row-level CATE driven by a continuous covariate: theta_i in [1, 3].
    theta_rows = 1.0 + 2.0 * rng.uniform(size=400)
    kpi = theta_rows * f_row
    x_grid = np.linspace(0.0, 200.0, 50)
    band = plots._response_band(f_row, kpi, x_grid)
    self.assertIsNotNone(band)
    lower, upper = band
    q_lo, q_hi = np.quantile(theta_rows, [0.025, 0.975])
    np.testing.assert_allclose(lower, q_lo * x_grid, rtol=1e-9)
    np.testing.assert_allclose(upper, q_hi * x_grid, rtol=1e-9)
    # The linear fit through the origin lies inside the band.
    y_grid, theta, band_fit = plots._fit_group_response(
        f_row, kpi, None, x_grid
    )
    self.assertTrue(np.all(band_fit[0][1:] <= y_grid[1:]))
    self.assertTrue(np.all(y_grid[1:] <= band_fit[1][1:]))
    self.assertGreater(theta, q_lo)
    self.assertLess(theta, q_hi)
    # Rows without treatment (f_i = 0) carry no slope and are ignored; fewer
    # than two usable rows give no band at all.
    with_zero = plots._response_band(
        np.concatenate([f_row, [0.0]]), np.concatenate([kpi, [5.0]]), x_grid
    )
    np.testing.assert_allclose(with_zero[1], upper)
    self.assertIsNone(plots._response_band([10.0, 0.0], [15.0, 0.0], x_grid))
    # Identical slopes collapse the band onto the curve.
    flat = plots._response_band(f_row, 1.5 * f_row, x_grid)
    np.testing.assert_allclose(flat[0], flat[1])
    np.testing.assert_allclose(flat[0], 1.5 * x_grid)
    # pylint: enable=protected-access

  @mock.patch("matplotlib.pyplot.close")
  @mock.patch("matplotlib.pyplot.savefig")
  def test_plot_alpha_profile_grid_panel_and_final_curve(
      self, mock_savefig, mock_close
  ):
    """`grid_result` fills the grid-construction panel and names FINAL."""
    del mock_savefig, mock_close
    rng = np.random.default_rng(0)
    t_values = np.concatenate([np.zeros(10), rng.gamma(2.0, 20.0, 190)])
    alphas = np.array([0.01, 0.02, 0.05])
    grid = mock.Mock()
    grid.alphas = alphas
    grid.t_half = np.arctanh(0.5) / alphas
    grid.q50 = float(np.median(t_values[t_values > 0]))
    grid.q95 = float(np.quantile(t_values[t_values > 0], 0.95))
    grid.c_min, grid.c_max = 0.25, 4.0
    grid.mode, grid.extensions, grid.coord_kind = "auto", 0, "t_half"
    result = mock.Mock()
    result.family = "tanh"
    result.grid = grid
    result.t_values = t_values
    result.t_ref = grid.q95
    result.t_ref_quantile = 0.95
    result.grid_edge_hit = "none"
    result.alpha_hat = 0.02
    result.alpha_hat_estimated = 0.02
    result.selected_family = None  # linear decision -> identity is FINAL
    result.decision_reason = "1se_fail"
    result.fallback_half_saturation_used = False
    result.grid_variable = "T_1/2"

    plots.plot_alpha_profile(
        alpha_grid=alphas,
        mean_loss=[0.9, 0.7, 0.8],
        per_seed_loss=[[0.9, 0.7, 0.8]],
        per_seed_alpha=[0.02],
        alpha_hat=0.02,
        one_se_set=[False, True, False],
        out_path="/tmp/alpha_profile.png",
        title="Test",
        family="tanh",
        t_normalized=t_values,
        stats_dict={"alpha_hat": 0.02},
        t_ref=grid.q95,
        grid_result=result,
    )
    fig = plt.gcf()
    titles = [ax.get_title() for ax in fig.axes]
    grid_ax = fig.axes[titles.index("Grid construction")]
    # Histogram bars and the q50 / q95 / grid-point lines were drawn.
    self.assertTrue(grid_ax.patches)
    self.assertEqual(grid_ax.get_xscale(), "log")
    legend_texts = [t.get_text() for t in grid_ax.get_legend().get_texts()]
    self.assertTrue(any("= T_ref" in t for t in legend_texts), legend_texts)
    self.assertTrue(any("grid points" in t for t in legend_texts), legend_texts)
    curve_ax = fig.axes[
        titles.index("Fitted saturation curve (normalized through (T_ref, 1))")
    ]
    lines = {ln.get_label(): ln for ln in curve_ax.get_lines()}
    labels = list(lines)
    self.assertTrue(any(lbl.startswith("FINAL: identity") for lbl in labels))
    self.assertTrue(any("NOT adopted" in lbl for lbl in labels))
    self.assertTrue(any(lbl.startswith("grid min alpha") for lbl in labels))
    # Colour scheme: red is reserved for FINAL and for the (T_ref, 1) dot, the
    # estimate that was not adopted stays dark green dashed, and the grid
    # shapes form a light-to-dark purple gradation (three distinct colours).
    final = next(ln for lbl, ln in lines.items() if lbl.startswith("FINAL"))
    self.assertEqual(final.get_color(), "red")
    self.assertEqual(final.get_linewidth(), 3)
    marker = next(ln for lbl, ln in lines.items() if lbl.startswith("(T_ref"))
    self.assertEqual(marker.get_color(), "red")
    self.assertEqual(marker.get_marker(), "o")
    rejected = next(ln for lbl, ln in lines.items() if "NOT adopted" in lbl)
    self.assertEqual(rejected.get_color(), "darkgreen")
    self.assertEqual(rejected.get_linestyle(), "--")
    shapes = [
        ln
        for lbl, ln in lines.items()
        if lbl.startswith(("grid min", "grid median", "grid max"))
    ]
    self.assertEqual(len(shapes), 3)
    self.assertEqual(len({ln.get_color() for ln in shapes}), 3)
    for ln in shapes:
      self.assertNotEqual(ln.get_color(), "red")
    footnotes = [t.get_text() for t in fig.texts if "Notes" in t.get_text()]
    # The block is wrapped to the figure width: compare without line breaks.
    footnote = " ".join(footnotes[0].split())
    self.assertIn("Grid construction", footnote)
    self.assertIn("FINAL curve used by Phases 1-4", footnote)
    self.assertIn("thick red = the FINAL curve", footnote)
    self.assertIn("red dot = (T_ref, 1)", footnote)


class ReportTextConversionTest(unittest.TestCase):
  """How ``html_extraction`` writes a name from the data into the report."""

  # pylint: disable=protected-access

  def test_html_text_and_attribute_value(self):
    self.assertEqual(
        html_extraction._esc("a<b & \"c\" 'd'"),
        "a&lt;b &amp; &quot;c&quot; &#x27;d&#x27;",
    )
    self.assertEqual(html_extraction._esc(12.5), "12.5")

  def test_argument_of_an_inline_handler(self):
    name = "it's \"x\" \\ </a>"
    argument = html_extraction._js_arg(name)
    # No character that ends the attribute or starts an element is left ...
    for char in "\"'<>":
      self.assertNotIn(char, argument)
    # ... and the browser reads the attribute back as the string literal.
    self.assertEqual(json.loads(html_lib.unescape(argument)), name)

  def test_json_inside_the_script_block(self):
    value = {"geo": "</script><!-- a & b -->"}
    text = html_extraction._json_for_script(value)
    for char in "<>&":
      self.assertNotIn(char, text)
    self.assertEqual(json.loads(text), value)

  # pylint: enable=protected-access


class ReportFilenameTest(unittest.TestCase):
  """The report is named ``<treatment>_<outcome>_<family>.html``."""

  def _name(self, treatments, outcome, family):
    # pylint: disable=protected-access
    return html_extraction._report_filename(treatments, outcome, family)
    # pylint: enable=protected-access

  def test_single_treatment_with_family(self):
    self.assertEqual(
        self._name(["tv_spend"], "sales", "power"),
        "tv_spend_sales_power.html",
    )

  def test_multiple_treatments_joined_with_hyphen(self):
    self.assertEqual(
        self._name(["tv_spend", "digital_spend"], "sales", "exp"),
        "tv_spend-digital_spend_sales_exp.html",
    )

  def test_family_segment_dropped_when_unset(self):
    self.assertEqual(
        self._name(["tv_spend"], "sales", None),
        "tv_spend_sales.html",
    )

  def test_unsafe_characters_are_sanitized(self):
    self.assertEqual(
        self._name(["tv spend/eu"], "net sales", "log"),
        "tv_spend_eu_net_sales_log.html",
    )

  def test_falls_back_when_nothing_usable(self):
    self.assertEqual(self._name([], "", None), "report.html")


class GenerateHtmlReportTest(unittest.TestCase):
  """``generate_html_report`` builds a self-contained HTML report."""

  def _write_run(self, tmp, metadata):
    """Writes ``metadata`` and the two consolidated CSVs the report needs."""
    with open(os.path.join(tmp, "metadata.json"), "w") as f:
      json.dump(metadata, f)
    step4 = os.path.join(tmp, "step4_consolidated_results")
    os.makedirs(step4, exist_ok=True)
    pd.DataFrame({
        "date": ["2023-01-01", "2023-01-08"],
        "sales": [100.0, 120.0],
        "tv_spend": [10.0, 15.0],
        "estimated_incremental_KPI_tv_spend": [20.0, 30.0],
    }).to_csv(os.path.join(step4, "consolidated_1a_full_df.csv"), index=False)
    pd.DataFrame({
        "treatment_col": ["tv_spend", "Total"],
        "model_group": ["lgbm_lgbm_5_2_5_0", ""],
        "total_input": [25.0, 25.0],
        "total_estimated_incremental_KPI": [50.0, 50.0],
        "total_estimated_roi": [2.0, 2.0],
    }).to_csv(os.path.join(step4, "consolidated_3b_summary.csv"), index=False)

  @staticmethod
  def _header_block(html):
    """The ``<div class="header-bg">...</div>`` section of the HTML report."""
    start = html.index('<div class="header-bg">')
    end = min(
        html.find(marker, start)
        for marker in ('<div class="tab-footnote">', '<div class="tab-buttons')
        if html.find(marker, start) != -1
    )
    return html[start:end]

  @classmethod
  def _header_rows(cls, html):
    """The ``<strong>label:</strong> value`` rows of the header box, in order.

    Args:
      html: The HTML report.

    Returns:
      ``(label, value)`` of every row as the reader sees them (character
      references such as ``&gt;`` decoded).
    """
    rows = re.findall(
        r"<strong>([^<]+):</strong> ([^<]*?) ?(?:<br>|\n)",
        cls._header_block(html),
    )
    return [
        (html_lib.unescape(label), html_lib.unescape(value))
        for label, value in rows
    ]

  @classmethod
  def _header_lines(cls, html):
    """The rows of the header box as the reader sees them.

    Args:
      html: The HTML report.

    Returns:
      The text of every row (tags removed, character references decoded,
      spaces collapsed), in order.
    """
    lines = []
    for row in re.split(r"<br>|</div>", cls._header_block(html)):
      text = " ".join(re.sub(r"<[^>]+>", "", row).split())
      if text:
        lines.append(html_lib.unescape(text))
    return lines

  @staticmethod
  def _tab_buttons_and_divs(html):
    """Returns ``(button_ids, button_labels, div_ids)`` in report order."""
    button_ids, button_labels = [], []
    for match in re.finditer(
        r'<button class="tab-button[^"]*" onclick="openTab\(event,'
        r' ([^)]+)\)">([^<]+)</button>',
        html,
    ):
      raw_arg = html_lib.unescape(match.group(1)).strip()
      button_ids.append(json.loads(raw_arg))
      button_labels.append(html_lib.unescape(match.group(2)))
    div_ids = [
        html_lib.unescape(value)
        for value in re.findall(
            r'<div id="([^"]*)" class="tab-content"', html
        )
    ]
    return button_ids, button_labels, div_ids

  @staticmethod
  def _footnote_text(html):
    """Plain text of the omitted-tabs footnote, or None when absent."""
    match = re.search(
        r'<div class="tab-footnote">(.*?)</div>', html, re.DOTALL
    )
    if match is None:
      return None
    text = re.sub(r"<[^>]+>", "", match.group(1))
    return " ".join(html_lib.unescape(text).split())

  def test_generates_report_without_ai_assistant_tab(self):
    """Generates the HTML report without any AI Assistant elements."""
    with tempfile.TemporaryDirectory() as tmp:
      self._write_run(
          tmp,
          {
              "treatment_cols": ["tv_spend"],
              "outcome_col": "sales",
              "treatment_types": {"tv_spend": "spend"},
              "x_cols_list": [["price"]],
              "date_col": "date",
          },
      )

      report_path = html_extraction.generate_html_report(tmp)
      self.assertEqual(
          os.path.basename(report_path), "tv_spend_sales.html"
      )
      with open(report_path, encoding="utf-8") as f:
        html = f.read()
      self.assertIn("tab_001_total", html)
      self.assertNotIn("tab_ai_assistant", html)
      self.assertNotIn("AI Assistant", html)
      # Header without a saturation family: no Phase 0, the treatment is
      # linear.  The two rows sit between CATE Intercept and Simple
      # Optimization.
      labels = [label for label, _ in self._header_rows(html)]
      self.assertEqual(
          labels[labels.index("CATE Intercept") :],
          ["CATE Intercept", "Selected family", "Decision",
           "Simple Optimization"],
      )
      rows = dict(self._header_rows(html))
      self.assertEqual(
          rows["Selected family"], "None (no saturation family configured)"
      )
      self.assertEqual(rows["Decision"], "linear")
      self.assertEqual(rows["Simple Optimization"], "n/a")

  def test_optimization_statistics_print_no_negative_zero(self):
    """The report script holds the rule that prints a rounded "-0" as "0"."""
    with tempfile.TemporaryDirectory() as tmp:
      self._write_run(
          tmp,
          {
              "treatment_cols": ["tv_spend"],
              "outcome_col": "sales",
              "treatment_types": {"tv_spend": "spend"},
              "x_cols_list": [["price"]],
              "date_col": "date",
          },
      )
      report_path = html_extraction.generate_html_report(tmp)
      with open(report_path, encoding="utf-8") as f:
        html = f.read()
    # `Unspent budget` is `budget - allocated_cost`.  Rounding can leave it at
    # -5.8e-11, which the number formatter of the browser prints as "-0".  The
    # test has no browser, so it checks that the report carries the rule.
    self.assertIn('return text === "-0" ? "0" : text;', html)

  def _html_of_run(self, metadata, summary=True):
    """Renders a run with ``metadata`` and returns the report.

    Args:
      metadata: The content of ``metadata.json``.
      summary: Whether the run has its summary CSV.

    Returns:
      The HTML report.
    """
    with tempfile.TemporaryDirectory() as tmp:
      self._write_run(tmp, metadata)
      if not summary:
        os.remove(os.path.join(tmp, pipeline_io.SUMMARY_FILE))
      report_path = html_extraction.generate_html_report(tmp)
      with open(report_path, encoding="utf-8") as f:
        return f.read()

  def test_ground_truth_metrics_come_from_the_metadata_without_a_summary(self):
    """Without the summary CSV the page shows the metrics of metadata.json."""
    metadata = {
        "treatment_cols": ["tv_spend"],
        "outcome_col": "sales",
        "treatment_types": {"tv_spend": "spend"},
        "x_cols_list": [["price"]],
        "date_col": "date",
        "ground_truth_existence": True,
    }
    total = {"SMAPE": 12.5, "R_squared": 0.8, "MAE": 3.0, "RMSE": 4.0}
    by_scope = {"total": total, "geo:East": {**total, "SMAPE": 20.0}}

    def embedded(**changed):
      html = self._html_of_run({**metadata, **changed}, summary=False)
      return json.loads(re.search(r"const gtMetrics = (.*);\n", html).group(1))

    # The pipeline writes the metrics of the total: shown for the total.
    self.assertEqual(embedded(ground_truth_metrics=total), {"total": total})
    # Metrics that are keyed by scope already are shown under their scopes.
    self.assertEqual(embedded(ground_truth_metrics=by_scope), by_scope)
    # A run without ground truth shows none.
    self.assertEqual(
        embedded(ground_truth_existence=False, ground_truth_metrics=total), {}
    )

  @staticmethod
  def _selector_entries(html, selector_id):
    """The ``(value, label)`` pairs of a selector, or None without it."""
    selector = re.search(
        rf'<select id="{re.escape(selector_id)}"[^>]*>(.*?)</select>',
        html,
        re.DOTALL,
    )
    if selector is None:
      return None
    return re.findall(
        r"<option value='([^']*)'>([^<]*)</option>", selector.group(1)
    )

  def test_sensitivity_tab_lists_the_scopes_of_sensitivity_scope(self):
    """``sensitivity_scope`` decides the entries of the second selector."""
    metadata = {
        "treatment_cols": ["tv_spend"],
        "outcome_col": "sales",
        "treatment_types": {"tv_spend": "spend"},
        "x_cols_list": [["price"]],
        "date_col": "date",
        "geo_col": "region",
        "geos": ["East", "West"],
        "item_col": "product",
        "items": ["tea"],
        "run_sensitivity": True,
    }

    def entries(sensitivity_scope):
      html = self._html_of_run(
          {**metadata, "sensitivity_scope": sensitivity_scope}
      )
      return self._selector_entries(html, "sel_006_dim")

    self.assertEqual(
        entries(["total", "geo"]),
        [
            ("total", "Total"),
            ("geo:East", "geo:East"),
            ("geo:West", "geo:West"),
        ],
    )
    self.assertEqual(
        entries(["geo", "item"]),
        [
            ("geo:East", "geo:East"),
            ("geo:West", "geo:West"),
            ("item:tea", "item:tea"),
        ],
    )
    # Only the total was analysed: the tab has no second selector.
    self.assertIsNone(entries(["total"]))

  def test_optimization_tab_selector_lists_the_geos_and_the_items(self):
    """The selector of the optimization tab offers every geo and item."""
    html = self._html_of_run({
        "treatment_cols": ["tv_spend"],
        "outcome_col": "sales",
        "treatment_types": {"tv_spend": "spend"},
        "x_cols_list": [["price"]],
        "date_col": "date",
        "geo_col": "region",
        "geos": ["East", "West"],
        "item_col": "product",
        "items": ["tea"],
    })

    self.assertEqual(
        self._selector_entries(html, "sel_007_dim"),
        [
            ("total", "Total"),
            ("geo:East", "geo:East"),
            ("geo:West", "geo:West"),
            ("item:tea", "item:tea"),
        ],
    )

  def test_roi_by_geo_tab_selector_lists_the_total_and_the_months(self):
    """A non-spend treatment with geos gets a selector of the 12 months."""
    html = self._html_of_run({
        "treatment_cols": ["discount"],
        "outcome_col": "sales",
        "treatment_types": {"discount": "percentage"},
        "treatment_spend_cols": {"discount": "discount_cost"},
        "x_cols_list": [["price"]],
        "date_col": "date",
        "geo_col": "region",
        "geos": ["East", "West"],
    })

    self.assertEqual(
        self._selector_entries(html, "sel_discount_004_month"),
        [("total", "Total")]
        + [(f"month:{month}", f"month:{month}") for month in range(1, 13)],
    )

  def _header_rows_of_run(self, metadata):
    """Renders a run with ``metadata`` and returns its header rows as a dict."""
    with tempfile.TemporaryDirectory() as tmp:
      self._write_run(tmp, metadata)
      report_path = html_extraction.generate_html_report(tmp)
      with open(report_path, encoding="utf-8") as f:
        return dict(self._header_rows(f.read()))

  def test_header_reports_phase0_family_and_decision(self):
    """Saturation run: the configured family, the 1-SE decision per treatment."""
    base = {
        "treatment_cols": ["tv_spend"],
        "outcome_col": "sales",
        "treatment_types": {"tv_spend": "spend"},
        "x_cols_list": [["price"]],
        "date_col": "date",
        "saturation_family": "tanh",
        "simple_optimization": False,
    }
    # One treatment: the bare values.  `Selected family` is the family the
    # user configured; the family Phase 0 adopted is part of the decision.
    rows = self._header_rows_of_run({
        **base,
        "saturation_selected_family": {"tv_spend": "tanh"},
        "saturation_phase0": {
            "tv_spend": {
                "decision": "saturation",
                "selected_family": "tanh",
                "alpha_hat": 0.02,
            }
        },
    })
    self.assertEqual(rows["Selected family"], "tanh")
    self.assertEqual(rows["Decision"], "saturation (tanh)")
    # Older metadata without the user's selection: the final decision only.
    self.assertEqual(
        rows["Simple Optimization"],
        "user selection: n/a (older metadata) | final decision: False",
    )
    # Several treatments: one entry per treatment, in pipeline order; a
    # treatment kept linear by the 1-SE test shows `linear`.
    rows = self._header_rows_of_run({
        **base,
        "treatment_cols": ["tv_spend", "digital_spend"],
        "treatment_types": {"tv_spend": "spend", "digital_spend": "spend"},
        "saturation_selected_family": {
            "tv_spend": "tanh",
            "digital_spend": None,
        },
        "saturation_phase0": {
            "tv_spend": {"decision": "saturation", "selected_family": "tanh"},
            "digital_spend": {"decision": "linear", "selected_family": None},
        },
    })
    self.assertEqual(rows["Selected family"], "tanh")
    self.assertEqual(
        rows["Decision"], "tv_spend: saturation (tanh), digital_spend: linear"
    )
    # A family configured but no Phase 0 record (older metadata): the
    # configured family is still known, the decision is not.
    rows = self._header_rows_of_run(base)
    self.assertEqual(rows["Selected family"], "tanh")
    self.assertEqual(rows["Decision"], "n/a")

  def test_header_simple_optimization_shows_selection_and_fallback(self):
    """User selection and final decision: derived, linear fallback."""
    base = {
        "treatment_cols": ["tv_spend"],
        "outcome_col": "sales",
        "treatment_types": {"tv_spend": "spend"},
        "x_cols_list": [["price"]],
        "date_col": "date",
        "saturation_family": "tanh",
    }
    # Not set (derived False) and no fallback: the simple optimizer did not
    # run.
    rows = self._header_rows_of_run({
        **base,
        "simple_optimization": False,
        "simple_optimization_requested": None,
        "simple_optimization_derived": False,
    })
    self.assertEqual(
        rows["Simple Optimization"],
        "user selection: not set (default False: a saturation family is"
        " configured) | final decision: False",
    )
    # Explicit False, Phase 0 selected linear: the simple optimizer ran, so
    # the final decision is True and the reason is named.
    rows = self._header_rows_of_run({
        **base,
        "simple_optimization": False,
        "simple_optimization_requested": False,
        "simple_optimization_derived": False,
        "saturation_phase0": {
            "tv_spend": {"decision": "linear", "selected_family": None}
        },
        "phase4_optimization": {
            "tv_spend": {"phase4_fallback_to_linear": True}
        },
    })
    self.assertEqual(
        rows["Simple Optimization"],
        "user selection: False | final decision: True (linear fallback:"
        " Phase 0 selected linear for tv_spend)",
    )
    # Two treatments, one fell back: the decision is listed per treatment.
    rows = self._header_rows_of_run({
        **base,
        "treatment_cols": ["tv_spend", "radio_spend"],
        "treatment_types": {"tv_spend": "spend", "radio_spend": "spend"},
        "simple_optimization": False,
        "simple_optimization_requested": False,
        "simple_optimization_derived": False,
        "phase4_optimization": {
            "tv_spend": {"phase4_fallback_to_linear": False},
            "radio_spend": {"phase4_fallback_to_linear": True},
        },
    })
    self.assertEqual(
        rows["Simple Optimization"],
        "user selection: False | final decision: tv_spend: False,"
        " radio_spend: True (linear fallback: Phase 0 selected linear for"
        " radio_spend)",
    )
    # A treatment without a Phase 4 record (its optimization was skipped)
    # keeps the value in force and is still listed, in `treatment_cols`
    # order.
    rows = self._header_rows_of_run({
        **base,
        "treatment_cols": ["tv_spend", "radio_spend"],
        "treatment_types": {"tv_spend": "spend", "radio_spend": "spend"},
        "simple_optimization": False,
        "simple_optimization_requested": False,
        "simple_optimization_derived": False,
        "phase4_optimization": {
            "tv_spend": {"phase4_fallback_to_linear": True}
        },
    })
    self.assertEqual(
        rows["Simple Optimization"],
        "user selection: False | final decision: tv_spend: True,"
        " radio_spend: False (linear fallback: Phase 0 selected linear for"
        " tv_spend)",
    )
    # Explicit True.
    rows = self._header_rows_of_run({
        **base,
        "simple_optimization": True,
        "simple_optimization_requested": True,
        "simple_optimization_derived": True,
    })
    self.assertEqual(
        rows["Simple Optimization"],
        "user selection: True | final decision: True",
    )
    # Not set without a saturation family: derived True.
    rows = self._header_rows_of_run({
        **base,
        "saturation_family": None,
        "simple_optimization": True,
        "simple_optimization_requested": None,
        "simple_optimization_derived": True,
    })
    self.assertEqual(
        rows["Simple Optimization"],
        "user selection: not set (default True: no saturation family)"
        " | final decision: True",
    )

  def _header_lines_with_default_cate_settings(self, treatments, **metadata):
    """Header rows of a run whose treatments use the default CATE settings.

    The summary CSV has the columns the pipeline writes: one row per treatment
    and a `Total` row without CATE settings.

    Args:
      treatments: The treatment columns of the run.
      **metadata: Entries of ``metadata.json`` that replace the default ones
        (every treatment is a `spend` treatment by default).

    Returns:
      The rows of the header box as text, in order.
    """
    n = len(treatments)
    summary = pd.DataFrame({
        "Channel": list(treatments) + ["Total"],
        "Model Group": ["lgbm_lgbm_5_2_5_1"] * n + ["-"],
        "covariates_for_cate": ["['price']"] * n + ["-"],
        "cate_structure": ["auto_additive"] * n + ["-"],
        "cate_df": [3.0] * n + [np.nan],
        "cate_degree": [2.0] * n + [np.nan],
        "cate_intercept": [0.0] * n + [np.nan],
        "total_input": [25.0] * (n + 1),
        "total_estimated_incremental_KPI": [50.0] * (n + 1),
        "total_estimated_roi": [2.0] * (n + 1),
    })
    with tempfile.TemporaryDirectory() as tmp:
      self._write_run(
          tmp,
          {
              "treatment_cols": list(treatments),
              "outcome_col": "sales",
              "treatment_types": dict.fromkeys(treatments, "spend"),
              "x_cols_list": [["price"]] * n,
              "date_col": "date",
              **metadata,
          },
      )
      summary.to_csv(
          os.path.join(
              tmp, "step4_consolidated_results", "consolidated_3b_summary.csv"
          ),
          index=False,
      )
      report_path = html_extraction.generate_html_report(tmp)
      with open(report_path, encoding="utf-8") as f:
        return self._header_lines(f.read())

  def test_header_shows_the_cate_settings_on_one_row(self):
    """`CATE Structure`, `DF`, `Degree` and `Intercept` share one row."""
    lines = self._header_lines_with_default_cate_settings(["tv_spend"])
    cate_row = (
        "CATE Structure: auto_additive, CATE DF: 3.0, CATE Degree: 2.0,"
        " CATE Intercept: 0.0"
    )
    self.assertIn(cate_row, lines)
    # The row sits between the covariates of the CATE and the Phase 0 rows.
    position = lines.index(cate_row)
    self.assertEqual(lines[position - 1], "Covariates for CATE: ['price']")
    self.assertEqual(
        lines[position + 1],
        "Selected family: None (no saturation family configured)",
    )
    # Several treatments: every setting lists one value per treatment.
    lines = self._header_lines_with_default_cate_settings(
        ["tv_spend", "radio_spend"]
    )
    self.assertIn(
        "CATE Structure: auto_additive, auto_additive, CATE DF: 3.0, 3.0,"
        " CATE Degree: 2.0, 2.0, CATE Intercept: 0.0, 0.0",
        lines,
    )

  def test_header_counts_the_roi_of_non_spend_treatments_on_their_spend(self):
    """Without a spend treatment the ROI is the KPI per treatment spend."""
    # A spend treatment is the money: the totals of the summary as they are.
    lines = self._header_lines_with_default_cate_settings(["tv_spend"])
    self.assertEqual(lines[0], "Input: 25 | Incremental KPI: 50 | ROI: 2.00")
    # A discount rate is not money: the total of its cost column is the spend.
    lines = self._header_lines_with_default_cate_settings(
        ["discount"],
        treatment_types={"discount": "percentage"},
        treatment_spend_cols={"discount": "discount_cost"},
        treatment_spend_totals={"discount": 200.0},
    )
    self.assertEqual(
        lines[0],
        "Input (treatment): 25 | Input (treatment spend): 200 | Incremental"
        " KPI: 50 | ROI (incremental KPI / treatment spend): 0.25",
    )

  def test_linear_fallback_notice_has_the_key_of_its_optimization_tab(self):
    """The notice is under "main" for a spend treatment, else its name."""
    notice = {
        "phase4_fallback_to_linear": True,
        "phase4_fallback_reason": (
            "saturation was not identified; falling back to linear"
            " optimization"
        ),
    }

    def embedded(treatment, treatment_type, record):
      html = self._html_of_run({
          "treatment_cols": [treatment],
          "outcome_col": "sales",
          "treatment_types": {treatment: treatment_type},
          "treatment_spend_cols": {treatment: f"{treatment}_cost"},
          "x_cols_list": [["price"]],
          "date_col": "date",
          "saturation_family": "tanh",
          "phase4_optimization": {treatment: record},
      })
      return json.loads(
          re.search(r"const phase4Fallback = (.*);\n", html).group(1)
      )

    # The optimization tab of the spend treatments reads the key "main"; the
    # tab of a non-spend treatment reads the name of the treatment.
    self.assertEqual(embedded("tv_spend", "spend", notice), {"main": notice})
    self.assertEqual(
        embedded("discount", "percentage", notice), {"discount": notice}
    )
    # No fallback, no notice.
    self.assertEqual(
        embedded("tv_spend", "spend", {"phase4_fallback_to_linear": False}), {}
    )

  def test_header_names_the_price_benchmark_and_investment(self):
    """A price treatment shows its benchmark and how its spend column arose."""
    base = {
        "treatment_cols": ["tv_spend"],
        "outcome_col": "sales",
        "treatment_types": {"tv_spend": "price"},
        "treatment_spend_cols": {"tv_spend": "tv_spend_investment"},
        "x_cols_list": [["price"]],
        "date_col": "date",
    }
    record = {
        "benchmark": {
            "method": "rolling_max",
            "percentile": None,
            "window": "26W",
            "column": None,
            "value": None,
            "description": "rolling_max(window=26W)",
        },
        "benchmark_resolution": "explicit",
        "cost_source": "auto",
        "cost_column": "tv_spend_investment",
        "cost_input_column": "sales",
        "cost_formula": "sales / tv_price * max(tv_spend, 0)",
    }
    # rolling_max with its window; the investment computed from the
    # benchmark because no treatment_spend_cols entry was given.
    rows = self._header_rows_of_run(
        {**base, "price_benchmarks": {"tv_spend": record}}
    )
    self.assertEqual(
        rows["Treatment Types"],
        "tv_spend: price (benchmark: rolling_max, window: 26W)",
    )
    self.assertEqual(
        rows["Treatment Spend Col(s)"],
        "tv_spend: tv_spend_investment (not specified; computed from the"
        " benchmark: sales / tv_price * max(tv_spend, 0))",
    )
    # An automatic q_100 and a caller's cost column.
    rows = self._header_rows_of_run({
        **base,
        "price_benchmarks": {
            "tv_spend": {
                **record,
                "benchmark": {
                    "method": "quantile",
                    "percentile": 100,
                    "description": "q_100",
                },
                "benchmark_resolution": "auto",
                "cost_source": "user",
                "cost_input_column": "Cost",
                "cost_formula": "Cost where tv_spend > 0, else 0",
            }
        },
    })
    self.assertEqual(
        rows["Treatment Types"],
        "tv_spend: price (benchmark: q_100, automatic)",
    )
    self.assertEqual(
        rows["Treatment Spend Col(s)"],
        "tv_spend: tv_spend_investment (from treatment_spend_cols 'Cost':"
        " Cost where tv_spend > 0, else 0)",
    )
    # Older metadata without the record, and non-price treatments: unchanged.
    rows = self._header_rows_of_run(base)
    self.assertEqual(rows["Treatment Types"], "tv_spend: price")
    self.assertEqual(
        rows["Treatment Spend Col(s)"], "tv_spend: tv_spend_investment"
    )
    # The remaining benchmark kinds: a column, a constant and `as_is`.
    # pylint: disable=protected-access
    for benchmark, expected in (
        ({"method": "column", "column": "list_price"},
         " (benchmark: column 'list_price')"),
        ({"method": "constant", "value": 100.0},
         " (benchmark: constant 100)"),
        ({"method": "as_is"},
         " (benchmark: as_is, the column is a gap already)"),
    ):
      self.assertEqual(
          html_extraction._price_type_suffix(
              "price",
              {**record, "benchmark": benchmark, "benchmark_resolution": "x"},
          ),
          expected,
      )
    self.assertEqual(html_extraction._price_type_suffix("spend", record), "")
    # No investment column (`cost_source` = none): nothing to append.
    self.assertEqual(
        html_extraction._price_investment_suffix(
            {**record, "cost_source": "none", "cost_column": None}
        ),
        "",
    )

  def _cate_tab(self, treatments):
    """Renders a run whose two CATE pngs are 400 and 300 pixels wide.

    Args:
      treatments: The treatment columns of the run.

    Returns:
      ``(tab, html)``: the HTML of the `004_cate` tab and of the whole report.
    """
    with tempfile.TemporaryDirectory() as tmp:
      self._write_run(
          tmp,
          {
              "treatment_cols": list(treatments),
              "outcome_col": "sales",
              "treatment_types": dict.fromkeys(treatments, "spend"),
              "x_cols_list": [["price"]] * len(treatments),
              "date_col": "date",
          },
      )
      cate_dir = os.path.join(
          tmp, "step4_consolidated_results", "graph", "004_cate"
      )
      os.makedirs(cate_dir, exist_ok=True)
      for name, width in (
          ("cate_scatter_matrix.png", 400),
          ("cate_response_curves.png", 300),
      ):
        fig = plt.figure(figsize=(width / 100.0, 1.0), dpi=100)
        fig.savefig(os.path.join(cate_dir, name), dpi=100)
        plt.close(fig)
      report_path = html_extraction.generate_html_report(tmp)
      with open(report_path, encoding="utf-8") as f:
        html = f.read()
    start = html.index('id="tab_004_cate"')
    end = html.index('id="tab_005_prior"', start)
    return html[start:end], html

  def test_cate_images_share_one_scale(self):
    """The narrower CATE png gets a proportional width, the wider 100%."""
    for treatments in (["tv_spend"], ["tv_spend", "radio_spend"]):
      tab, _ = self._cate_tab(treatments)
      styles = re.findall(r'<img class="chart-img" style="([^"]+)"', tab)
      self.assertEqual(styles, ["width: 100.00%", "width: 75.00%"], treatments)

  def test_cate_charts_sit_in_tiles_of_one_width(self):
    """A tile per chart, side by side, whatever the number of treatments."""
    for treatments in (["tv_spend"], ["tv_spend", "radio_spend"]):
      tab, html = self._cate_tab(treatments)
      self.assertEqual(tab.count('<div class="cate-tiles">'), 1, treatments)
      # The scatter matrix (the 400-pixel png, shown at 100%) and the response
      # curves each are the only content of a tile; no chart is left outside.
      tiles = re.findall(r'<div class="cate-tile">(.*?)</div>', tab)
      self.assertEqual(len(tiles), 2, treatments)
      for tile, width in zip(tiles, ("100.00%", "75.00%")):
        self.assertTrue(
            tile.startswith(f'<img class="chart-img" style="width: {width}"'),
            tile[:80],
        )
        # A png that fails to load hides its tile, not only itself.
        self.assertIn("onerror=\"this.parentNode.style.display='none'\"", tile)
      self.assertEqual(tab.count("<img "), 2, treatments)
    # The style sheet puts the two tiles in a row and makes them equally wide:
    # they take equal shares of the row, border included, whatever the widths
    # of their pngs, and a tile is as tall as its own chart (a short chart
    # next to a tall one does not get a frame as tall as the tall one).
    css = html[html.index("<style>") : html.index("</style>")]
    self.assertRegex(
        css,
        r"\.cate-tiles \{[^}]*display: flex;[^}]*align-items: flex-start;",
    )
    self.assertRegex(
        css,
        r"\.cate-tile \{[^}]*flex: 1 1 0;[^}]*min-width: 0;"
        r"[^}]*box-sizing: border-box;",
    )
    self.assertRegex(css, r"\.cate-tile \.chart-img \{[^}]*display: block;")

  def test_png_width_and_cate_image_widths(self):
    """The PNG width comes from the header; missing files fall back."""
    # pylint: disable=protected-access
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, "a.png")
      fig = plt.figure(figsize=(2.5, 1.0), dpi=100)
      fig.savefig(path, dpi=100)
      plt.close(fig)
      self.assertEqual(html_extraction._png_width(path), 250)
      missing = os.path.join(tmp, "missing.png")
      self.assertIsNone(html_extraction._png_width(missing))
      # A file that is not a PNG (wrong signature) or is truncated: no width.
      not_png = os.path.join(tmp, "not.png")
      with open(not_png, "wb") as handle:
        handle.write(b"GIF89a" + bytes(30))
      self.assertIsNone(html_extraction._png_width(not_png))
      truncated = os.path.join(tmp, "short.png")
      with open(truncated, "wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n")
      self.assertIsNone(html_extraction._png_width(truncated))
      self.assertEqual(
          html_extraction._cate_image_widths([path, missing]),
          ["width: 100.00%", "width: 100%"],
      )
      self.assertEqual(
          html_extraction._cate_image_widths([missing, missing]),
          ["width: 100%", "width: 100%"],
      )

  def _optimization_metrics_of_run(self, metrics_row):
    """Renders a run with a one-row ``optimization_metrics.csv``.

    Args:
      metrics_row: The columns of the row, the total of the saturation-aware
        optimizer.

    Returns:
      ``(html, metrics)``: the report, and the metrics of the total that the
      report embeds for its optimization tab.
    """
    with tempfile.TemporaryDirectory() as tmp:
      self._write_run(
          tmp,
          {
              "treatment_cols": ["tv_spend"],
              "outcome_col": "sales",
              "treatment_types": {"tv_spend": "spend"},
              "x_cols_list": [["price"]],
              "date_col": "date",
          },
      )
      metrics_path = os.path.join(tmp, pipeline_io.OPTIMIZATION_FILE)
      os.makedirs(os.path.dirname(metrics_path))
      pd.DataFrame([metrics_row]).to_csv(metrics_path, index=False)
      report_path = html_extraction.generate_html_report(tmp)
      with open(report_path, encoding="utf-8") as f:
        html = f.read()
    embedded = re.search(r"const optMetricsData = (.*);\n", html).group(1)
    return html, json.loads(embedded)["main"]["total"]

  def test_optimization_tab_names_the_threshold_roi_type(self):
    """The optimizer's ``threshold_roi_type`` reaches the optimization tab."""
    row = {
        "treatment": "tv_spend",
        "target_geo": "all",
        "target_item": "all",
        "saturation_family": "tanh",
        "budget_mode": "roi_target",
    }
    html, metrics = self._optimization_metrics_of_run(
        {**row, "threshold_roi_type": "marginal"}
    )
    self.assertEqual(metrics["threshold_roi_type"], "marginal")
    self.assertEqual(metrics["budget_mode"], "roi_target")
    # The line of the tab with its two readings.
    self.assertIn("ROI threshold type (threshold_roi_type):", html)
    self.assertIn(
        "(the marginal ROI of every unit is at least the threshold)", html
    )
    self.assertIn("(the ROI of every unit is at least the threshold)", html)
    # A metrics file written before the setting existed has no such entry.
    _, metrics = self._optimization_metrics_of_run(row)
    self.assertNotIn("threshold_roi_type", metrics)

  def test_optimization_tab_shows_cost_function_margin_and_profit(self):
    """Cost function, gross margin, fixed rows and gross profit reach the tab."""
    row = {
        "treatment": "tv_spend",
        "target_geo": "all",
        "target_item": "all",
        "saturation_family": "tanh",
        "budget_mode": "roi_target",
        "threshold_roi_type": "marginal",
        "threshold_roi": 1.5,
        "threshold_roi_min": 1.5,
        "threshold_roi_max": 1.5,
        "threshold_roi_source": "opt_gross_margin",
        "threshold_roi_formula": "(1 - m) / m",
        "gross_margin": 0.4,
        "gross_margin_min": 0.4,
        "gross_margin_max": 0.4,
        "treatment_type": "percentage",
        "cost_function": "sales_coupled",
        "cost_column": "discount_cost",
        "n_rows_cost_formula_checked": 804,
        "n_rows_cost_formula_match": 804,
        "n_rows_fixed_zero_treatment": 52,
        "n_rows_fixed_no_cost": 0,
        "incremental_gross_profit_tv_spend": 100.0,
        "optimized_incremental_gross_profit_tv_spend": 150.0,
    }
    html, metrics = self._optimization_metrics_of_run(row)
    self.assertEqual(metrics["threshold"], 1.5)
    self.assertEqual(metrics["threshold_source"], "opt_gross_margin")
    self.assertEqual(metrics["threshold_formula"], "(1 - m) / m")
    self.assertEqual(metrics["gross_margin"], 0.4)
    self.assertEqual(metrics["treatment_type"], "percentage")
    self.assertEqual(metrics["cost_function"], "sales_coupled")
    self.assertEqual(metrics["cost_column"], "discount_cost")
    self.assertEqual(metrics["n_rows_cost_formula_checked"], 804)
    self.assertEqual(metrics["n_rows_cost_formula_match"], 804)
    self.assertEqual(metrics["n_rows_fixed_zero_treatment"], 52)
    self.assertEqual(metrics["profit"], 100.0)
    self.assertEqual(metrics["opt_profit"], 150.0)
    self.assertNotIn("implied_gross_margin", metrics)
    self.assertNotIn("threshold_column", metrics)
    # The lines of the tab that show them.
    for text in (
        "Gross margin (opt_gross_margin):",
        "Cost function:",
        "Rows kept at their actual treatment:",
        "Incremental Gross Profit in the Period:",
        "Incremental Gross Profit Uplift:",
    ):
      self.assertIn(text, html)
    # Without a margin: the margin at which the threshold breaks even, and no
    # gross profit.  A threshold column is named.
    plain = {
        k: v
        for k, v in row.items()
        if "gross" not in k and k != "threshold_roi_formula"
    }
    plain.update(threshold_roi_source="opt_threshold_roi",
                 threshold_roi_column="roi_floor",
                 implied_gross_margin=0.4)
    _, metrics = self._optimization_metrics_of_run(plain)
    self.assertEqual(metrics["implied_gross_margin"], 0.4)
    self.assertEqual(metrics["threshold_column"], "roi_floor")
    self.assertNotIn("gross_margin", metrics)
    self.assertNotIn("profit", metrics)

  def test_optimization_tab_shows_the_budget_and_the_allocated_cost(self):
    """The columns ``budget`` and ``allocated_cost`` reach the tab."""
    html, metrics = self._optimization_metrics_of_run({
        "treatment": "tv_spend",
        "target_geo": "all",
        "target_item": "all",
        "saturation_family": "tanh",
        "budget_mode": "fixed",
        "budget": 550000.0,
        "allocated_cost": 548000.0,
        "unspent_budget": 2000.0,
        "marginal_roi_at_optimum": 1.8,
    })
    self.assertEqual(metrics["budget"], 550000.0)
    self.assertEqual(metrics["allocated_cost"], 548000.0)
    self.assertEqual(metrics["unspent_budget"], 2000.0)
    self.assertEqual(metrics["marginal_roi_at_optimum"], 1.8)
    marginal_label = (
        "Marginal ROI at the optimum (the smallest marginal ROI among the"
        " funded rows):"
    )
    for label in (
        "Budget:",
        "Allocated cost:",
        "Unspent budget:",
        marginal_label,
    ):
      self.assertIn(f"<strong>{label}</strong>", html)

  def test_optimization_tab_gets_the_kpi_and_the_roi_before_and_after(self):
    """The incremental KPI and the ROI of the metrics file reach the tab."""
    _, metrics = self._optimization_metrics_of_run({
        "treatment": "tv_spend",
        "target_geo": "all",
        "target_item": "all",
        "incremental_KPI_tv_spend": 120.0,
        "roi_tv_spend": 1.2,
        "optimized_incremental_KPI_tv_spend": 110.0,
        "optimized_roi_tv_spend": 1.6,
    })

    self.assertEqual(metrics["inc_kpi"], 120.0)
    self.assertEqual(metrics["roi"], 1.2)
    self.assertEqual(metrics["opt_inc_kpi"], 110.0)
    self.assertEqual(metrics["opt_roi"], 1.6)

  def test_optimization_tab_shows_the_scope_and_the_marginal_roi_range(self):
    """``reallocate_within`` and the range of the marginal ROI reach the tab."""
    html, metrics = self._optimization_metrics_of_run({
        "treatment": "tv_spend",
        "target_geo": "all",
        "target_item": "all",
        "saturation_family": "tanh",
        "budget_mode": "fixed",
        "reallocate_within": "geo",
        "marginal_roi_at_optimum": 1.8,
        "marginal_roi_at_optimum_min": 1.2,
        "marginal_roi_at_optimum_max": 2.6,
    })
    self.assertEqual(metrics["reallocate_within"], "geo")
    self.assertEqual(metrics["marginal_roi_at_optimum"], 1.8)
    self.assertEqual(metrics["marginal_roi_min"], 1.2)
    self.assertEqual(metrics["marginal_roi_max"], 2.6)
    # The script names the scope and, when the selection spans several KKT
    # problems, the range of their values.
    self.assertIn('"; no budget moves between two "', html)
    self.assertIn('"one value per KKT problem, median "', html)

  def test_names_with_markup_characters_are_shown_as_named(self):
    """A name with ``<``, ``&`` or quotes is text everywhere, never markup."""
    treatment = 'disc<b>ount & "5%"'
    geo = "</script><script>alert('geo')</script>"
    outcome = "net 'sales' <EUR>"
    with tempfile.TemporaryDirectory() as tmp:
      self._write_run(
          tmp,
          {
              "treatment_cols": [treatment],
              "outcome_col": outcome,
              "treatment_types": {treatment: "percentage"},
              "treatment_spend_cols": {treatment: "cost & co"},
              "x_cols_list": [["a<b"]],
              "date_col": "date",
              "geo_col": "region",
              "geos": [geo],
          },
      )
      report_path = html_extraction.generate_html_report(tmp)
      with open(report_path, encoding="utf-8") as f:
        html = f.read()
    # The report keeps its one script block and no name became an element.
    self.assertEqual(html.count("<script>"), 1)
    self.assertEqual(html.count("</script>"), 1)
    self.assertNotIn("<b>ount", html)
    # The header shows the names as they were given.
    rows = dict(self._header_rows(html))
    self.assertEqual(rows["Treatment Variable(s)"], treatment)
    self.assertEqual(rows["Treatment Types"], f"{treatment}: percentage")
    self.assertEqual(rows["Treatment Spend Col(s)"], f"{treatment}: cost & co")
    self.assertEqual(rows["Outcome Variable"], outcome)
    self.assertEqual(rows["X Cols List"], "['a<b']")
    # The selectors list the geo under its own name.
    options = [
        html_lib.unescape(value)
        for value in re.findall(r"<option value='([^']*)'>", html)
    ]
    self.assertIn(f"geo:{geo}", options)
    # Every button matches a rendered tab panel, and the omitted-tabs footnote
    # escapes markup characters in the treatment name.
    button_ids, _, div_ids = self._tab_buttons_and_divs(html)
    self.assertEqual(button_ids, div_ids)
    self.assertIn(
        f"roi_output_005_roi_by_item ({treatment})",
        self._footnote_text(html),
    )
    # The tab of the treatment: the button opens the element with the id the
    # tab carries, and the selector hands the treatment name to its handler.
    tab_id = f"tab_{treatment}_roi_output_007"
    opened = re.search(
        r'onclick="openTab\(event, ([^"]*roi_output_007[^"]*)\)"', html
    ).group(1)
    self.assertEqual(json.loads(html_lib.unescape(opened)), tab_id)
    self.assertIn(tab_id, div_ids)
    handed = re.search(
        r'onchange="updateImgOpt007\(([^"]*)\)"', html
    ).group(1)
    self.assertEqual(json.loads(html_lib.unescape(handed)), treatment)
    # The constants of the script read back as the names.
    embedded = re.search(
        r"const metadata_outcome_col = (.*);\n", html
    ).group(1)
    self.assertEqual(json.loads(embedded), outcome)

  def test_report_script_converts_strings_before_innerhtml(self):
    """The script writes the strings of the data through ``escHtml``.

    The test has no browser, so it checks that the report carries the rule
    for the strings that come from the caller's configuration.
    """
    html, _ = self._optimization_metrics_of_run({
        "treatment": "tv_spend",
        "target_geo": "all",
        "target_item": "all",
    })
    self.assertIn("function escHtml(value)", html)
    for expression in (
        "escHtml(m.threshold_column)",
        "escHtml(m.gross_margin_column)",
        "escHtml(m.cost_column)",
        "escHtml(m.other_vars)",
        "escHtml(fb.phase4_fallback_reason)",
        "escHtml(data.years[i])",
        "escHtml(fam)",
    ):
      self.assertIn(expression, html)

  def _yearly_matrix_of_run(self, rows):
    """Renders a run whose ``optimization_yearly_summary.csv`` holds ``rows``.

    Args:
      rows: The rows of the file, one dict per row.

    Returns:
      ``(html, matrix)``: the report, and the yearly matrix of the total that
      the report embeds for its optimization tab.
    """
    with tempfile.TemporaryDirectory() as tmp:
      self._write_run(
          tmp,
          {
              "treatment_cols": ["tv_spend"],
              "outcome_col": "sales",
              "treatment_types": {"tv_spend": "spend"},
              "x_cols_list": [["price"]],
              "date_col": "date",
          },
      )
      metrics_path = os.path.join(tmp, pipeline_io.OPTIMIZATION_FILE)
      os.makedirs(os.path.dirname(metrics_path))
      pd.DataFrame(rows).to_csv(
          os.path.join(
              os.path.dirname(metrics_path), "optimization_yearly_summary.csv"
          ),
          index=False,
      )
      report_path = html_extraction.generate_html_report(tmp)
      with open(report_path, encoding="utf-8") as f:
        html = f.read()
    embedded = re.search(r"const yearlySummaryData = (.*);\n", html).group(1)
    return html, json.loads(embedded)["main"]["total"]

  def test_yearly_matrix_carries_treatment_and_gross_profit_rows(self):
    """The yearly summary's optional columns reach the matrix payload."""
    base = {
        "treatment": "tv_spend", "dimension": "total", "level": "all",
        "spend_before": 10.0, "incremental_kpi_before": 30.0,
        "roi_before": 3.0, "spend_after": 8.0,
        "incremental_kpi_after": 28.0, "roi_after": 3.5,
    }
    html, payload = self._yearly_matrix_of_run([
        {**base, "year": "2023", "treatment_aggregation": "sum",
         "treatment_before": 1000.0, "treatment_after": 800.0,
         "incremental_gross_profit_before": 5.0,
         "incremental_gross_profit_after": 6.0},
        {**base, "year": "Total", "treatment_aggregation": "sum",
         "treatment_before": 1000.0, "treatment_after": 800.0,
         "incremental_gross_profit_before": 5.0,
         "incremental_gross_profit_after": 6.0},
    ])
    self.assertEqual(payload["treatment_aggregation"], "sum")
    self.assertEqual(payload["before"][0]["treatment"], 1000.0)
    self.assertEqual(payload["after"][0]["treatment"], 800.0)
    self.assertEqual(payload["before"][1]["profit"], 5.0)
    self.assertEqual(payload["after"][1]["profit"], 6.0)
    self.assertIn("Treatment (mean weighted by sales)", html)
    self.assertIn("Incremental gross profit", html)

  def test_yearly_matrix_of_a_spend_run_has_only_spend_kpi_and_roi(self):
    """Empty optional columns add nothing to the matrix payload."""
    _, payload = self._yearly_matrix_of_run([{
        "treatment": "tv_spend", "dimension": "total", "level": "all",
        "year": "2023",
        "spend_before": 10.0, "incremental_kpi_before": 30.0,
        "roi_before": 3.0, "spend_after": 8.0,
        "incremental_kpi_after": 28.0, "roi_after": 3.5,
        # A spend treatment without a gross margin: the optional columns of
        # the file exist and are empty.
        "treatment_aggregation": None,
        "treatment_before": None, "treatment_after": None,
        "incremental_gross_profit_before": None,
        "incremental_gross_profit_after": None,
    }])

    self.assertEqual(
        payload,
        {
            "years": ["2023"],
            "before": [{"spend": 10.0, "kpi": 30.0, "roi": 3.0}],
            "after": [{"spend": 8.0, "kpi": 28.0, "roi": 3.5}],
        },
    )

  def test_every_tab_button_matches_a_tab_panel_and_opentab_guards_null(self):
    """Button IDs equal panel IDs across all configurations; openTab guards null."""
    base_nonspend = {
        "treatment_cols": ["discount"],
        "outcome_col": "Revenue_Sales",
        "treatment_types": {"discount": "percentage"},
        "treatment_spend_cols": {"discount": "discount_amount"},
        "sales_col": "Revenue_Sales",
        "x_cols_list": [["Seasonality"]],
        "date_col": "Date",
        "geo_col": "Geo",
        "geos": ["Delhi_NCR", "East"],
        "item_col": None,
        "items": [],
        "run_sensitivity": True,
        "optimization": True,
    }
    cases = [
        ("in_skincare", base_nonspend),
        ("no_geo", {**base_nonspend, "geo_col": None, "geos": []}),
        (
            "geo_col_empty_geos",
            {**base_nonspend, "geo_col": "Geo", "geos": []},
        ),
        ("no_opt", {**base_nonspend, "optimization": False}),
        (
            "multi_treatment",
            {
                **base_nonspend,
                "treatment_cols": ["discount", "discount_l1"],
                "treatment_types": {
                    "discount": "percentage",
                    "discount_l1": "percentage",
                },
                "treatment_spend_cols": {
                    "discount": "discount_amount",
                    "discount_l1": "discount_amount",
                },
            },
        ),
        ("no_sales_col", {**base_nonspend, "sales_col": None}),
        ("no_spend_col", {**base_nonspend, "treatment_spend_cols": {}}),
        ("no_date", {**base_nonspend, "date_col": None}),
        ("no_sensitivity", {**base_nonspend, "run_sensitivity": False}),
        (
            "full_spend_saturation",
            {
                "treatment_cols": ["tv_spend"],
                "outcome_col": "sales",
                "treatment_types": {"tv_spend": "spend"},
                "x_cols_list": [["price"]],
                "date_col": "date",
                "geo_col": "region",
                "geos": ["East"],
                "item_col": "product",
                "items": ["tea"],
                "run_sensitivity": True,
                "optimization": True,
                "saturation_family": "tanh",
                "saturation_phase0": {
                    "tv_spend": {
                        "decision": "saturation",
                        "selected_family": "tanh",
                    }
                },
            },
        ),
    ]
    for name, metadata in cases:
      with self.subTest(case=name):
        html = self._html_of_run(metadata)
        button_ids, _, div_ids = self._tab_buttons_and_divs(html)
        self.assertEqual(button_ids, div_ids)
        self.assertGreaterEqual(len(button_ids), 3)
        # openTab() must guard against null before hiding active panels.
        open_tab = html[html.index("function openTab(") :]
        self.assertLess(
            open_tab.index("if (!opened) return;"),
            open_tab.index('tabcontent[i].style.display = "none";'),
        )

  def test_in_skincare_omits_item_tabs_and_shows_inline_footnote_above_tabs(
      self,
  ):
    """IN_skincare (item_col=None) hides item tabs and explains gaps in P1/S1."""
    html = self._html_of_run({
        "treatment_cols": ["discount"],
        "outcome_col": "Revenue_Sales",
        "treatment_types": {"discount": "percentage"},
        "treatment_spend_cols": {"discount": "discount_amount"},
        "sales_col": "Revenue_Sales",
        "x_cols_list": [["Seasonality"]],
        "date_col": "Date",
        "geo_col": "Geo",
        "geos": ["Delhi_NCR", "East"],
        "item_col": None,
        "items": [],
        "run_sensitivity": True,
        "optimization": True,
    })
    _, labels, _ = self._tab_buttons_and_divs(html)
    self.assertEqual(
        labels,
        [
            "001_total",
            "002_geo",
            "004_cate",
            "005_prior",
            "006_sensitivity",
            "roi_output_001_time_series_charts (discount)",
            "roi_output_002_result_in_sale_periods (discount)",
            "roi_output_003_roi_by_month (discount)",
            "roi_output_004_roi_by_geo (discount)",
            "roi_output_006_updated_prior (discount)",
            "roi_output_007_optimization (discount)",
        ],
    )
    # P1 placement: footnote sits directly between header-bg and tab-buttons.
    self.assertLess(
        html.index('<div class="header-bg">'),
        html.index('<div class="tab-footnote">'),
    )
    self.assertLess(
        html.index('<div class="tab-footnote">'),
        html.index('<div class="tab-buttons'),
    )
    # S1 single-line format groups tabs sharing one reason and includes 000.
    self.assertEqual(
        self._footnote_text(html),
        "Note — Omitted tabs: 000_saturation (no saturation_config is set);"
        " 003_item, roi_output_005_roi_by_item (discount) (item_col is not"
        " set); 007_optimization (no spend treatment; optimization is in"
        " roi_output_007_optimization).",
    )

  def test_no_footnote_when_every_tab_is_present(self):
    """A full saturation spend run with all dimensions renders no footnote."""
    html = self._html_of_run({
        "treatment_cols": ["tv_spend"],
        "outcome_col": "sales",
        "treatment_types": {"tv_spend": "spend"},
        "x_cols_list": [["price"]],
        "date_col": "date",
        "geo_col": "region",
        "geos": ["East"],
        "item_col": "product",
        "items": ["tea"],
        "run_sensitivity": True,
        "optimization": True,
        "saturation_family": "tanh",
        "saturation_phase0": {
            "tv_spend": {
                "decision": "saturation",
                "selected_family": "tanh",
            }
        },
    })
    _, labels, _ = self._tab_buttons_and_divs(html)
    self.assertEqual(
        labels,
        [
            "000_saturation",
            "001_total",
            "002_geo",
            "003_item",
            "004_cate",
            "005_prior",
            "006_sensitivity",
            "007_optimization",
        ],
    )
    self.assertIsNone(self._footnote_text(html))

  def test_sensitivity_tab_follows_run_sensitivity_and_legacy_fallback(self):
    """006_sensitivity respects run_sensitivity and falls back to PNGs."""
    base = {
        "treatment_cols": ["tv_spend"],
        "outcome_col": "sales",
        "treatment_types": {"tv_spend": "spend"},
        "x_cols_list": [["price"]],
        "date_col": "date",
    }
    html_off = self._html_of_run({**base, "run_sensitivity": False})
    _, labels_off, _ = self._tab_buttons_and_divs(html_off)
    self.assertNotIn("006_sensitivity", labels_off)
    self.assertIn(
        "006_sensitivity (run_sensitivity is False)",
        self._footnote_text(html_off),
    )

    # Older metadata without run_sensitivity: hidden when no PNG exists,
    # shown when a sensitivity contour PNG is on disk.
    html_legacy_empty = self._html_of_run(base)
    _, labels_legacy_empty, _ = self._tab_buttons_and_divs(html_legacy_empty)
    self.assertNotIn("006_sensitivity", labels_legacy_empty)

    with tempfile.TemporaryDirectory() as tmp:
      self._write_run(tmp, base)
      sens_dir = os.path.join(
          tmp, "step4_consolidated_results", "graph", "006_sensitivity"
      )
      os.makedirs(sens_dir, exist_ok=True)
      with open(
          os.path.join(sens_dir, "tv_spend_total_sensitivity_contour.png"),
          "wb",
      ) as fh:
        fh.write(b"\x89PNG\r\n\x1a\n")
      report_path = html_extraction.generate_html_report(tmp)
      with open(report_path, encoding="utf-8") as fh:
        html_legacy_png = fh.read()
    _, labels_legacy_png, _ = self._tab_buttons_and_divs(html_legacy_png)
    self.assertIn("006_sensitivity", labels_legacy_png)

  def test_optimization_and_roi_tabs_follow_eligibility_rules(self):
    """Optimization and non-spend ROI tabs match PNG generation conditions."""
    base = {
        "treatment_cols": ["discount"],
        "outcome_col": "sales",
        "treatment_types": {"discount": "percentage"},
        "treatment_spend_cols": {"discount": "discount_cost"},
        "sales_col": "sales",
        "x_cols_list": [["price"]],
        "date_col": "date",
        "geo_col": "region",
        "geos": ["East"],
        "item_col": "product",
        "items": ["tea"],
        "run_sensitivity": True,
    }
    html_no_opt = self._html_of_run({**base, "optimization": False})
    _, labels_no_opt, _ = self._tab_buttons_and_divs(html_no_opt)
    self.assertNotIn("roi_output_007_optimization (discount)", labels_no_opt)
    self.assertIn(
        "roi_output_007_optimization (discount) (optimize is False)",
        self._footnote_text(html_no_opt),
    )

    html_no_sales = self._html_of_run({**base, "sales_col": None})
    _, labels_no_sales, _ = self._tab_buttons_and_divs(html_no_sales)
    self.assertFalse(
        any(label.startswith("roi_output_") for label in labels_no_sales)
    )
    self.assertIn(
        "roi_output_001..007 (discount) (sales_col is not set)",
        self._footnote_text(html_no_sales),
    )

    html_no_spend = self._html_of_run({**base, "treatment_spend_cols": {}})
    _, labels_no_spend, _ = self._tab_buttons_and_divs(html_no_spend)
    self.assertFalse(
        any(label.startswith("roi_output_") for label in labels_no_spend)
    )
    self.assertIn(
        "roi_output_001..007 (discount) (treatment_spend_cols is not set)",
        self._footnote_text(html_no_spend),
    )

    html_no_spend_or_sales = self._html_of_run({
        **base,
        "treatment_spend_cols": {},
        "sales_col": None,
    })
    _, labels_neither, _ = self._tab_buttons_and_divs(html_no_spend_or_sales)
    self.assertFalse(
        any(label.startswith("roi_output_") for label in labels_neither)
    )
    self.assertIn(
        "roi_output_001..007 (discount) (treatment_spend_cols and sales_col"
        " are not set)",
        self._footnote_text(html_no_spend_or_sales),
    )

    html_no_geo = self._html_of_run({**base, "geo_col": None, "geos": []})
    _, labels_no_geo, _ = self._tab_buttons_and_divs(html_no_geo)
    self.assertNotIn("002_geo", labels_no_geo)
    self.assertNotIn("roi_output_004_roi_by_geo (discount)", labels_no_geo)
    self.assertIn(
        "002_geo, roi_output_004_roi_by_geo (discount) (geo_col is not set)",
        self._footnote_text(html_no_geo),
    )

    html_empty_geos = self._html_of_run({**base, "geos": []})
    _, labels_empty_geos, _ = self._tab_buttons_and_divs(html_empty_geos)
    self.assertNotIn("002_geo", labels_empty_geos)
    self.assertNotIn(
        "roi_output_004_roi_by_geo (discount)", labels_empty_geos
    )
    self.assertIn(
        "002_geo, roi_output_004_roi_by_geo (discount) (no geo values in data)",
        self._footnote_text(html_empty_geos),
    )

  def test_prior_deduplicates_lags_total_without_date_and_onload_id(self):
    """Prior tab uses base channels; date_col=None hides chart controls."""
    html_lags = self._html_of_run({
        "treatment_cols": ["Spend_Flyer", "Spend_Flyer_l1", "Spend_Flyer_l2"],
        "outcome_col": "Sales",
        "treatment_types": {
            "Spend_Flyer": "spend",
            "Spend_Flyer_l1": "spend",
            "Spend_Flyer_l2": "spend",
        },
        "x_cols_list": [["price"]] * 3,
        "date_col": "Week",
        "optimization": True,
    })
    prior_start = html_lags.index('id="tab_005_prior"')
    prior_end = html_lags.index("</div>", prior_start)
    self.assertEqual(html_lags[prior_start:prior_end].count("<img "), 1)
    self.assertIn("sel_007_dim", html_lags)
    self.assertNotIn("sel_007_geo", html_lags)
    self.assertIn(
        "007_optimization (multiple treatments are not supported for"
        " optimization)",
        self._footnote_text(html_lags),
    )

    html_no_date = self._html_of_run({
        "treatment_cols": ["discount"],
        "outcome_col": "sales",
        "treatment_types": {"discount": "percentage"},
        "treatment_spend_cols": {"discount": "discount_cost"},
        "sales_col": "sales",
        "x_cols_list": [["price"]],
        "date_col": None,
        "geo_col": "region",
        "geos": ["East"],
        "item_col": "product",
        "items": ["tea"],
        "run_sensitivity": False,
        "optimization": False,
    })
    _, labels_no_date, _ = self._tab_buttons_and_divs(html_no_date)
    self.assertEqual(
        labels_no_date,
        [
            "001_total",
            "004_cate",
            "005_prior",
            "roi_output_006_updated_prior (discount)",
        ],
    )
    self.assertNotIn('id="sel_001"', html_no_date)
    self.assertIn('id="metrics_001"', html_no_date)
    self.assertIn(
        "002_geo, 003_item, roi_output_001_time_series_charts (discount),"
        " roi_output_002_result_in_sale_periods (discount),"
        " roi_output_003_roi_by_month (discount),"
        " roi_output_004_roi_by_geo (discount),"
        " roi_output_005_roi_by_item (discount) (date_col is not set)",
        self._footnote_text(html_no_date),
    )

  def _render_non_spend_report(
      self, metadata, df_1a, summary_df, geo_df=None, item_df=None
  ):
    """Writes a custom non-spend run fixture and returns (html, summaryMetrics)."""
    with tempfile.TemporaryDirectory() as tmp:
      with open(os.path.join(tmp, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f)
      step4 = os.path.join(tmp, "step4_consolidated_results")
      os.makedirs(step4, exist_ok=True)
      df_1a.to_csv(
          os.path.join(step4, "consolidated_1a_full_df.csv"), index=False
      )
      summary_df.to_csv(
          os.path.join(step4, "consolidated_3b_summary.csv"), index=False
      )
      if geo_df is not None:
        geo_df.to_csv(
            os.path.join(step4, "consolidated_3b_summary_geo.csv"), index=False
        )
      if item_df is not None:
        item_df.to_csv(
            os.path.join(step4, "consolidated_3b_summary_item.csv"),
            index=False,
        )
      report_path = html_extraction.generate_html_report(tmp)
      with open(report_path, encoding="utf-8") as f:
        html = f.read()
    embedded = re.search(r"const summaryMetrics = (.*);\n", html).group(1)
    return html, json.loads(embedded)

  def test_non_spend_lag_totals_count_base_spend_once_across_total_geo_and_item(
      self,
  ):
    """Non-spend lag totals count spend once per base channel, not per lag."""
    treatments = ["imp", "imp_l1", "imp_l2", "imp_l3", "imp_l4"]
    spend_cols = {
        "imp": "spend",
        "imp_l1": "spend_l1",
        "imp_l2": "spend_l2",
        "imp_l3": "spend_l3",
        "imp_l4": "spend_l4",
    }
    df_1a = pd.DataFrame({
        "date": ["2024-01-07", "2024-01-14", "2024-01-07", "2024-01-14"],
        "geo": ["East", "East", "West", "West"],
        "item": ["Tea", "Coffee", "Tea", "Coffee"],
        "sales": [1000.0, 1200.0, 800.0, 900.0],
        "spend": [100.0, 200.0, 50.0, 150.0],  # East=300, West=200, Total=500
        "spend_l1": [90.0, 100.0, 40.0, 50.0],
        "spend_l2": [80.0, 90.0, 30.0, 40.0],
        "spend_l3": [70.0, 80.0, 20.0, 30.0],
        "spend_l4": [60.0, 70.0, 10.0, 20.0],
    })
    summary_df = pd.DataFrame({
        "Channel": treatments + ["Total"],
        "total_input": [1000.0] * 6,
        "total_estimated_incremental_KPI": [
            500.0,
            400.0,
            300.0,
            200.0,
            100.0,
            1500.0,
        ],
        "total_estimated_roi": [0.5, 0.4, 0.3, 0.2, 0.1, 1.5],
    })
    geo_df = pd.DataFrame({
        "geo": ["East", "East", "West", "West"],
        "Channel": ["imp", "Total", "imp", "Total"],
        "total_input": [600.0, 600.0, 400.0, 400.0],
        "total_estimated_incremental_KPI": [300.0, 900.0, 200.0, 600.0],
        "total_estimated_roi": [0.5, 1.5, 0.5, 1.5],
    })
    item_df = pd.DataFrame({
        "item": ["Tea", "Coffee"],
        "Channel": ["Total", "Total"],
        "total_input": [300.0, 700.0],
        "total_estimated_incremental_KPI": [450.0, 1050.0],
        "total_estimated_roi": [1.5, 1.5],
    })
    for ttype in ("impressions", "percentage", "price"):
      with self.subTest(treatment_type=ttype):
        html, metrics = self._render_non_spend_report(
            metadata={
                "treatment_cols": treatments,
                "outcome_col": "sales",
                "treatment_types": dict.fromkeys(treatments, ttype),
                "treatment_spend_cols": spend_cols,
                "treatment_spend_totals": {
                    t: float(df_1a[col].sum()) for t, col in spend_cols.items()
                },
                "sales_col": "sales",
                "x_cols_list": [["price"]] * len(treatments),
                "date_col": "date",
                "geo_col": "geo",
                "geos": ["East", "West"],
                "item_col": "item",
                "items": ["Tea", "Coffee"],
                "run_sensitivity": False,
                "optimization": False,
            },
            df_1a=df_1a,
            summary_df=summary_df,
            geo_df=geo_df,
            item_df=item_df,
        )
        # Overall Total: 1500 / 500 = 3.00 (not 1500 / 1500 = 1.00).
        self.assertEqual(metrics["total"]["input_spend"], 500)
        self.assertEqual(metrics["total"]["roi"], 3.0)
        self.assertEqual(
            self._header_lines(html)[0],
            "Input (treatment): 1,000 | Input (treatment spend): 500 |"
            " Incremental KPI: 1,500 | ROI (incremental KPI / treatment"
            " spend): 3.00",
        )
        # Per-geo and per-item Totals use base spend only (East=300, West=200;
        # Tea=150, Coffee=350).
        self.assertEqual(metrics["geo:East"]["input_spend"], 300)
        self.assertEqual(metrics["geo:East"]["roi"], 3.0)
        self.assertEqual(metrics["geo:West"]["input_spend"], 200)
        self.assertEqual(metrics["geo:West"]["roi"], 3.0)
        self.assertEqual(metrics["item:Tea"]["input_spend"], 150)
        self.assertEqual(metrics["item:Tea"]["roi"], 3.0)
        self.assertEqual(metrics["item:Coffee"]["input_spend"], 350)
        self.assertEqual(metrics["item:Coffee"]["roi"], 3.0)
        # Individual channel entries retain their own spend.
        self.assertEqual(metrics["imp_l1"]["input_spend"], 280)

    # Multi-channel with lags sums each base channel once (500 + 250 = 750).
    multi_df_1a = df_1a.assign(
        spend_tv=[50.0, 100.0, 25.0, 75.0],
        spend_tv_l1=[40.0, 50.0, 20.0, 25.0],
    )
    multi_treatments = ["imp", "imp_l1", "grp", "grp_l1"]
    multi_spend_cols = {
        "imp": "spend",
        "imp_l1": "spend_l1",
        "grp": "spend_tv",
        "grp_l1": "spend_tv_l1",
    }
    _, multi_metrics = self._render_non_spend_report(
        metadata={
            "treatment_cols": multi_treatments,
            "outcome_col": "sales",
            "treatment_types": dict.fromkeys(multi_treatments, "impressions"),
            "treatment_spend_cols": multi_spend_cols,
            "treatment_spend_totals": {
                t: float(multi_df_1a[c].sum())
                for t, c in multi_spend_cols.items()
            },
            "sales_col": "sales",
            "x_cols_list": [["price"]] * 4,
            "date_col": "date",
            "geo_col": "geo",
            "geos": ["East", "West"],
            "run_sensitivity": False,
            "optimization": False,
        },
        df_1a=multi_df_1a,
        summary_df=pd.DataFrame({
            "Channel": ["Total"],
            "total_input": [1000.0],
            "total_estimated_incremental_KPI": [2250.0],
            "total_estimated_roi": [2.25],
        }),
        geo_df=pd.DataFrame({
            "geo": ["East", "West"],
            "Channel": ["Total", "Total"],
            "total_input": [600.0, 400.0],
            "total_estimated_incremental_KPI": [1350.0, 900.0],
            "total_estimated_roi": [2.25, 2.25],
        }),
    )
    self.assertEqual(multi_metrics["total"]["input_spend"], 750)
    self.assertEqual(multi_metrics["total"]["roi"], 3.0)
    # East: 300 + 150 = 450; West: 200 + 100 = 300.
    self.assertEqual(multi_metrics["geo:East"]["input_spend"], 450)
    self.assertEqual(multi_metrics["geo:West"]["input_spend"], 300)

    # Lag-only run without base still counts its lowest-order lag spend once.
    _, lag_only_metrics = self._render_non_spend_report(
        metadata={
            "treatment_cols": ["imp_l1", "imp_l2"],
            "outcome_col": "sales",
            "treatment_types": {
                "imp_l1": "impressions",
                "imp_l2": "impressions",
            },
            "treatment_spend_cols": {
                "imp_l1": "spend_l1",
                "imp_l2": "spend_l2",
            },
            "treatment_spend_totals": {"imp_l1": 280.0, "imp_l2": 240.0},
            "sales_col": "sales",
            "x_cols_list": [["price"], ["price"]],
            "date_col": "date",
            "geo_col": "geo",
            "geos": ["East", "West"],
            "run_sensitivity": False,
            "optimization": False,
        },
        df_1a=df_1a,
        summary_df=pd.DataFrame({
            "Channel": ["Total"],
            "total_input": [500.0],
            "total_estimated_incremental_KPI": [560.0],
            "total_estimated_roi": [1.12],
        }),
        geo_df=pd.DataFrame({
            "geo": ["East"],
            "Channel": ["Total"],
            "total_input": [300.0],
            "total_estimated_incremental_KPI": [380.0],
            "total_estimated_roi": [1.27],
        }),
    )
    self.assertEqual(lag_only_metrics["total"]["input_spend"], 280)
    self.assertEqual(lag_only_metrics["total"]["roi"], 2.0)
    self.assertEqual(lag_only_metrics["geo:East"]["input_spend"], 190)
    self.assertEqual(lag_only_metrics["geo:East"]["roi"], 2.0)

  def test_non_spend_lag_omits_secondary_lag_roi_tabs_and_keeps_base_and_solo_lag(
      self,
  ):
    """HTML report omits roi_output tabs for secondary lags without broken UI."""
    html = self._html_of_run({
        "treatment_cols": ["imp", "imp_l1", "imp_l2"],
        "outcome_col": "sales",
        "treatment_types": {
            "imp": "impressions",
            "imp_l1": "impressions",
            "imp_l2": "impressions",
        },
        "treatment_spend_cols": {
            "imp": "spend",
            "imp_l1": "spend_l1",
            "imp_l2": "spend_l2",
        },
        "sales_col": "sales",
        "x_cols_list": [["price"]] * 3,
        "date_col": "date",
        "geo_col": "geo",
        "geos": ["East", "West"],
        "run_sensitivity": False,
        "optimization": False,
    })
    button_ids, labels, div_ids = self._tab_buttons_and_divs(html)
    self.assertEqual(button_ids, div_ids)
    self.assertIn("roi_output_001_time_series_charts (imp)", labels)
    self.assertIn("roi_output_006_updated_prior (imp)", labels)
    self.assertFalse(
        any("(imp_l1)" in label or "(imp_l2)" in label for label in labels),
        labels,
    )
    self.assertIn(
        "roi_output_001..007 (imp_l1), roi_output_001..007 (imp_l2)"
        " (lagged treatment; ROI outputs are generated once per base channel)",
        self._footnote_text(html),
    )

    # Mixed spend + non-spend run with lags omits only secondary non-spend lags.
    html_mixed = self._html_of_run({
        "treatment_cols": ["tv_spend", "tv_spend_l1", "imp", "imp_l1"],
        "outcome_col": "sales",
        "treatment_types": {
            "tv_spend": "spend",
            "tv_spend_l1": "spend",
            "imp": "impressions",
            "imp_l1": "impressions",
        },
        "treatment_spend_cols": {
            "tv_spend": "tv_spend",
            "tv_spend_l1": "tv_spend_l1",
            "imp": "spend",
            "imp_l1": "spend_l1",
        },
        "sales_col": "sales",
        "x_cols_list": [["price"]] * 4,
        "date_col": "date",
        "geo_col": "geo",
        "geos": ["East", "West"],
        "run_sensitivity": False,
        "optimization": False,
    })
    mixed_btn_ids, mixed_labels, mixed_div_ids = self._tab_buttons_and_divs(
        html_mixed
    )
    self.assertEqual(mixed_btn_ids, mixed_div_ids)
    self.assertIn("const isAllOtherTreatment = false;", html_mixed)
    self.assertIn("roi_output_001_time_series_charts (imp)", mixed_labels)
    self.assertFalse(
        any("(imp_l1)" in label for label in mixed_labels), mixed_labels
    )
    self.assertIn(
        "roi_output_001..007 (imp_l1)"
        " (lagged treatment; ROI outputs are generated once per base channel)",
        self._footnote_text(html_mixed),
    )

    # Lag-only multi-lag run renders lowest-order lag and omits higher lags.
    html_lag_only = self._html_of_run({
        "treatment_cols": ["imp_l1", "imp_l2"],
        "outcome_col": "sales",
        "treatment_types": {"imp_l1": "impressions", "imp_l2": "impressions"},
        "treatment_spend_cols": {"imp_l1": "spend_l1", "imp_l2": "spend_l2"},
        "sales_col": "sales",
        "x_cols_list": [["price"]] * 2,
        "date_col": "date",
        "geo_col": "geo",
        "geos": ["East"],
        "run_sensitivity": False,
        "optimization": False,
    })
    lo_btn_ids, lo_labels, lo_div_ids = self._tab_buttons_and_divs(
        html_lag_only
    )
    self.assertEqual(lo_btn_ids, lo_div_ids)
    self.assertIn("roi_output_001_time_series_charts (imp_l1)", lo_labels)
    self.assertFalse(any("(imp_l2)" in label for label in lo_labels), lo_labels)
    self.assertIn(
        "roi_output_001..007 (imp_l2)"
        " (lagged treatment; ROI outputs are generated once per base channel)",
        self._footnote_text(html_lag_only),
    )

    # A solo lagged treatment without its base retains its ROI tabs.
    html_solo_lag = self._html_of_run({
        "treatment_cols": ["discount_l1"],
        "outcome_col": "sales",
        "treatment_types": {"discount_l1": "percentage"},
        "treatment_spend_cols": {"discount_l1": "discount_cost_l1"},
        "sales_col": "sales",
        "x_cols_list": [["price"]],
        "date_col": "date",
        "geo_col": "geo",
        "geos": ["East"],
        "run_sensitivity": False,
        "optimization": True,
    })
    solo_button_ids, solo_labels, solo_div_ids = self._tab_buttons_and_divs(
        html_solo_lag
    )
    self.assertEqual(solo_button_ids, solo_div_ids)
    self.assertIn(
        "roi_output_001_time_series_charts (discount_l1)", solo_labels
    )
    self.assertIn("roi_output_007_optimization (discount_l1)", solo_labels)

  def test_non_spend_partial_spend_mapping_matches_primary_treatments(self):
    """HTML Total spend follows primary treatment_cols on partial mappings."""
    df_1a = pd.DataFrame({
        "date": ["2024-01-07", "2024-01-14", "2024-01-07", "2024-01-14"],
        "geo": ["East", "East", "West", "West"],
        "sales": [1000.0, 1200.0, 800.0, 900.0],
        "spend": [100.0, 200.0, 50.0, 150.0],
        "spend_l1": [90.0, 100.0, 40.0, 50.0],
    })
    summary_df = pd.DataFrame({
        "Channel": ["imp", "imp_l1", "Total"],
        "total_input": [1000.0, 900.0, 1000.0],
        "total_estimated_incremental_KPI": [600.0, 300.0, 900.0],
        "total_estimated_roi": [0.6, 0.33, 0.9],
    })
    geo_df = pd.DataFrame({
        "geo": ["East", "West"],
        "Channel": ["Total", "Total"],
        "total_input": [600.0, 400.0],
        "total_estimated_incremental_KPI": [600.0, 300.0],
        "total_estimated_roi": [1.0, 0.75],
    })

    # Base-only mapped: Total counts base spend and renders base ROI tabs.
    html_base, metrics_base = self._render_non_spend_report(
        metadata={
            "treatment_cols": ["imp", "imp_l1"],
            "outcome_col": "sales",
            "treatment_types": {"imp": "impressions", "imp_l1": "impressions"},
            "treatment_spend_cols": {"imp": "spend"},
            "treatment_spend_totals": {"imp": 500.0},
            "sales_col": "sales",
            "x_cols_list": [["price"], ["price"]],
            "date_col": "date",
            "geo_col": "geo",
            "geos": ["East", "West"],
            "run_sensitivity": False,
            "optimization": False,
        },
        df_1a=df_1a,
        summary_df=summary_df,
        geo_df=geo_df,
    )
    self.assertEqual(metrics_base["total"]["input_spend"], 500)
    self.assertEqual(metrics_base["total"]["roi"], 1.8)
    self.assertEqual(metrics_base["geo:East"]["input_spend"], 300)
    self.assertEqual(metrics_base["geo:East"]["roi"], 2.0)
    _, base_labels, _ = self._tab_buttons_and_divs(html_base)
    self.assertIn("roi_output_001_time_series_charts (imp)", base_labels)
    self.assertFalse(any("(imp_l1)" in lbl for lbl in base_labels), base_labels)

    # Secondary-lag-only mapped: Total does NOT count secondary lag spend so
    # HTML Total stays consistent with Phase 4 skipping roi_output for both.
    html_sec, metrics_sec = self._render_non_spend_report(
        metadata={
            "treatment_cols": ["imp", "imp_l1"],
            "outcome_col": "sales",
            "treatment_types": {"imp": "impressions", "imp_l1": "impressions"},
            "treatment_spend_cols": {"imp_l1": "spend_l1"},
            "treatment_spend_totals": {"imp_l1": 280.0},
            "sales_col": "sales",
            "x_cols_list": [["price"], ["price"]],
            "date_col": "date",
            "geo_col": "geo",
            "geos": ["East", "West"],
            "run_sensitivity": False,
            "optimization": False,
        },
        df_1a=df_1a,
        summary_df=summary_df,
        geo_df=geo_df,
    )
    self.assertEqual(metrics_sec["total"]["input_spend"], 0)
    self.assertEqual(metrics_sec["total"]["roi"], 0.0)
    self.assertEqual(metrics_sec["geo:East"]["input_spend"], 0)
    self.assertEqual(metrics_sec["geo:East"]["roi"], 0.0)
    self.assertEqual(metrics_sec["imp_l1"]["input_spend"], 280)
    _, sec_labels, _ = self._tab_buttons_and_divs(html_sec)
    self.assertFalse(
        any("roi_output_" in lbl for lbl in sec_labels), sec_labels
    )
    footnote_sec = self._footnote_text(html_sec)
    self.assertIn("roi_output_001..007 (imp)", footnote_sec)
    self.assertIn("roi_output_001..007 (imp_l1)", footnote_sec)

    # Legacy metadata without treatment_cols still falls back cleanly.
    _, metrics_legacy = self._render_non_spend_report(
        metadata={
            "outcome_col": "sales",
            "treatment_types": {"imp": "impressions", "imp_l1": "impressions"},
            "treatment_spend_cols": {"imp": "spend", "imp_l1": "spend_l1"},
            "treatment_spend_totals": {"imp": 500.0, "imp_l1": 280.0},
            "sales_col": "sales",
            "x_cols_list": [["price"], ["price"]],
            "date_col": "date",
            "geo_col": "geo",
            "geos": ["East", "West"],
            "run_sensitivity": False,
            "optimization": False,
        },
        df_1a=df_1a,
        summary_df=summary_df,
        geo_df=geo_df,
    )
    self.assertEqual(metrics_legacy["total"]["input_spend"], 500)
    self.assertEqual(metrics_legacy["geo:East"]["input_spend"], 300)

  def test_cate_total_cell_uses_primary_treatment_for_lag_only_runs(self):
    """CATE scatter matrix and response curves use primary lag on lag-only."""
    df = pd.DataFrame({
        "imp_l1": [10.0, 20.0, 30.0, 40.0],
        "imp_l2": [5.0, 10.0, 15.0, 20.0],
        "estimated_incremental_KPI_imp_l1": [20.0, 40.0, 60.0, 80.0],
        "estimated_incremental_KPI_imp_l2": [5.0, 10.0, 15.0, 20.0],
        "total_estimated_incremental_KPI": [25.0, 50.0, 75.0, 100.0],
        "x_cont": [1.0, 2.0, 3.0, 4.0],
    })
    d_cols = ["imp_l1", "imp_l2"]
    with tempfile.TemporaryDirectory() as tmp:
      scatter_path = os.path.join(tmp, "scatter.png")
      curves_path = os.path.join(tmp, "curves.png")
      res = plots.plot_cate_scatter_matrix(
          df, d_cols, ["x_cont"], [], {}, scatter_path
      )
      # Total row is index 2; its x-axis upper limit reflects imp_l1 (max 40),
      # not an all-zero empty slice.
      total_xlim, _ = res["axis_limits"][(2, 0)]
      self.assertGreater(total_xlim[1], 30.0)
      try:
        with mock.patch("matplotlib.pyplot.close"):
          plots.plot_cate_response_curves(df, d_cols, [], curves_path)
          total_ax = next(
              ax for ax in plt.gcf().axes if ax.get_title() == "Total"
          )
          self.assertTrue(total_ax.get_lines())
          max_x = max(
              float(np.max(line.get_xdata())) for line in total_ax.get_lines()
          )
          self.assertAlmostEqual(max_x, 40.0, places=5)
      finally:
        plt.close("all")
      self.assertTrue(os.path.exists(curves_path))


if __name__ == "__main__":
  unittest.main()
