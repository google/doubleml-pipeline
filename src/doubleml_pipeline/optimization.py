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

"""Budget optimization (Phase 4): ROI metrics, allocations and their charts.

Two optimizers live here; the orchestrator (Phase 4 of the workflow) picks
one per treatment:

* :func:`optimize` -- the simple optimizer (``simple_optimization=True``):
  calculates ROI per row, cuts the spend of rows below the ROI threshold and
  outputs the CSV metrics and the ``*_timeseries_spend_vs_est.png`` charts.
* :func:`optimize_saturation` -- the saturation-aware optimizer, reached
  through ``optimize=True & simple_optimization=False`` (which additionally
  requires ``family != None``).

Both optimizers additionally write, per dimension (total / geo / item), three
two-row before / after charts -- ``*_timeseries_spend_before_after.png``
(actual spend on top, optimized spend below),
``*_timeseries_incremental_effect_before_after.png`` (red incremental effect
before, blue after) and ``*_timeseries_roi_before_after.png`` (red ROI per
date before, blue after) -- every panel on the exact width and x-axis layout
of ``*_timeseries_spend_vs_est.png`` and both panels of a chart on an
identical vertical scale (:func:`plot_before_after_charts`), the outcome
chart ``*_<outcome>.png`` (red observed outcome against the blue projected
outcome ``Y + (KPI_opt - KPI)`` under the optimized spend;
:func:`_plot_outcome_chart`, given an ``outcome_col``), and the yearly
before / after summary ``optimization_yearly_summary.csv`` (spend,
incremental KPI and ROI per calendar year and in total) that the HTML report
renders as a matrix.

.. note::
   The budget and the ROI of :func:`optimize_saturation` count money.  For
   ``treatment_type="spend"`` the treatment is the money.  For
   ``"impressions"``, ``"price"`` and ``"percentage"`` a cost function turns
   the treatment ``T_t`` of a unit into money ``C_t(T_t)`` (``COST_FUNCTIONS``:
   the unit cost of the row times the treatment, or the sales-coupled cost of
   a discount on all sales); the orchestrator selects it.  A row without
   treatment keeps none: the data do not say what its treatment would cost.

Both optimizers take the ROI threshold ``r`` either directly or from a gross
margin ``m`` (:func:`threshold_from_margin`); with a margin they also report
the incremental gross profit before and after the optimization
(:func:`incremental_gross_profit`, the chart
``*_timeseries_incremental_gross_profit_before_after.png``).

The saturation-aware part

* solves the KKT allocation: one allocation unit = one row (item x geo x
  date) inside ``opt_periods`` and ``opt_geos x opt_items``; the cap
  ``T_bar_t`` = maximum actual treatment within the unit's geo x item cell;
  the ROI threshold ``r = opt_threshold_roi`` as the per-unit cap ``T_t^r``
  (``threshold_roi_type`` ``average``: ``ROI_t(T) = theta_t fbar(T) / T >=
  r``; ``marginal``: ``theta_t fbar'(T) >= r``), ``T_bar_t^eff =
  min(T_bar_t, T_t^r)``; ``budget_mode`` ``fixed`` (``K = (1 +
  budget_increment) x actual total``, one KKT pass with a single bisection
  on the multiplier of the budget: under ``average`` the funded units share
  one marginal ROI ``mu``, under ``marginal`` unit ``t`` gets ``r_t + nu /
  m_t``, which maximizes the incremental gross profit; ``budget_reallocate``
  chooses between ``K' = K`` and ``K' = K_+`` and, under ``average``,
  between the caps ``T_bar_t^eff`` and the caps ``T_bar_t`` followed by the
  truncation ``min(T^(1), T_t^r)``) and ``roi_target`` (``T_t* =
  T_bar_t^eff``, no budget).  The former greedy "exclude below the threshold
  -> re-solve -> iterate" loop no longer exists
  (:func:`allocate_saturation_budget`);
* writes the additional columns of
  ``consolidated_1a_full_df.csv``;
* writes ``optimization_metrics.csv`` including the incremental-KPI / ROI
  columns next to the actual and optimized total cost, and the statistics
  ``threshold_roi_type``, ``budget_mode``, ``budget`` (the budget ``K``),
  ``allocated_cost`` (the money the allocation costs),
  ``unspent_budget``, ``marginal_roi_at_optimum``,
  ``n_units_excluded_negative_roi``, ``n_units_capped_by_roi``;
* draws the charts.  Each dimension (every geo, every
  item and the total) gets two two-line charts --
  ``*_original_vs_optimal_treatment.png`` (purple original vs green optimal
  treatment) and ``*_<outcome>.png`` (red original KPI vs blue estimated total
  KPI under the optimal treatment) -- plus the three before / after charts
  above; the former ``*_incremental_effect.png`` is superseded by
  ``*_timeseries_incremental_effect_before_after.png``.
"""

from collections.abc import Sequence
import dataclasses
import math
import os
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .models import saturation


def optimize(
    df_1a_consolidated: pd.DataFrame,
    treatment: str,
    treatment_amt: str,
    periods: tuple[str, str],
    threshold_roi: Union[float, Sequence[float]] = 1.0,
    other_cost_variables: Optional[Sequence[str]] = None,
    target_geo: str = "all",
    target_item: str = "all",
    outcome_col: Optional[str] = None,
    treatment_type: str = "spend",
    gross_margin: Optional[Union[float, Sequence[float]]] = None,
    threshold_record: Optional[Dict[str, Any]] = None,
    **kwargs,
):
  """Simple ROI-threshold optimization across treatments.

  Evaluates ROI per row (instance) in ``df_1a_consolidated`` across the
  specified ``periods``, cuts spend on rows with ``ROI < threshold_roi``, and
  saves aggregated metrics to ``optimization_metrics.csv`` along with
  visualization overlays highlighting the optimized spend.

  Args:
    df_1a_consolidated: Consolidated DataFrame.
    treatment: Name of the treatment variable.
    treatment_amt: Amount of treatment.
    periods: A tuple of (start_date, end_date) specifying the optimization
      periods.
    threshold_roi: Minimum ROI threshold per row for optimization (default:
      1.0): one number, or one value per row of ``df_1a_consolidated`` (the
      thresholds of a gross margin column).
    other_cost_variables: List of cost variables to consider.
    target_geo: Target geography for optimization (default: 'all').
    target_item: Target item for optimization (default: 'all').
    outcome_col: The outcome column ``Y``.  When given (and present), the
      ``<prefix>_<outcome>.png`` chart of every dimension compares the
      observed outcome with the projected outcome under the optimized spend,
      ``Y + (KPI_opt - KPI)`` -- the same chart, in the same position of the
      HTML report, as the saturation-aware optimizer's.
    treatment_type: ``"spend"`` (default), ``"impressions"``, ``"price"`` or
      ``"percentage"``.  For the other types than ``"spend"`` the yearly
      summary also reports the treatment itself (a cut row has treatment 0).
    gross_margin: The gross margin ``m`` (one number, or one value per row),
      or ``None``.  When given, the incremental gross profit before and after
      the optimization is charted and added to the outputs (see
      :func:`incremental_gross_profit`).
    threshold_record: Where ``threshold_roi`` comes from, for
      ``optimization_metrics.csv`` (see :func:`threshold_columns`).
    **kwargs: Additional configuration parameters such as date_col, geo_col,
      item_col, sales_col, and out_dir.
  """
  if other_cost_variables is None:
    other_cost_variables = []

  date_col = kwargs.get("date_col", "Date")
  geo_col = kwargs.get("geo_col", "Geo")
  item_col = kwargs.get("item_col", "Item")
  sales_col = kwargs.get("sales_col", "Sales")
  out_dir = kwargs.get("out_dir", "")

  kpi_col = f"estimated_incremental_KPI_{treatment}"

  # Ensure output directory exists
  opt_dir = os.path.join(out_dir, "007_optimization")
  os.makedirs(opt_dir, exist_ok=True)

  df_work = df_1a_consolidated.copy()
  if date_col in df_work.columns:
    df_work[date_col] = pd.to_datetime(df_work[date_col])

  start_date = pd.to_datetime(periods[0])
  end_date = pd.to_datetime(periods[1])

  # The threshold and the gross margin of every row (a scalar is repeated).
  threshold_all = pd.Series(
      _per_row(threshold_roi, len(df_work)), index=df_work.index
  )
  margin_all = (
      None
      if gross_margin is None
      else pd.Series(_per_row(gross_margin, len(df_work)), index=df_work.index)
  )
  threshold_text = _threshold_label(threshold_roi)

  # 1. Output 1: CSV metrics (threshold_roi applied per row / instance)
  df_opt = df_work[
      (df_work[date_col] >= start_date) & (df_work[date_col] <= end_date)
  ].copy()

  geos = [target_geo] if target_geo != "all" else ["all"]
  if target_geo == "all" and geo_col and geo_col in df_work.columns:
    geos.extend(sorted(df_work[geo_col].dropna().unique()))

  items = [target_item] if target_item != "all" else ["all"]
  if target_item == "all" and item_col and item_col in df_work.columns:
    items.extend(sorted(df_work[item_col].dropna().unique()))

  results = []
  for g in geos:
    for i in items:
      df_sub = df_opt.copy()
      if g != "all":
        df_sub = df_sub[df_sub[geo_col] == g]
      if i != "all":
        df_sub = df_sub[df_sub[item_col] == i]

      if df_sub.empty:
        continue

      if (
          treatment_amt not in df_sub.columns
          or kpi_col not in df_sub.columns
          or not pd.api.types.is_numeric_dtype(df_sub[treatment_amt])
          or not pd.api.types.is_numeric_dtype(df_sub[kpi_col])
      ):
        continue

      spend_vals = (
          pd.to_numeric(df_sub[treatment_amt], errors="coerce")
          .fillna(0.0)
          .to_numpy(dtype=float)
      )
      kpi_vals = (
          pd.to_numeric(df_sub[kpi_col], errors="coerce")
          .fillna(0.0)
          .to_numpy(dtype=float)
      )
      row_roi = np.divide(
          kpi_vals,
          spend_vals,
          out=np.zeros_like(kpi_vals, dtype=float),
          where=spend_vals != 0,
      )

      total_cost = float(spend_vals.sum())
      sub_threshold = threshold_all.loc[df_sub.index].to_numpy(dtype=float)
      mask = row_roi < sub_threshold
      reduction = float(spend_vals[mask].sum())
      optimized_total = total_cost - reduction

      total_cost_cv = 0.0
      for cv in other_cost_variables:
        if cv in df_sub.columns and pd.api.types.is_numeric_dtype(df_sub[cv]):
          total_cost_cv += float(
              pd.to_numeric(df_sub[cv], errors="coerce").fillna(0.0).sum()
          )

      increase_pct = reduction / total_cost_cv if total_cost_cv != 0 else 0.0

      sub_margin = (
          None
          if margin_all is None
          else margin_all.loc[df_sub.index].to_numpy(dtype=float)
      )
      threshold_cols = threshold_columns(
          sub_threshold, sub_margin, treatment_type, threshold_record
      )
      row = {
          "treatment": treatment,
          "other_cost_variables": other_cost_variables,
          "target_geo": g,
          "target_item": i,
          "periods_start_date": periods[0],
          "periods_end_date": periods[1],
          "threshold_roi": threshold_cols.pop("threshold_roi"),
          "total_cost_of_treatment_in_periods": total_cost,
          "optimized_total_cost_of_treatment_in_periods": optimized_total,
          "reduction_of_cost_of_treatment": reduction,
          "total_cost_of_other_cost_variables": total_cost_cv,
          "increase_pct_of_total_cost_of_other_cost_variables": increase_pct,
          "treatment_type": treatment_type,
      }
      row.update(threshold_cols)
      if sub_margin is not None:
        profit = incremental_gross_profit(
            kpi_vals, spend_vals, sub_margin, treatment_type
        )
        row[f"incremental_gross_profit_{treatment}"] = float(profit.sum())
        row[f"optimized_incremental_gross_profit_{treatment}"] = float(
            profit[~mask].sum()
        )
      results.append(row)

  if results:
    df_results = pd.DataFrame(results)
    df_results.to_csv(
        os.path.join(opt_dir, "optimization_metrics.csv"), index=False
    )

  # 2. Output 2: Visualization overlays
  # Generate charts for Total, Geo, and Item levels across the full dataset
  # (not just periods), aggregating the row-level optimized spend by date.
  levels_list = [("total", None)]
  if geo_col and geo_col in df_work.columns:
    for g_val in sorted(df_work[geo_col].dropna().unique()):
      levels_list.append(("geo", g_val))
  if item_col and item_col in df_work.columns:
    for i_val in sorted(df_work[item_col].dropna().unique()):
      levels_list.append(("item", i_val))

  has_roi_cols = (
      date_col in df_work.columns
      and treatment_amt in df_work.columns
      and kpi_col in df_work.columns
      and pd.api.types.is_numeric_dtype(df_work[treatment_amt])
      and pd.api.types.is_numeric_dtype(df_work[kpi_col])
  )
  opt_spend_col = "__optimized_spend__"
  opt_kpi_col = "__optimized_kpi__"
  opt_outcome_col = "__optimized_outcome__"
  opt_treatment_col = "__optimized_treatment__"
  profit_col = "__gross_profit__"
  opt_profit_col = "__optimized_gross_profit__"
  if has_roi_cols:
    spend_all = (
        pd.to_numeric(df_work[treatment_amt], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    kpi_all = (
        pd.to_numeric(df_work[kpi_col], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    row_roi_all = np.divide(
        kpi_all,
        spend_all,
        out=np.zeros_like(kpi_all, dtype=float),
        where=spend_all != 0,
    )
    in_period_all = (
        (df_work[date_col] >= start_date) & (df_work[date_col] <= end_date)
    ).to_numpy()
    keep_row_mask = (~in_period_all) | (
        row_roi_all >= threshold_all.to_numpy(dtype=float)
    )
    df_work[opt_spend_col] = np.where(keep_row_mask, spend_all, 0.0)
    # A cut row loses its spend AND the incremental KPI that spend produced.
    kpi_opt_all = np.where(keep_row_mask, kpi_all, 0.0)
    df_work[opt_kpi_col] = kpi_opt_all
    if treatment in df_work.columns:
      # A cut row has no treatment either (no discount, no impressions); a
      # kept row keeps its actual treatment.
      df_work[opt_treatment_col] = np.where(
          keep_row_mask, _numeric(df_work[treatment]), 0.0
      )
    if margin_all is not None:
      profit_all = incremental_gross_profit(
          kpi_all, spend_all, margin_all.to_numpy(dtype=float), treatment_type
      )
      df_work[profit_col] = profit_all
      df_work[opt_profit_col] = np.where(keep_row_mask, profit_all, 0.0)
    if outcome_col and outcome_col in df_work.columns:
      # Projected outcome under the optimized spend, the same bridge as the
      # saturation-aware optimizer's `optimized_<outcome>`: the observed
      # outcome plus the change in incremental KPI (here: minus the KPI of
      # the cut rows).
      y_all = (
          pd.to_numeric(df_work[outcome_col], errors="coerce")
          .fillna(0.0)
          .to_numpy(dtype=float)
      )
      df_work[opt_outcome_col] = y_all + (kpi_opt_all - kpi_all)

  agg_dict = {
      col: "sum"
      for col in [
          sales_col,
          treatment_amt,
          kpi_col,
          opt_spend_col,
          opt_kpi_col,
          outcome_col,
          opt_outcome_col,
          profit_col,
          opt_profit_col,
      ]
      if col in df_work.columns
  }
  has_profit = opt_profit_col in df_work.columns

  if date_col in df_work.columns and has_roi_cols:
    # Yearly before / after summary (spend, incremental KPI, ROI) per
    # dimension: the data behind the matrix shown under the charts in the
    # HTML report.
    write_yearly_summary(
        df_work,
        treatment=treatment,
        date_col=date_col,
        geo_col=geo_col,
        item_col=item_col,
        spend_col=treatment_amt,
        opt_spend_col=opt_spend_col,
        kpi_col=kpi_col,
        opt_kpi_col=opt_kpi_col,
        treatment_col=treatment,
        opt_treatment_col=opt_treatment_col,
        treatment_agg=treatment_aggregation(treatment_type),
        weight_col=sales_col,
        profit_col=profit_col if has_profit else None,
        opt_profit_col=opt_profit_col if has_profit else None,
        out_dir=opt_dir,
    )
    for level_type, level_val in levels_list:
      if level_type == "total":
        chart_df = df_work
        prefix = "total"
        title_prefix = "Total"
      elif level_type == "geo":
        chart_df = df_work[df_work[geo_col] == level_val]
        prefix = f"geo_{level_val}"
        title_prefix = f"[{level_val}]"
      elif level_type == "item":
        chart_df = df_work[df_work[item_col] == level_val]
        prefix = f"item_{level_val}"
        title_prefix = f"[{level_val}]"
      else:
        continue

      if chart_df.empty or not agg_dict:
        continue

      df_ts = (
          chart_df.groupby(date_col, as_index=False, observed=False)
          .agg(agg_dict)
          .sort_values(date_col)
      )

      if opt_spend_col not in df_ts.columns:
        continue
      green_line = df_ts[opt_spend_col].to_numpy(dtype=float)

      fig, (ax,) = _timeseries_figure(1)

      if treatment_amt in df_ts.columns:
        ax.plot(
            df_ts[date_col],
            df_ts[treatment_amt],
            color="purple",
            alpha=0.8,
            linewidth=3,
            label=f"Spend ({treatment_amt})",
        )
      if kpi_col in df_ts.columns:
        ax.plot(
            df_ts[date_col],
            df_ts[kpi_col],
            color="red",
            linewidth=2,
            label=f"Est. Incremental Sales ({kpi_col})",
        )

      # Add the new threshold line and fill
      ax.plot(
          df_ts[date_col],
          green_line,
          color="darkgreen",
          linewidth=3,
          label=f"improved_Spend_with_roi_{threshold_text}",
      )
      ax.fill_between(
          df_ts[date_col],
          df_ts[treatment_amt],
          green_line,
          color="green",
          alpha=0.3,
          label="Reduced Spend",
      )
      _mark_period(ax, start_date, end_date)

      _style_timeseries_panel(
          ax,
          f"{title_prefix} Time Series with ROI Optimization"
          f" (Threshold={threshold_text})",
          "Amount",
      )
      _style_date_axis(ax)

      out_path = os.path.join(opt_dir, f"{prefix}_timeseries_spend_vs_est.png")
      fig.savefig(out_path, dpi=200)
      plt.close(fig)

      # `<prefix>_<outcome>.png`: observed vs projected outcome, the chart
      # the saturation-aware optimizer shows in this position (skipped when
      # no `outcome_col` was given).
      _plot_outcome_chart(
          df_ts,
          date_col=date_col,
          prefix=prefix,
          title_prefix=title_prefix,
          outcome_col=outcome_col,
          opt_outcome_col=opt_outcome_col,
          opt_dir=opt_dir,
          threshold_roi=threshold_roi,
          start_date=start_date,
          end_date=end_date,
      )

      plot_before_after_charts(
          df_ts,
          date_col=date_col,
          prefix=prefix,
          title_prefix=title_prefix,
          spend_col=treatment_amt,
          opt_spend_col=opt_spend_col,
          kpi_col=kpi_col,
          opt_kpi_col=opt_kpi_col,
          opt_dir=opt_dir,
          threshold_roi=threshold_roi,
          start_date=start_date,
          end_date=end_date,
          profit_col=profit_col if has_profit else None,
          opt_profit_col=opt_profit_col if has_profit else None,
      )


# =============================================================================
# Before / after optimization: the 2-row spend chart and the yearly summary.
# Shared by the simple optimizer (:func:`optimize`) and the saturation-aware
# optimizer (:func:`optimize_saturation`).
# =============================================================================

# One row per (dimension, level, year | "Total"): spend, incremental KPI and
# ROI before and after the optimization.  Read by the HTML report to render
# the yearly matrix under the before / after chart.
YEARLY_SUMMARY_CSV = "optimization_yearly_summary.csv"
YEARLY_SUMMARY_COLUMNS = (
    "treatment",
    "dimension",
    "level",
    "year",
    "spend_before",
    "incremental_kpi_before",
    "roi_before",
    "spend_after",
    "incremental_kpi_after",
    "roi_after",
    # Non-spend treatments only (empty otherwise): the treatment itself,
    # aggregated as `treatment_aggregation` says.
    "treatment_aggregation",
    "treatment_before",
    "treatment_after",
    # Only when a gross margin was given (empty otherwise).
    "incremental_gross_profit_before",
    "incremental_gross_profit_after",
)

# How the treatment of several rows becomes one number on the treatment chart
# and in the yearly summary of a non-spend treatment.
TREATMENT_AGG_SUM = "sum"
TREATMENT_AGG_WEIGHTED_MEAN = "sales_weighted_mean"

# The treatment types whose cost is a discount that the net sales already
# exclude; the cost of the other types is paid outside the sales.
DISCOUNT_TREATMENT_TYPES = ("price", "percentage")


def treatment_aggregation(treatment_type: str) -> Optional[str]:
  """Returns how the treatment of several rows is aggregated.

  Impressions add up.  A ``percentage`` or a ``price`` gap does not: their
  aggregate is the mean with the actual sales of the rows as weights.  For
  ``spend`` the treatment is the cost, which is reported already.

  Args:
    treatment_type: ``"spend"``, ``"impressions"``, ``"price"`` or
      ``"percentage"``.

  Returns:
    ``TREATMENT_AGG_SUM``, ``TREATMENT_AGG_WEIGHTED_MEAN``, or ``None`` for
    ``"spend"`` (no separate treatment output).
  """
  if treatment_type == "impressions":
    return TREATMENT_AGG_SUM
  if treatment_type in DISCOUNT_TREATMENT_TYPES:
    return TREATMENT_AGG_WEIGHTED_MEAN
  return None


def _aggregate_treatment(values: Any, weights: Any, how: str) -> float:
  """Aggregates the treatment of a set of rows into one number.

  Args:
    values: The treatment of every row.
    weights: The actual sales of every row (``None``: equal weights); only
      used by ``TREATMENT_AGG_WEIGHTED_MEAN``.
    how: ``TREATMENT_AGG_SUM`` or ``TREATMENT_AGG_WEIGHTED_MEAN``.

  Returns:
    The sum, or the weighted mean (the plain mean when no row has a positive
    weight; ``0`` without rows).
  """
  values = _numeric(values)
  if how == TREATMENT_AGG_SUM:
    return float(values.sum())
  if not values.size:
    return 0.0
  if weights is not None:
    w = np.maximum(_numeric(weights), 0.0)
    total = float(w.sum())
    if total > 0.0:
      return float((w * values).sum() / total)
  return float(values.mean())


def _per_row(value: Any, n_rows: int) -> np.ndarray:
  """``value`` as a float array of length ``n_rows`` (a scalar is repeated)."""
  arr = np.asarray(value, dtype=float)
  if arr.ndim == 0:
    return np.full(n_rows, float(arr))
  arr = arr.reshape(-1)
  if arr.shape[0] != n_rows:
    raise ValueError(
        f"Expected one value per row ({n_rows}), got {arr.shape[0]} values."
    )
  return arr.astype(float, copy=True)


def _threshold_label(threshold_roi: Any) -> str:
  """The ROI threshold as chart text: its value, or ``per row``."""
  if isinstance(threshold_roi, (int, np.integer)) and not isinstance(
      threshold_roi, bool
  ):
    return f"{threshold_roi}"
  arr = np.asarray(threshold_roi, dtype=float)
  if arr.ndim == 0:
    return f"{round(float(arr), 6)}"
  finite = arr[np.isfinite(arr)]
  if finite.size and bool(np.all(finite == finite[0])):
    return f"{round(float(finite[0]), 6)}"
  return "per row"


def _constant_threshold(threshold_roi: Any) -> Optional[float]:
  """The single value of the ROI threshold, or ``None`` when it varies."""
  if threshold_roi is None:
    return None
  arr = np.asarray(threshold_roi, dtype=float)
  if arr.ndim == 0:
    return float(arr)
  finite = arr[np.isfinite(arr)]
  if finite.size and bool(np.all(finite == finite[0])):
    return float(finite[0])
  return None


def threshold_from_margin(gross_margin: Any, treatment_type: str) -> np.ndarray:
  """Returns the break-even ROI threshold ``r`` of a gross margin ``m``.

  The outcome is taken to be net sales (sales after discounts).

  * ``spend`` / ``impressions``: the cost is paid outside the sales, so one
    unit of cost breaks even at ``r = 1 / m`` units of incremental sales.
  * ``price`` / ``percentage``: the cost ``C`` is a discount that the net
    sales ``S`` already exclude.  Without the discount the sales would be
    ``S + C`` and the cost of goods ``(1 - m)(S + C)``, so the gross profit is
    ``S - (1 - m)(S + C) = m S - (1 - m) C`` and one unit of cost breaks even
    at ``r = (1 - m) / m``.

  Args:
    gross_margin: ``m`` with ``0 < m < 1`` (scalar or array).
    treatment_type: The treatment type.

  Returns:
    ``r``, shaped like ``gross_margin``.
  """
  m = np.asarray(gross_margin, dtype=float)
  if treatment_type in DISCOUNT_TREATMENT_TYPES:
    return (1.0 - m) / m
  return 1.0 / m


def margin_from_threshold(threshold: Any, treatment_type: str) -> np.ndarray:
  """Returns the gross margin ``m`` whose break-even ROI is ``threshold``.

  The inverse of :func:`threshold_from_margin`: ``m = 1 / r`` for ``spend`` /
  ``impressions`` and ``m = 1 / (1 + r)`` for ``price`` / ``percentage``.  A
  threshold and a gross margin are therefore the same number in two forms.

  Args:
    threshold: ``r >= 0`` (scalar or array).
    treatment_type: The treatment type.

  Returns:
    ``m``, shaped like ``threshold`` (``inf`` where ``r = 0`` for ``spend`` /
    ``impressions``: no margin breaks even at a threshold of 0).
  """
  r = np.asarray(threshold, dtype=float)
  with np.errstate(divide="ignore"):
    if treatment_type in DISCOUNT_TREATMENT_TYPES:
      return 1.0 / (1.0 + r)
    return 1.0 / r


def threshold_formula(treatment_type: str) -> str:
  """The formula of :func:`threshold_from_margin` as text."""
  if treatment_type in DISCOUNT_TREATMENT_TYPES:
    return "(1 - m) / m"
  return "1 / m"


def incremental_gross_profit(
    incremental_kpi: Any, cost: Any, gross_margin: Any, treatment_type: str
) -> np.ndarray:
  """Returns the incremental gross profit of every row.

  ``m * KPI - cost`` for ``spend`` / ``impressions`` and ``m * KPI - (1 - m)
  * cost`` for ``price`` / ``percentage`` (see :func:`threshold_from_margin`
  for the derivation), with the outcome in net sales.

  Args:
    incremental_kpi: The incremental outcome of every row.
    cost: The cost of every row.
    gross_margin: ``m`` (scalar, or one value per row).
    treatment_type: The treatment type.

  Returns:
    The incremental gross profit per row.
  """
  kpi = np.asarray(incremental_kpi, dtype=float)
  cost = np.asarray(cost, dtype=float)
  m = np.asarray(gross_margin, dtype=float)
  cost_share = (1.0 - m) if treatment_type in DISCOUNT_TREATMENT_TYPES else 1.0
  return m * kpi - cost_share * cost


def discount_cost_matches_sales(sales: Any, rate: Any, cost: Any) -> np.ndarray:
  """Whether the cost of every row equals ``sales * d / (1 - d)``.

  ``sales * d / (1 - d)`` is the money a discount at the rate ``d`` on ALL
  sales of a row gives away (``sales`` are the sales after the discount); it
  is what ``preprocessing.features.create_amount_from_pct`` computes.  A cost
  column that satisfies it on every row is such a discount, and the
  sales-coupled cost function applies; a coupon that only part of the sales
  redeems does not satisfy it.

  Args:
    sales: The sales of every row (after the discount).
    rate: The discount rate ``d`` of every row (below 1).
    cost: The cost column of every row.

  Returns:
    One boolean per row: True where the two values differ by at most
    ``COST_FORMULA_TOLERANCE`` times the larger of them (a row with ``d = 0``
    and no cost matches); False where a value is missing or the rate is 1 or
    more.
  """
  sales = pd.to_numeric(pd.Series(sales), errors="coerce").to_numpy(dtype=float)
  rate = pd.to_numeric(pd.Series(rate), errors="coerce").to_numpy(dtype=float)
  cost = pd.to_numeric(pd.Series(cost), errors="coerce").to_numpy(dtype=float)
  with np.errstate(divide="ignore", invalid="ignore"):
    expected = sales * rate / (1.0 - rate)
    bound = COST_FORMULA_TOLERANCE * np.maximum(np.abs(cost), np.abs(expected))
    close = np.abs(cost - expected) <= bound
  finite = np.isfinite(sales) & np.isfinite(rate) & np.isfinite(cost)
  return finite & (rate < 1.0) & close


def threshold_columns(
    threshold: Any,
    gross_margin: Any,
    treatment_type: str,
    record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
  """The columns of ``optimization_metrics.csv`` that describe the threshold.

  Args:
    threshold: The ROI threshold ``r`` of the rows a metrics row aggregates
      (scalar or array).
    gross_margin: The gross margin ``m`` of the same rows, or ``None`` when
      the threshold was given directly.
    treatment_type: The treatment type.
    record: ``{"source": "opt_threshold_roi" | "opt_gross_margin" |
      "default", "formula": ..., "threshold_roi_column": ...,
      "gross_margin_column": ...}`` as resolved by the orchestrator (``None``:
      the threshold was passed directly).

  Returns:
    ``threshold_roi`` (the median over the rows; all rows share one value
    unless the threshold or the margin is a column) with its minimum and
    maximum, where it comes from, the threshold column, the gross margin with
    its minimum and maximum, the margin column and -- without a margin -- the
    gross margin at which the threshold is the break-even point
    (``implied_gross_margin``; empty when no margin in ``(0, 1]`` breaks even
    at that threshold).
  """
  record = dict(record or {})
  thr = np.asarray(threshold, dtype=float).reshape(-1)
  thr = thr[np.isfinite(thr)]
  out: Dict[str, Any] = {
      "threshold_roi": float(np.median(thr)) if thr.size else None,
      "threshold_roi_min": float(thr.min()) if thr.size else None,
      "threshold_roi_max": float(thr.max()) if thr.size else None,
      "threshold_roi_source": record.get("source", "opt_threshold_roi"),
      "threshold_roi_column": record.get("threshold_roi_column"),
      "threshold_roi_formula": record.get("formula"),
      "gross_margin": None,
      "gross_margin_min": None,
      "gross_margin_max": None,
      "gross_margin_column": record.get("gross_margin_column"),
      "implied_gross_margin": None,
  }
  if gross_margin is not None:
    m = np.asarray(gross_margin, dtype=float).reshape(-1)
    m = m[np.isfinite(m)]
    if m.size:
      out["gross_margin"] = float(np.median(m))
      out["gross_margin_min"] = float(m.min())
      out["gross_margin_max"] = float(m.max())
  elif thr.size:
    implied = float(
        margin_from_threshold(float(np.median(thr)), treatment_type)
    )
    if implied <= 1.0:
      out["implied_gross_margin"] = implied
  return out


def _dimension_levels(
    frame: pd.DataFrame, geo_col: Optional[str], item_col: Optional[str]
) -> List[Tuple[str, Any]]:
  """``[("total", None), ("geo", g), ..., ("item", i), ...]`` of ``frame``."""
  levels: List[Tuple[str, Any]] = [("total", None)]
  if geo_col and geo_col in frame.columns:
    for value in sorted(frame[geo_col].dropna().unique()):
      levels.append(("geo", value))
  if item_col and item_col in frame.columns:
    for value in sorted(frame[item_col].dropna().unique()):
      levels.append(("item", value))
  return levels


def yearly_summary_frame(
    df_work: pd.DataFrame,
    treatment: str,
    date_col: str,
    geo_col: Optional[str],
    item_col: Optional[str],
    spend_col: str,
    opt_spend_col: str,
    kpi_col: str,
    opt_kpi_col: str,
    treatment_col: Optional[str] = None,
    opt_treatment_col: Optional[str] = None,
    treatment_agg: Optional[str] = None,
    weight_col: Optional[str] = None,
    profit_col: Optional[str] = None,
    opt_profit_col: Optional[str] = None,
) -> pd.DataFrame:
  """Builds the yearly before / after summary of an optimization.

  For every dimension (``total``, each geo, each item) and every calendar
  year of the frame plus a ``Total`` row: the spend, the incremental KPI and
  their ratio (ROI) before the optimization (the actual columns) and after it
  (the ``opt_*`` columns).  Rows outside the optimization period keep their
  actual values in the ``opt_*`` columns, so the yearly totals describe the
  whole data set exactly like the time-series charts do.

  Args:
    df_work: Row-level frame carrying all the columns below.
    treatment: Treatment column name (recorded in the ``treatment`` column).
    date_col: Date column (parsed with ``pd.to_datetime``).
    geo_col: Optional geography column.
    item_col: Optional item column.
    spend_col: Actual spend column.
    opt_spend_col: Optimized spend column.
    kpi_col: ``estimated_incremental_KPI_<treatment>``.
    opt_kpi_col: Optimized incremental KPI column.
    treatment_col: Actual treatment column of a non-spend treatment (``None``:
      no treatment rows).
    opt_treatment_col: Optimized treatment column.
    treatment_agg: How the treatment is aggregated
      (:func:`treatment_aggregation`).
    weight_col: The actual sales, the weights of the weighted mean.
    profit_col: Incremental gross profit before the optimization (``None``: no
      gross margin was given).
    opt_profit_col: Incremental gross profit after the optimization.

  Returns:
    A frame with :data:`YEARLY_SUMMARY_COLUMNS`.
  """
  with_treatment = bool(
      treatment_agg
      and treatment_col in df_work.columns
      and opt_treatment_col in df_work.columns
  )
  with_profit = (
      profit_col in df_work.columns and opt_profit_col in df_work.columns
  )

  def _col(frame: pd.DataFrame, name: str) -> np.ndarray:
    if name not in frame.columns:
      return np.zeros(len(frame), dtype=float)
    return pd.to_numeric(frame[name], errors="coerce").fillna(0.0).to_numpy()

  dates = pd.to_datetime(df_work[date_col], errors="coerce")
  years = dates.dt.year
  rows = []
  for dim, level in _dimension_levels(df_work, geo_col, item_col):
    if dim == "total":
      mask = np.ones(len(df_work), dtype=bool)
    elif dim == "geo":
      mask = (df_work[geo_col] == level).to_numpy()
    else:
      mask = (df_work[item_col] == level).to_numpy()
    sub = df_work.loc[mask]
    sub_years = years.loc[mask]
    year_values = [int(y) for y in sorted(sub_years.dropna().unique())]
    for year in year_values + ["Total"]:
      part = sub if year == "Total" else sub.loc[(sub_years == year).to_numpy()]
      spend_before = float(_col(part, spend_col).sum())
      kpi_before = float(_col(part, kpi_col).sum())
      spend_after = float(_col(part, opt_spend_col).sum())
      kpi_after = float(_col(part, opt_kpi_col).sum())
      rows.append({
          "treatment": treatment,
          "dimension": dim,
          "level": "all" if level is None else level,
          "year": str(year),
          "spend_before": spend_before,
          "incremental_kpi_before": kpi_before,
          "roi_before": kpi_before / spend_before if spend_before else 0.0,
          "spend_after": spend_after,
          "incremental_kpi_after": kpi_after,
          "roi_after": kpi_after / spend_after if spend_after else 0.0,
      })
      if with_treatment:
        weights = (
            part[weight_col]
            if weight_col and weight_col in part.columns
            else None
        )
        rows[-1].update({
            "treatment_aggregation": treatment_agg,
            "treatment_before": _aggregate_treatment(
                part[treatment_col], weights, treatment_agg
            ),
            "treatment_after": _aggregate_treatment(
                part[opt_treatment_col], weights, treatment_agg
            ),
        })
      if with_profit:
        rows[-1].update({
            "incremental_gross_profit_before": float(
                _col(part, profit_col).sum()
            ),
            "incremental_gross_profit_after": float(
                _col(part, opt_profit_col).sum()
            ),
        })
  return pd.DataFrame(rows, columns=list(YEARLY_SUMMARY_COLUMNS))


def write_yearly_summary(df_work: pd.DataFrame, out_dir: str, **kwargs) -> str:
  """Writes :data:`YEARLY_SUMMARY_CSV` into ``out_dir``.

  Args:
    df_work: See :func:`yearly_summary_frame`.
    out_dir: Destination directory (``.../007_optimization``).
    **kwargs: Forwarded to :func:`yearly_summary_frame`.

  Returns:
    The CSV path.
  """
  os.makedirs(out_dir, exist_ok=True)
  path = os.path.join(out_dir, YEARLY_SUMMARY_CSV)
  yearly_summary_frame(df_work, **kwargs).to_csv(path, index=False)
  return path


# -----------------------------------------------------------------------------
# Shared geometry of every 007_optimization time-series chart.
#
# All charts of the folder -- the single-panel `*_timeseries_spend_vs_est.png`
# and saturation charts as well as the stacked before / after charts -- are
# built from 24 inch wide panels with margins fixed in INCHES.  The x axis of
# every png therefore starts and ends at the same pixel column whatever the
# width of its y tick labels, so the dates line up exactly when the HTML
# report stacks the images at a common width.  The single-panel charts are
# 10 in tall; every panel of the stacked before / after charts (spend,
# incremental effect, ROI) is exactly half that, so a before / after pair is
# as tall as one single-panel chart.
# -----------------------------------------------------------------------------
_TS_PANEL_WIDTH_IN = 24.0
_TS_PANEL_HEIGHT_IN = 10.0
_TS_MARGIN_LEFT_IN = 1.7  # y label + tick labels
_TS_MARGIN_RIGHT_IN = 0.4
_TS_MARGIN_TOP_IN = 0.9  # panel title
_TS_MARGIN_BOTTOM_IN = 1.7  # rotated date labels + x label
_TS_PANEL_GAP_IN = 1.3  # room for the title of the lower panel
# Height of each panel of the three stacked before / after charts.  A single
# constant so the spend, incremental effect and ROI panels always match.
_TS_BEFORE_AFTER_PANEL_HEIGHT_IN = _TS_PANEL_HEIGHT_IN / 2.0

# Colours of the before (red) / after (blue) lines and of the fill under them.
_BEFORE_COLOR, _BEFORE_FILL = "red", "#f4b6b6"
_AFTER_COLOR, _AFTER_FILL = "blue", "#b6c8f4"


def _timeseries_figure(n_panels: int, panel_height_in: Optional[float] = None):
  """A figure of ``n_panels`` stacked 24 in wide panels sharing the x axis.

  Args:
    n_panels: Number of vertically stacked panels.
    panel_height_in: Height of every panel in inches; defaults to the 10 in of
      ``*_timeseries_spend_vs_est.png``.  The width and the margins never
      change, so the x axis keeps its exact layout whatever the height.

  Returns:
    ``(fig, axes)`` with ``axes`` a list of length ``n_panels``, top first.
  """
  width = _TS_PANEL_WIDTH_IN
  panel_h = _TS_PANEL_HEIGHT_IN if panel_height_in is None else panel_height_in
  height = (
      n_panels * panel_h
      + (n_panels - 1) * _TS_PANEL_GAP_IN
      + _TS_MARGIN_TOP_IN
      + _TS_MARGIN_BOTTOM_IN
  )
  fig, axes = plt.subplots(
      n_panels,
      1,
      figsize=(width, height),
      sharex=True,
      squeeze=False,
      gridspec_kw={
          "left": _TS_MARGIN_LEFT_IN / width,
          "right": 1.0 - _TS_MARGIN_RIGHT_IN / width,
          "top": 1.0 - _TS_MARGIN_TOP_IN / height,
          "bottom": _TS_MARGIN_BOTTOM_IN / height,
          "hspace": _TS_PANEL_GAP_IN / panel_h,
      },
  )
  return fig, list(axes[:, 0])


def _style_timeseries_panel(ax, title: str, y_label: str) -> None:
  """Title, y label, tick size, legend and grid shared by every panel."""
  ax.set_title(title, fontsize=24)
  ax.set_ylabel(y_label, fontsize=20)
  ax.tick_params(axis="y", labelsize=16)
  ax.legend(fontsize=16, loc="upper left")
  ax.grid(True, alpha=0.3)


def _style_date_axis(ax) -> None:
  """The shared date axis: Monday ticks, ``%Y/%m/%d`` labels rotated 90."""
  ax.set_xlabel("Date", fontsize=20)
  ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
  ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y/%m/%d"))
  plt.setp(ax.get_xticklabels(), rotation=90, fontsize=12)


# The optimization period on every 007_optimization chart: a translucent
# light-green band between its start and end dates (legend entry
# "Optimization Period") with dashed grey edges.
_PERIOD_FILL = "lightgreen"
_PERIOD_FILL_ALPHA = 0.25
_PERIOD_LABEL = "Optimization Period"


def _mark_period(ax, start_date: Any, end_date: Any) -> None:
  """Shades the optimization period and marks its start and end.

  A translucent light-green band (``_PERIOD_LABEL`` in the legend) spans the
  period behind every other artist; dashed grey lines mark its edges.
  Nothing is drawn when either date is ``None``.

  Args:
    ax: The axes of a date-indexed panel.
    start_date: Inclusive start of the optimization period.
    end_date: Inclusive end of the optimization period.
  """
  if start_date is not None and end_date is not None:
    ax.axvspan(
        start_date,
        end_date,
        color=_PERIOD_FILL,
        alpha=_PERIOD_FILL_ALPHA,
        zorder=0,
        label=_PERIOD_LABEL,
    )
    ax.axvline(start_date, color="grey", linestyle="--", alpha=0.6)
    ax.axvline(end_date, color="grey", linestyle="--", alpha=0.6)


def _numeric(values: Any) -> np.ndarray:
  """``values`` as a float array with NaN / non-numeric entries set to 0."""
  return (
      pd.to_numeric(pd.Series(values), errors="coerce")
      .fillna(0.0)
      .to_numpy(dtype=float)
  )


def _ratio(numerator: Any, denominator: Any) -> np.ndarray:
  """Elementwise ``numerator / denominator`` with ``0`` where the latter is 0.

  The pipeline's ROI convention (``optimization_yearly_summary.csv``, the ROI
  bar charts): a date without spend has ROI ``0``, not NaN.

  Args:
    numerator: The incremental KPI values.
    denominator: The spend values.

  Returns:
    The ratio array.
  """
  numerator = np.asarray(numerator, dtype=float)
  denominator = np.asarray(denominator, dtype=float)
  return np.divide(
      numerator,
      denominator,
      out=np.zeros_like(numerator, dtype=float),
      where=denominator != 0,
  )


def _plot_before_after_panels(
    dates: Any,
    before: Any,
    after: Any,
    out_path: str,
    titles: Tuple[str, str],
    labels: Tuple[str, str],
    colors: Tuple[str, str],
    fills: Tuple[str, str],
    y_label: str,
    start_date: Any = None,
    end_date: Any = None,
    reference: Optional[Tuple[float, str]] = None,
    panel_height_in: float = _TS_BEFORE_AFTER_PANEL_HEIGHT_IN,
) -> None:
  """Two stacked panels on an IDENTICAL vertical scale: before on top.

  Both panels belong to the shared 007 geometry, i.e. each one has exactly the
  width and x-axis layout of ``*_timeseries_spend_vs_est.png`` and, by
  default, half its height.  The y limits come from the data alone, so the
  vertical scale does not depend on the panel height.

  Args:
    dates: The x values (date column of the aggregated frame).
    before: Series before the optimization (top panel).
    after: Series after the optimization (bottom panel).
    out_path: Destination png path.
    titles: ``(top title, bottom title)``.
    labels: ``(top legend label, bottom legend label)``.
    colors: ``(top line colour, bottom line colour)``.
    fills: ``(top fill colour, bottom fill colour)`` under the lines.
    y_label: Y-axis label of both panels.
    start_date: Optional inclusive start of the optimization period (shaded
      band with dashed edges on both panels, see :func:`_mark_period`).
    end_date: Optional inclusive end of the optimization period.
    reference: Optional ``(value, label)`` horizontal reference line drawn on
      both panels (e.g. the ROI threshold).
    panel_height_in: Height of each panel in inches (default: half the 10 in
      of ``*_timeseries_spend_vs_est.png``, shared by the spend, incremental
      effect and ROI charts).
  """
  before = _numeric(before)
  after = _numeric(after)
  extremes = [before.max(), after.max(), before.min(), after.min(), 0.0]
  if reference is not None:
    extremes.append(float(reference[0]))
  y_max = float(np.nanmax(extremes))
  y_max = y_max * 1.08 if y_max > 0 else 1.0
  y_min = float(np.nanmin(extremes))
  y_min = y_min * 1.08 if y_min < 0 else 0.0

  fig, (ax_top, ax_bot) = _timeseries_figure(2, panel_height_in)
  for ax, values, color, fill, label, title in (
      (ax_top, before, colors[0], fills[0], labels[0], titles[0]),
      (ax_bot, after, colors[1], fills[1], labels[1], titles[1]),
  ):
    ax.plot(dates, values, color=color, linewidth=3, label=label)
    ax.fill_between(dates, 0.0, values, color=fill, alpha=0.5)
    if reference is not None:
      ax.axhline(
          reference[0],
          color="black",
          linestyle=":",
          linewidth=1.5,
          label=reference[1],
      )
    _mark_period(ax, start_date, end_date)
    ax.set_ylim(y_min, y_max)
    _style_timeseries_panel(ax, title, y_label)
  _style_date_axis(ax_bot)
  fig.savefig(out_path, dpi=200)
  plt.close(fig)


def _threshold_text(threshold_roi: Any) -> str:
  if threshold_roi is None:
    return ""
  return f" (Threshold={_threshold_label(threshold_roi)})"


# What the ROI threshold of the saturation-aware optimizer bounds, as the text
# next to the threshold line of the ROI chart.
_THRESHOLD_TYPE_TEXT = {
    "average": "bounds the ROI of every unit",
    "marginal": "bounds the marginal ROI of every unit",
}


def plot_spend_before_after(
    df_ts: pd.DataFrame,
    date_col: str,
    spend_col: str,
    opt_spend_col: str,
    out_path: str,
    title_prefix: str,
    spend_label: str,
    threshold_roi: Optional[float] = None,
    start_date: Any = None,
    end_date: Any = None,
) -> None:
  """Writes ``<prefix>_timeseries_spend_before_after.png``.

  Two charts stacked vertically (2 rows x 1 column) on an IDENTICAL vertical
  scale: the actual spend (``treatment_spend_cols``) on top and the optimized
  spend below, so the size of every cut (or increase) can be read directly.
  Each panel has the width and x-axis layout of
  ``*_timeseries_spend_vs_est.png`` and exactly half its height -- the same
  panel size as the incremental effect and ROI charts, so the three before /
  after charts stack evenly.

  Args:
    df_ts: Date-aggregated frame of one dimension, sorted by date.
    date_col: Date column.
    spend_col: Actual spend column.
    opt_spend_col: Optimized spend column.
    out_path: Destination png path.
    title_prefix: ``Total`` / ``[<geo>]`` / ``[<item>]``.
    spend_label: Legend label of the actual spend line.
    threshold_roi: The ROI floor, annotated in the title when given.
    start_date: Optional inclusive start of the optimization period (dashed
      marker on both charts).
    end_date: Optional inclusive end of the optimization period.
  """
  if spend_col not in df_ts.columns or opt_spend_col not in df_ts.columns:
    return
  _plot_before_after_panels(
      df_ts[date_col],
      df_ts[spend_col],
      df_ts[opt_spend_col],
      out_path,
      titles=(
          f"{title_prefix} Spend before optimization",
          f"{title_prefix} Spend after optimization"
          f"{_threshold_text(threshold_roi)}",
      ),
      labels=(spend_label, "Optimized spend"),
      colors=("purple", "darkgreen"),
      fills=("#d8b4e2", "#b7dfb9"),
      y_label="Amount",
      start_date=start_date,
      end_date=end_date,
  )


def plot_incremental_effect_before_after(
    df_ts: pd.DataFrame,
    date_col: str,
    kpi_col: str,
    opt_kpi_col: str,
    out_path: str,
    title_prefix: str,
    threshold_roi: Optional[float] = None,
    start_date: Any = None,
    end_date: Any = None,
) -> None:
  """Writes ``<prefix>_timeseries_incremental_effect_before_after.png``.

  Two line charts stacked vertically on an IDENTICAL vertical scale: the
  estimated incremental effect of the actual spend (red, top) and the
  incremental effect under the optimized spend (blue, bottom).  Each panel has
  the width and x-axis layout of ``*_timeseries_spend_vs_est.png`` and exactly
  half its height, so the pair gives an at-a-glance overview.

  Args:
    df_ts: Date-aggregated frame of one dimension, sorted by date.
    date_col: Date column.
    kpi_col: ``estimated_incremental_KPI_<treatment>``.
    opt_kpi_col: Incremental KPI under the optimized spend.
    out_path: Destination png path.
    title_prefix: ``Total`` / ``[<geo>]`` / ``[<item>]``.
    threshold_roi: The ROI floor, annotated in the title when given.
    start_date: Optional inclusive start of the optimization period.
    end_date: Optional inclusive end of the optimization period.
  """
  if kpi_col not in df_ts.columns or opt_kpi_col not in df_ts.columns:
    return
  _plot_before_after_panels(
      df_ts[date_col],
      df_ts[kpi_col],
      df_ts[opt_kpi_col],
      out_path,
      titles=(
          f"{title_prefix} Incremental Effect before optimization",
          f"{title_prefix} Incremental Effect after optimization"
          f"{_threshold_text(threshold_roi)}",
      ),
      labels=(
          f"Incremental Effect before optimization ({kpi_col})",
          "Incremental Effect after optimization",
      ),
      colors=(_BEFORE_COLOR, _AFTER_COLOR),
      fills=(_BEFORE_FILL, _AFTER_FILL),
      y_label="Incremental KPI",
      start_date=start_date,
      end_date=end_date,
  )


def plot_roi_before_after(
    df_ts: pd.DataFrame,
    date_col: str,
    spend_col: str,
    opt_spend_col: str,
    kpi_col: str,
    opt_kpi_col: str,
    out_path: str,
    title_prefix: str,
    threshold_roi: Any = None,
    start_date: Any = None,
    end_date: Any = None,
    threshold_roi_type: Optional[str] = None,
) -> None:
  """Writes ``<prefix>_timeseries_roi_before_after.png``.

  Two line charts stacked vertically on an IDENTICAL vertical scale: the ROI
  of every date before the optimization (red, top; incremental KPI / spend of
  the date, ``0`` when the spend is ``0``) and after it (blue, bottom;
  optimized incremental KPI / optimized spend).  The ROI threshold is drawn as
  a dotted reference line on both panels.  Each panel has the width and x-axis
  layout of ``*_timeseries_spend_vs_est.png`` and exactly half its height.

  Args:
    df_ts: Date-aggregated frame of one dimension, sorted by date.
    date_col: Date column.
    spend_col: Actual spend column.
    opt_spend_col: Optimized spend column.
    kpi_col: ``estimated_incremental_KPI_<treatment>``.
    opt_kpi_col: Incremental KPI under the optimized spend.
    out_path: Destination png path.
    title_prefix: ``Total`` / ``[<geo>]`` / ``[<item>]``.
    threshold_roi: The ROI floor (reference line, title).  A threshold that
      differs by row (a gross margin column) has no reference line.
    start_date: Optional inclusive start of the optimization period.
    end_date: Optional inclusive end of the optimization period.
    threshold_roi_type: ``"average"`` or ``"marginal"`` (the saturation-aware
      optimizer; named next to the reference line), or ``None`` (the simple
      optimizer, whose response is linear: the two coincide).
  """
  needed = (spend_col, opt_spend_col, kpi_col, opt_kpi_col)
  if any(col not in df_ts.columns for col in needed):
    return
  roi_before = _ratio(_numeric(df_ts[kpi_col]), _numeric(df_ts[spend_col]))
  roi_after = _ratio(
      _numeric(df_ts[opt_kpi_col]), _numeric(df_ts[opt_spend_col])
  )
  reference = None
  threshold_value = _constant_threshold(threshold_roi)
  if threshold_value is not None:
    type_text = _THRESHOLD_TYPE_TEXT.get(threshold_roi_type)
    label = f"ROI threshold = {_threshold_label(threshold_roi)}"
    if type_text:
      label += f" ({threshold_roi_type}: {type_text})"
    reference = (threshold_value, label)
  _plot_before_after_panels(
      df_ts[date_col],
      roi_before,
      roi_after,
      out_path,
      titles=(
          f"{title_prefix} ROI before optimization",
          f"{title_prefix} ROI after optimization"
          f"{_threshold_text(threshold_roi)}",
      ),
      labels=(
          f"ROI before optimization ({kpi_col} / {spend_col})",
          "ROI after optimization",
      ),
      colors=(_BEFORE_COLOR, _AFTER_COLOR),
      fills=(_BEFORE_FILL, _AFTER_FILL),
      y_label="ROI",
      start_date=start_date,
      end_date=end_date,
      reference=reference,
  )


def plot_gross_profit_before_after(
    df_ts: pd.DataFrame,
    date_col: str,
    profit_col: str,
    opt_profit_col: str,
    out_path: str,
    title_prefix: str,
    threshold_roi: Any = None,
    start_date: Any = None,
    end_date: Any = None,
) -> None:
  """Writes ``<prefix>_timeseries_incremental_gross_profit_before_after.png``.

  Two line charts stacked vertically on an IDENTICAL vertical scale: the
  incremental gross profit of the actual spend (red, top) and under the
  optimized spend (blue, bottom) -- the layout and the colours of the
  incremental effect chart, because both are results of the decision.  Only
  written when a gross margin was given (:func:`incremental_gross_profit`).

  Args:
    df_ts: Date-aggregated frame of one dimension, sorted by date.
    date_col: Date column.
    profit_col: Incremental gross profit before the optimization.
    opt_profit_col: Incremental gross profit after the optimization.
    out_path: Destination png path.
    title_prefix: ``Total`` / ``[<geo>]`` / ``[<item>]``.
    threshold_roi: The ROI floor, annotated in the title when given.
    start_date: Optional inclusive start of the optimization period.
    end_date: Optional inclusive end of the optimization period.
  """
  if profit_col not in df_ts.columns or opt_profit_col not in df_ts.columns:
    return
  _plot_before_after_panels(
      df_ts[date_col],
      df_ts[profit_col],
      df_ts[opt_profit_col],
      out_path,
      titles=(
          f"{title_prefix} Incremental Gross Profit before optimization",
          f"{title_prefix} Incremental Gross Profit after optimization"
          f"{_threshold_text(threshold_roi)}",
      ),
      labels=(
          "Incremental Gross Profit before optimization",
          "Incremental Gross Profit after optimization",
      ),
      colors=(_BEFORE_COLOR, _AFTER_COLOR),
      fills=(_BEFORE_FILL, _AFTER_FILL),
      y_label="Incremental gross profit",
      start_date=start_date,
      end_date=end_date,
  )


def plot_before_after_charts(
    df_ts: pd.DataFrame,
    date_col: str,
    prefix: str,
    title_prefix: str,
    spend_col: str,
    opt_spend_col: str,
    kpi_col: str,
    opt_kpi_col: str,
    opt_dir: str,
    threshold_roi: Any = None,
    start_date: Any = None,
    end_date: Any = None,
    threshold_roi_type: Optional[str] = None,
    profit_col: Optional[str] = None,
    opt_profit_col: Optional[str] = None,
) -> None:
  """Writes the before / after charts of one dimension.

  Shared by both optimizers: ``<prefix>_timeseries_spend_before_after.png``,
  ``<prefix>_timeseries_incremental_effect_before_after.png``,
  ``<prefix>_timeseries_roi_before_after.png`` and -- when the gross profit
  columns are given --
  ``<prefix>_timeseries_incremental_gross_profit_before_after.png`` (see the
  ``plot_*`` functions above).  Charts whose columns are missing from
  ``df_ts`` are skipped.

  Args:
    df_ts: Date-aggregated frame of one dimension, sorted by date.
    date_col: Date column.
    prefix: Filename prefix (``total``, ``geo_<geo>`` or ``item_<item>``).
    title_prefix: ``Total`` / ``[<geo>]`` / ``[<item>]``.
    spend_col: Actual spend column.
    opt_spend_col: Optimized spend column.
    kpi_col: ``estimated_incremental_KPI_<treatment>``.
    opt_kpi_col: Incremental KPI under the optimized spend.
    opt_dir: Destination directory (``.../007_optimization``).
    threshold_roi: The ROI floor.
    start_date: Optional inclusive start of the optimization period.
    end_date: Optional inclusive end of the optimization period.
    threshold_roi_type: What the threshold bounds (saturation-aware optimizer
      only; see :func:`plot_roi_before_after`).
    profit_col: Incremental gross profit before the optimization, or ``None``.
    opt_profit_col: Incremental gross profit after the optimization, or
      ``None``.
  """
  common = dict(
      date_col=date_col,
      title_prefix=title_prefix,
      threshold_roi=threshold_roi,
      start_date=start_date,
      end_date=end_date,
  )
  plot_spend_before_after(
      df_ts,
      spend_col=spend_col,
      opt_spend_col=opt_spend_col,
      out_path=os.path.join(
          opt_dir, f"{prefix}_timeseries_spend_before_after.png"
      ),
      spend_label=f"Spend ({spend_col})",
      **common,
  )
  plot_incremental_effect_before_after(
      df_ts,
      kpi_col=kpi_col,
      opt_kpi_col=opt_kpi_col,
      out_path=os.path.join(
          opt_dir, f"{prefix}_timeseries_incremental_effect_before_after.png"
      ),
      **common,
  )
  plot_roi_before_after(
      df_ts,
      spend_col=spend_col,
      opt_spend_col=opt_spend_col,
      kpi_col=kpi_col,
      opt_kpi_col=opt_kpi_col,
      out_path=os.path.join(
          opt_dir, f"{prefix}_timeseries_roi_before_after.png"
      ),
      threshold_roi_type=threshold_roi_type,
      **common,
  )
  if profit_col and opt_profit_col:
    plot_gross_profit_before_after(
        df_ts,
        profit_col=profit_col,
        opt_profit_col=opt_profit_col,
        out_path=os.path.join(
            opt_dir,
            f"{prefix}_timeseries_incremental_gross_profit_before_after.png",
        ),
        **common,
    )


# =============================================================================
# Saturation-aware budget optimization (Phase 4).
# =============================================================================


_EPS = 1e-12


def compute_budget(
    treatment_values: np.ndarray, budget_increment: float
) -> float:
  """Computes the budget ``K = (1 + budget_increment) * actual total``.

  Args:
    treatment_values: Actual treatment of the target units.
    budget_increment: A real number ``>= -1``.

  Returns:
    The budget upper bound ``K``.

  Raises:
    ValueError: If ``budget_increment < -1``.
  """
  budget_increment = float(budget_increment)
  if budget_increment < -1.0:
    raise ValueError(
        f"budget_increment must be >= -1 (got {budget_increment})."
    )
  total = float(np.nansum(np.asarray(treatment_values, dtype=float)))
  return max(0.0, (1.0 + budget_increment) * total)


# The enumerated budget modes of
# saturation_config['optimization']['budget_mode'].
BUDGET_MODES = ("fixed", "roi_target")

# The enumerated values of saturation_config['optimization']
# ['threshold_roi_type']: the quantity of every unit that the ROI threshold
# r = opt_threshold_roi bounds from below.  "average" = the ROI of the unit,
# theta_t fbar(T) / T (saturation.roi_cap); "marginal" = the ROI of its last
# unit of spend, theta_t fbar'(T) (saturation.marginal_roi_cap).
THRESHOLD_ROI_TYPES = ("average", "marginal")

# Default of saturation_config['optimization']['cap_quantile']: the support
# cap T_bar_t is the q-quantile of the POSITIVE actual treatment within the
# unit's geo x item cell, floored at the unit's own actual treatment,
# T_bar_t = max(Q_q(cell_t), T_t^actual).  q = 1 is the cell maximum (then the
# floor never binds), i.e. the historical behaviour.
DEFAULT_CAP_QUANTILE = 1.0

# The enumerated values of saturation_config['optimization']
# ['reallocate_within']: the rows that share one budget.  "all" = one KKT
# problem over every allocation unit (spend moves across days, geos and
# items); "date" / "geo" / "item" = one KKT problem per date / geo / item,
# each with the budget of its own units (no budget moves between two dates /
# geos / items).
REALLOCATE_WITHIN = ("all", "date", "geo", "item")

# Tolerance used to decide whether an allocation sits on its ROI cap.
_CAP_TOL = 1e-9

# The cost function of a treatment: how Phase 4 turns the treatment `T_t` of
# a unit into the money `C_t(T_t)` that the budget and the ROI count.  The
# orchestrator selects it from the treatment type and the cost column; there
# is no setting for it.
#   "treatment"       `spend`: the treatment is the money, C_t(T) = T.
#   "fixed_unit_cost" C_t(T) = c_t T with the unit cost of the row,
#                     c_t = actual cost / actual treatment.
#   "sales_coupled"   a `price` / `percentage` discount on all sales of the
#                     row: C_t(T) = S_t(T) g_t(T), with the sales
#                     S_t(T) = S_t(0) + theta_t fbar(T) and g_t(T) = d / (1 -
#                     d), d = T / scale_t (scale_t = 1 for a rate, the
#                     benchmark price for a price gap).
COST_TREATMENT = "treatment"
COST_FIXED_UNIT = "fixed_unit_cost"
COST_SALES_COUPLED = "sales_coupled"
COST_FUNCTIONS = (COST_TREATMENT, COST_FIXED_UNIT, COST_SALES_COUPLED)

# The largest share `d` of the reference price that the sales-coupled
# allocator lets a discount reach (`d / (1 - d)` has a pole at 1).  Input
# rates are already below 1 (the pipeline rejects a `percentage` of 1 or more
# and a price that is not positive); the bound is needed for a `price`
# treatment whose benchmark differs by row inside a geo x item cell, where the
# support cap (the largest gap of the cell) can exceed the benchmark of another
# row of the cell.
MAX_DISCOUNT_SHARE = 0.999

# Relative tolerance of the check that a `percentage` cost column equals
# `sales * d / (1 - d)` on a row (rounding of the arithmetic only).
COST_FORMULA_TOLERANCE = 1e-6

# A treatment at or below this share of the support cap of its unit is no
# treatment: next to 0 a treatment is numerical noise (the `power` family
# gives every unit with a positive effect a positive treatment, which can be
# as small as 1e-30).  Both allocators set such a treatment to 0
# (`_without_noise`), so a funded unit is a unit with a treatment above 0.
_ZERO_SHARE = 1e-9


def _without_noise(treatment: np.ndarray, t_bar: np.ndarray) -> np.ndarray:
  """Sets a treatment at or below ``_ZERO_SHARE`` of its support cap to 0.

  Args:
    treatment: A treatment per unit: an allocation, or an ROI cap (``inf``,
      the cap of a unit the threshold does not bind, stays ``inf``).
    t_bar: The support caps ``T_bar_t`` (or the right end of the interval a
      treatment was searched in).

  Returns:
    ``treatment`` with every value at or below ``_ZERO_SHARE * t_bar`` set to
    exactly 0.
  """
  return np.where(treatment <= _ZERO_SHARE * t_bar, 0.0, treatment)


@dataclasses.dataclass
class SaturationAllocation:
  """Row-level outcome of :func:`allocate_saturation_budget`.

  Attributes:
    allocation: ``T_t*`` per unit.
    budget_mode: ``"fixed"`` or ``"roi_target"``.
    budget_k: ``K = (1 + b) sum_t T_t^actual`` (all target units); NaN under
      ``roi_target``.
    budget_k_prime: ``K'`` actually handed to the solver (``K`` or ``K_+``); NaN
      under ``roi_target``.
    allocated_cost: ``sum_t T_t*``, the total the allocation spends.
    unspent_budget: ``K - sum_t T_t*``; NaN under ``roi_target``.
    marginal_roi_at_optimum: The smallest marginal ROI among the funded units
      of the allocation, i.e. the return of the last unit of cost on the unit
      where that return is lowest; NaN under ``roi_target`` and when no unit
      is funded.  A unit is funded when its treatment is above 0; the
      allocators set a treatment at or below one billionth (``_ZERO_SHARE``)
      of the support cap to 0.
    t_bar: The support caps ``T_bar_t``.
    t_roi_cap: The ROI caps ``T_t^r`` of ``threshold_roi_type`` (``inf`` where
      the threshold does not bind).
    t_bar_eff: ``min(T_bar_t, T_t^r)``.
    negative_roi: ``Z_0 = {t : theta_t <= 0}``.
    capped_by_roi: Units with ``T_t* = T_t^r``.
    capped_by_support: Units with ``T_t* = T_bar_t`` (the support cap binds;
      ``theta_t > 0``).
    threshold_roi_type: ``"average"`` or ``"marginal"``: the quantity that the
      ROI threshold bounds (see :func:`allocate_saturation_budget`).
    cost: The money ``C_t(T_t*)`` the allocation costs per unit; ``None`` when
      the treatment is the money (then it equals ``allocation``).  With a cost
      function, ``budget_k``, ``budget_k_prime``, ``allocated_cost`` and
      ``unspent_budget`` are in money as well.
    n_units: Number of allocation units.
    n_units_excluded_negative_roi: Number of units in ``Z_0`` (``theta_t <=
      0``), i.e. the count of ``negative_roi``.
    n_units_capped_by_roi: Number of units with ``T_t* = T_t^r``, i.e. the count
      of ``capped_by_roi``.
    n_units_at_support_cap: Number of units with ``T_t* = T_bar_t``, i.e. the
      count of ``capped_by_support``.
  """

  allocation: np.ndarray
  budget_mode: str
  budget_k: float
  budget_k_prime: float
  allocated_cost: float
  unspent_budget: float
  marginal_roi_at_optimum: float
  t_bar: np.ndarray
  t_roi_cap: np.ndarray
  t_bar_eff: np.ndarray
  negative_roi: np.ndarray
  capped_by_roi: np.ndarray
  capped_by_support: np.ndarray = dataclasses.field(
      default_factory=lambda: np.zeros(0, dtype=bool)
  )
  threshold_roi_type: str = "average"
  cost: Optional[np.ndarray] = None

  @property
  def n_units(self) -> int:
    return int(np.size(self.allocation))

  @property
  def n_units_excluded_negative_roi(self) -> int:
    return int(np.count_nonzero(self.negative_roi))

  @property
  def n_units_capped_by_roi(self) -> int:
    return int(np.count_nonzero(self.capped_by_roi))

  @property
  def n_units_at_support_cap(self) -> int:
    return int(np.count_nonzero(self.capped_by_support))


def _setting(
    name: str, value: Any, allowed: Sequence[str], default: str
) -> str:
  """Returns the setting ``name`` in lower case, checked against ``allowed``.

  Args:
    name: The name of the setting, for the error message.
    value: The value the caller gave (``None`` or empty: ``default``).
    allowed: The values the setting accepts.
    default: The value of a setting that was not given.

  Returns:
    The value, stripped and in lower case.

  Raises:
    ValueError: If the value is not one of ``allowed``.
  """
  text = str(value or default).strip().lower()
  if text not in allowed:
    raise ValueError(f"{name} must be one of {list(allowed)} (got '{value}').")
  return text


def _check_allocation_settings(
    budget_mode: str, threshold_roi_type: str, threshold_roi: Any
) -> Tuple[str, str, np.ndarray]:
  """Validates the settings shared by the two allocators.

  Args:
    budget_mode: ``"fixed"`` | ``"roi_target"``.
    threshold_roi_type: ``"average"`` | ``"marginal"``.
    threshold_roi: ``r`` (scalar, or one value per unit).

  Returns:
    ``(budget_mode, threshold_roi_type, threshold_roi)``, the two strings
    normalized and the threshold as a float array (0-d for a scalar).

  Raises:
    ValueError: On an unknown ``budget_mode`` or ``threshold_roi_type``, a
      negative threshold, or ``roi_target`` with a threshold of 0.
  """
  mode = _setting("budget_mode", budget_mode, BUDGET_MODES, "fixed")
  roi_type = _setting(
      "threshold_roi_type", threshold_roi_type, THRESHOLD_ROI_TYPES, "average"
  )
  r = np.asarray(threshold_roi, dtype=float)
  if np.any(r < 0.0):
    raise ValueError(f"opt_threshold_roi must be >= 0 (got {threshold_roi}).")
  if mode == "roi_target" and np.any(r == 0.0):
    raise ValueError(
        "budget_mode='roi_target' requires opt_threshold_roi > 0 (with r = 0"
        " the ROI cap never binds and every unit with theta_t > 0 would simply"
        " sit at its support cap T_bar_t)."
    )
  return mode, roi_type, r


def _allocation_result(
    allocation: np.ndarray,
    mode: str,
    roi_type: str,
    budget_k: float,
    budget_k_prime: float,
    allocated_cost: float,
    unspent: float,
    marginal_roi: Optional[np.ndarray],
    t_bar: np.ndarray,
    t_roi: np.ndarray,
    t_bar_eff: np.ndarray,
    negative: np.ndarray,
    cost: Optional[np.ndarray] = None,
) -> SaturationAllocation:
  """Builds the :class:`SaturationAllocation` of an allocation.

  Args:
    allocation: ``T_t*`` per unit.
    mode: ``"fixed"`` | ``"roi_target"``.
    roi_type: ``"average"`` | ``"marginal"``.
    budget_k: ``K`` (NaN under ``roi_target``).
    budget_k_prime: ``K'`` (NaN under ``roi_target``).
    allocated_cost: The money the allocation costs.
    unspent: ``K`` minus ``allocated_cost`` (NaN under ``roi_target``).
    marginal_roi: The marginal ROI of every unit at ``allocation`` under
      ``fixed``; ``None`` under ``roi_target``.
    t_bar: The support caps ``T_bar_t``.
    t_roi: The ROI caps ``T_t^r`` (``inf`` where the threshold does not bind).
    t_bar_eff: ``min(T_bar_t, T_t^r)``.
    negative: ``Z_0 = {t : theta_t <= 0}``.
    cost: ``C_t(T_t*)`` per unit, or ``None`` when the treatment is the money.

  Returns:
    The :class:`SaturationAllocation`, with the units at their caps marked and
    ``marginal_roi_at_optimum`` read from ``marginal_roi``.
  """
  # `t_roi = inf` marks a unit the threshold does not bind.  Such a unit is
  # never capped by the ROI; 0 stands in for its cap so that the comparison
  # does not evaluate `inf - inf`.
  roi_binds = np.isfinite(t_roi)
  t_roi_finite = np.where(roi_binds, t_roi, 0.0)
  capped = (
      (~negative)
      & roi_binds
      & (allocation >= t_roi_finite - _CAP_TOL * np.maximum(t_roi_finite, 1.0))
  )
  at_support = (
      (~negative)
      & (t_bar > 0.0)
      & (allocation >= t_bar - _CAP_TOL * np.maximum(t_bar, 1.0))
  )
  # The marginal ROI at the optimum is read from the allocation itself, over
  # the funded units: the units with a treatment (the allocators have set a
  # treatment at or below _ZERO_SHARE of the support cap to 0).
  funded = (~negative) & (allocation > 0.0)
  marginal_roi_at_optimum = float("nan")
  if marginal_roi is not None and np.any(funded):
    marginal_roi_at_optimum = float(np.min(marginal_roi[funded]))
  return SaturationAllocation(
      allocation=allocation,
      budget_mode=mode,
      budget_k=float(budget_k),
      budget_k_prime=float(budget_k_prime),
      allocated_cost=float(allocated_cost),
      unspent_budget=float(unspent),
      marginal_roi_at_optimum=marginal_roi_at_optimum,
      t_bar=t_bar,
      t_roi_cap=t_roi,
      t_bar_eff=t_bar_eff,
      negative_roi=negative,
      capped_by_roi=capped,
      capped_by_support=at_support,
      threshold_roi_type=roi_type,
      cost=cost,
  )


def _gross_profit_target(
    threshold: np.ndarray,
    roi_type: str,
    treatment_type: str,
    shape: Tuple[int, ...],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
  """The marginal ROI that ``"marginal"`` gives every unit under a budget.

  Under ``threshold_roi_type = "marginal"`` the threshold ``r_t`` of a unit is
  the break-even ROI of its last unit of cost: with the gross margin ``m_t``
  of :func:`margin_from_threshold` the incremental gross profit of the unit is
  ``m_t (incremental outcome - r_t cost)``.  The budget that maximizes the sum
  of these profits gives unit ``t`` the marginal ROI ``r_t + nu / m_t``, with
  one ``nu >= 0`` for all units (its KKT condition), for every treatment type.
  With one threshold for all units that is one value -- the common marginal
  ROI which the solvers find anyway -- and no target is needed.

  Args:
    threshold: ``r_t`` (0-d, or one value per unit).
    roi_type: ``"average"`` | ``"marginal"``.
    treatment_type: The treatment type (it names the formula of the margin).
    shape: The shape of the per-unit arrays.

  Returns:
    ``(roi_offset, roi_weight) = (r_t, 1 / m_t)`` per unit, as
    :func:`saturation.solve_budget_allocation` takes them, or ``(None, None)``
    when the funded units share one marginal ROI (``"average"``, or one
    threshold for all units).

  Raises:
    ValueError: If the thresholds differ by unit and one of them is 0.
  """
  if roi_type != "marginal":
    return None, None
  offset = np.broadcast_to(np.asarray(threshold, dtype=float), shape)
  if offset.size == 0 or np.ptp(offset) == 0.0:
    return None, None
  if np.any(offset <= 0.0):
    raise ValueError(
        "threshold_roi_type='marginal' with budget_mode='fixed' needs a"
        " threshold > 0 on every unit when the thresholds differ by unit: a"
        " threshold of 0 has no break-even gross margin."
    )
  return offset, 1.0 / margin_from_threshold(offset, treatment_type)


def allocate_saturation_budget(
    family: str,
    alpha: Union[float, np.ndarray],
    theta: np.ndarray,
    t_actual: np.ndarray,
    t_bar: Union[float, np.ndarray],
    threshold_roi: Union[float, np.ndarray] = 1.0,
    t_ref: Optional[Union[float, np.ndarray]] = None,
    budget_mode: str = "fixed",
    budget_increment: float = 0.0,
    budget_reallocate: bool = True,
    threshold_roi_type: str = "average",
    unit_cost: Optional[Union[float, np.ndarray]] = None,
    treatment_type: str = "spend",
) -> SaturationAllocation:
  """The saturation-aware KKT allocation (array level).

  Notation: ``t`` = allocation unit, ``theta_t`` = CATE of
  the unit (units of ``fbar``), ``T_bar_t`` = support cap (by default the
  maximum actual treatment within the unit's geo x item cell; with
  ``optimization.cap_quantile = q < 1`` the ``q``-quantile of the positive
  actual treatment of the cell floored at the unit's own actual treatment, see
  :func:`optimize_saturation`), ``r`` = ROI threshold, ``T_t^r`` = ROI cap,
  ``T_bar_t^eff = min(T_bar_t, T_t^r)``, ``Z_0 = {t : theta_t <= 0}``,
  ``K = (1 + b) sum_t T_t^actual`` (all units),
  ``K_+ = (1 + b) sum_{t not in Z_0} T_t^actual``.

  ``threshold_roi_type`` names the quantity of a unit that must stay ``>= r``
  (``r`` = the threshold of the unit: one number for all units, or one value
  ``r_t`` per unit); the ROI cap ``T_t^r`` is the largest spend at which it
  does:

  * ``"average"`` (default): the ROI of the unit, ``theta_t fbar(T) / T``
    (:func:`saturation.roi_cap`).
  * ``"marginal"``: the ROI of the last unit of spend, ``theta_t fbar'(T)``
    (:func:`saturation.marginal_roi_cap`).  ``T_t^r`` then maximizes
    ``theta_t fbar(T) - r_t T``.  With the gross margin ``m_t`` at which
    ``r_t`` is the break-even ROI (:func:`margin_from_threshold`) this is the
    incremental gross profit of the unit divided by ``m_t``, so ``roi_target``
    maximizes the incremental gross profit ``sum_t m_t (theta_t fbar(T_t) -
    r_t T_t)`` on ``0 <= T_t <= T_bar_t`` and ``fixed`` maximizes it within
    the budget.  This cap is never above the ``"average"`` one, so the ROI of
    every funded unit is ``>= r`` under both types.

  The budget modes:

  * ``budget_mode = "fixed"``: one KKT solve within the budget ``K' = K``
    (``budget_reallocate = True``, the default) or ``K' = K_+``
    (``budget_reallocate = False``).

    * ``"average"``: the funded units below their caps share one marginal ROI
      ``mu`` (the largest incremental outcome within the budget).  The caps
      are ``T_bar_t^eff``; with ``budget_reallocate = False`` they are
      ``T_bar_t``, giving ``T^(1)``, and then ``T_t* = min(T_t^(1), T_t^r)``
      -- the cut is NOT redistributed.
    * ``"marginal"``: unit ``t`` gets the marginal ROI ``r_t + nu / m_t`` with
      one ``nu >= 0`` for all units (:func:`_gross_profit_target`); with one
      threshold for all units that is one common ``mu``.  Every funded unit
      keeps a marginal ROI ``>= r_t``, so nothing is cut afterwards.
  * ``budget_mode = "roi_target"``: ``T_t* = T_bar_t^eff`` for ``theta_t >
    0`` and ``0`` otherwise; no budget, no bisection.

  In every mode ``sum_t T_t* <= K`` (fixed) and ``T_t* <= T_bar_t`` hold.

  A treatment at or below one billionth of the support cap (``_ZERO_SHARE``)
  is numerical noise: an ROI cap or an allocation that small is set to 0 (the
  ``power`` family would otherwise give every unit with ``theta_t > 0`` a
  positive treatment).  Every unit with ``T_t* > 0`` is therefore funded.

  With ``unit_cost`` (the cost function ``"fixed_unit_cost"``: the treatment
  of unit ``t`` costs ``C_t(T) = c_t T``) the ROI of a unit is ``theta_t
  fbar(T) / (c_t T)``, its marginal ROI ``theta_t fbar'(T) / c_t``, and the
  budget counts money: ``K = (1 + b) sum_t c_t T_t^actual`` and ``sum_t c_t
  T_t* <= K``.  Everything above then holds with ``theta_t / c_t`` in the
  place of ``theta_t``; the allocation stays in units of the treatment.

  Args:
    family: One of ``saturation.SUPPORTED_FAMILIES``.
    alpha: ``alpha_hat`` (scalar or one value per unit, raw-scale).
    theta: ``theta_hat_t`` per unit.
    t_actual: Actual treatment per unit.
    t_bar: Support cap ``T_bar_t`` (scalar or per unit).
    threshold_roi: ``r = opt_threshold_roi >= 0`` (default: 1.0): one number,
      or one value per unit (a threshold column, or the thresholds of a gross
      margin column; the cap of a unit then uses its own ``r_t``).
    t_ref: ``T_ref`` (scalar or per unit), or ``None`` for the raw ``f``.
    budget_mode: ``"fixed"`` | ``"roi_target"``.
    budget_increment: ``b >= -1`` (fixed only).
    budget_reallocate: See above (fixed only; default: ``True``).
    threshold_roi_type: ``"average"`` (default) | ``"marginal"``; see above.
    unit_cost: ``c_t > 0`` per unit (scalar allowed), or ``None`` when the
      treatment is the money.
    treatment_type: The treatment type.  It names the gross margin that a
      threshold stands for (:func:`margin_from_threshold`), which ``fixed``
      needs under ``"marginal"`` when the thresholds differ by unit.

  Returns:
    The :class:`SaturationAllocation`.

  Raises:
    ValueError: On an unknown ``budget_mode`` or ``threshold_roi_type``, a
      negative threshold, ``roi_target`` with ``threshold_roi = 0``, a
      ``unit_cost`` that is not finite and positive, or ``fixed`` under
      ``"marginal"`` with thresholds that differ by unit and include 0.
  """
  mode, roi_type, r_arr = _check_allocation_settings(
      budget_mode, threshold_roi_type, threshold_roi
  )
  theta = np.nan_to_num(np.asarray(theta, dtype=float), nan=0.0)
  t_actual = np.nan_to_num(np.asarray(t_actual, dtype=float), nan=0.0)
  t_bar_arr = np.broadcast_to(
      np.asarray(t_bar, dtype=float), theta.shape
  ).astype(float, copy=True)
  t_bar_arr = np.where(np.isfinite(t_bar_arr), np.maximum(t_bar_arr, 0.0), 0.0)
  negative = theta <= 0.0
  if unit_cost is None:
    cost_unit = None
    theta_per_cost = theta
  else:
    cost_unit = saturation.positive_unit_cost(unit_cost, theta.shape)
    theta_per_cost = theta / cost_unit

  def _money(values: np.ndarray) -> np.ndarray:
    return values if cost_unit is None else cost_unit * values

  # The ROI cap T_t^r of the threshold type and the effective cap.
  cap_fn = (
      saturation.marginal_roi_cap
      if roi_type == "marginal"
      else saturation.roi_cap
  )
  if r_arr.ndim == 0:
    t_roi = cap_fn(
        family, alpha, theta_per_cost, float(r_arr), t_ref=t_ref,
        t_upper=t_bar_arr,
    )
  else:
    # A threshold per unit: `ROI_t >= r_t` is `ROI_t / r_t >= 1`, and the ROI
    # is proportional to theta_t.
    r_rows = np.broadcast_to(r_arr, theta.shape).astype(float)
    binding = r_rows > 0.0
    t_roi = cap_fn(
        family, alpha, theta_per_cost / np.where(binding, r_rows, 1.0), 1.0,
        t_ref=t_ref, t_upper=t_bar_arr,
    )
    t_roi = np.where(binding, t_roi, np.inf)
  t_roi = _without_noise(np.where(negative, 0.0, t_roi), t_bar_arr)
  t_bar_eff = np.minimum(t_bar_arr, t_roi)

  marginal_roi = None
  if mode == "roi_target":
    allocation = np.where(negative, 0.0, t_bar_eff)
    allocation = np.where(np.isfinite(allocation), allocation, 0.0)
    budget_k = budget_k_prime = unspent = float("nan")
  else:
    budget_k = compute_budget(_money(t_actual), budget_increment)
    budget_k_prime = (
        budget_k
        if budget_reallocate
        else compute_budget(_money(t_actual)[~negative], budget_increment)
    )
    if budget_reallocate or roi_type == "marginal":
      # One KKT solve.  Under "marginal" every funded unit keeps a marginal
      # ROI at or above its threshold, so nothing is left to cut afterwards:
      # budget_reallocate only decides the budget (K or K_+).
      roi_offset, roi_weight = _gross_profit_target(
          r_arr, roi_type, treatment_type, theta.shape
      )
      allocation = saturation.solve_budget_allocation(
          family, alpha, theta, budget_k_prime, t_bar_eff, t_ref=t_ref,
          unit_cost=cost_unit, roi_offset=roi_offset, roi_weight=roi_weight,
      ).allocation
    else:
      # "average" without reallocation: allocate without the thresholds, then
      # cut every unit to its ROI cap.  The cut is not redistributed.
      allocation = np.minimum(
          saturation.solve_budget_allocation(
              family, alpha, theta, budget_k_prime, t_bar_arr, t_ref=t_ref,
              unit_cost=cost_unit,
          ).allocation,
          t_roi,
      )
    allocation = _without_noise(np.where(negative, 0.0, allocation), t_bar_arr)
    # Never exceed the caps or the budget (numerical safety only).
    allocation = np.minimum(allocation, t_bar_arr)
    total = float(_money(allocation).sum())
    if total > budget_k and total > 0.0:
      allocation = allocation * (budget_k / total)
    unspent = budget_k - float(_money(allocation).sum())
    marginal_roi = theta_per_cost * saturation.normalized_derivative(
        allocation, family, alpha, t_ref
    )
  allocated_cost = float(_money(allocation).sum())
  return _allocation_result(
      allocation, mode, roi_type, budget_k, budget_k_prime, allocated_cost,
      unspent, marginal_roi, t_bar_arr, t_roi, t_bar_eff, negative,
      cost=None if cost_unit is None else cost_unit * allocation,
  )


@dataclasses.dataclass
class _SalesCoupledCost:
  """The sales-coupled cost of a ``price`` / ``percentage`` treatment.

  The cost of a discount on all sales of a unit is the discount per unit of
  sales times the sales: ``C_t(T) = S_t(T) g_t(T)``, with the net sales
  ``S_t(T) = S_t(0) + theta_t fbar(T)`` under the treatment ``T`` and ``g_t(T)
  = d / (1 - d)``, ``d = T / scale_t`` (the share of the reference price that
  is given away; ``scale_t = 1`` for a rate, the benchmark price for a price
  gap).  With ``S_t(0) >= 0`` and ``theta_t > 0`` both the ROI ``theta_t
  fbar(T) / C_t(T)`` and the marginal ROI ``theta_t fbar'(T) / C_t'(T)`` fall
  as ``T`` grows, so the incremental outcome is concave in the cost and the
  KKT point of the allocation is its global maximizer.

  Attributes:
    family: The saturation family.
    alpha: ``alpha_t`` per unit (raw treatment units).
    theta: ``theta_t > 0`` per unit.
    t_ref: ``T_ref`` per unit (raw treatment units).
    base_sales: ``S_t(0) >= 0`` per unit.
    scale: ``scale_t > 0`` per unit.
  """

  family: str
  alpha: np.ndarray
  theta: np.ndarray
  t_ref: np.ndarray
  base_sales: np.ndarray
  scale: np.ndarray

  def __post_init__(self):
    # kappa = f(T_ref; alpha): fbar = f / kappa.
    self._kappa = saturation.apply_saturation(
        self.t_ref, self.family, self.alpha
    )

  def response(self, t_values: np.ndarray) -> np.ndarray:
    """``theta_t fbar(T)``, the incremental outcome."""
    return (
        self.theta
        * saturation.apply_saturation(t_values, self.family, self.alpha)
        / self._kappa
    )

  def _response_slope(self, t_values: np.ndarray) -> np.ndarray:
    return (
        self.theta
        * saturation.saturation_derivative(t_values, self.family, self.alpha)
        / self._kappa
    )

  def _share(self, t_values: np.ndarray) -> np.ndarray:
    return np.clip(t_values / self.scale, 0.0, MAX_DISCOUNT_SHARE)

  def cost(self, t_values: np.ndarray) -> np.ndarray:
    """``C_t(T)``."""
    share = self._share(t_values)
    return (self.base_sales + self.response(t_values)) * share / (1.0 - share)

  def roi(self, t_values: np.ndarray) -> np.ndarray:
    """``theta_t fbar(T) / C_t(T)`` (``inf`` where the cost is 0)."""
    resp = self.response(t_values)
    share = self._share(t_values)
    cost = (self.base_sales + resp) * share / (1.0 - share)
    with np.errstate(divide="ignore", invalid="ignore"):
      return np.where(cost > 0.0, resp / cost, np.inf)

  def marginal_roi(self, t_values: np.ndarray) -> np.ndarray:
    """``theta_t fbar'(T) / C_t'(T)`` (``inf`` where ``C_t'(T)`` is 0)."""
    resp = self.response(t_values)
    slope = self._response_slope(t_values)
    share = self._share(t_values)
    g = share / (1.0 - share)
    dg = 1.0 / (self.scale * (1.0 - share) ** 2)
    d_cost = slope * g + (self.base_sales + resp) * dg
    with np.errstate(divide="ignore", invalid="ignore"):
      return np.where(d_cost > 0.0, slope / d_cost, np.inf)


def _largest_at_or_above(
    fn: Any, level: Union[float, np.ndarray], upper: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
  """The largest ``T`` in ``[0, upper]`` with ``fn(T) >= level``, per unit.

  ``fn`` falls as ``T`` grows (per unit), so the set where it is ``>= level``
  is an interval that starts at 0; its end is found by bisection.  The
  bisection stops by the rule every Phase 4 search uses
  (``saturation.BISECTION_TOL``, ``saturation.MAX_BISECTION_STEPS``).

  Args:
    fn: Maps an array of ``T`` (one per unit) to the values of the units.
    level: The level (scalar or one value per unit).
    upper: The right end of the search interval of every unit.

  Returns:
    ``(point, binds)``: ``point`` is the end of the interval (``upper`` where
    the whole interval qualifies, ``0`` where no ``T > 0`` does) and ``binds``
    is False exactly where the whole interval qualifies.
  """
  upper = np.asarray(upper, dtype=float)
  whole = fn(upper) >= level
  lo = np.zeros_like(upper)
  hi = upper.copy()
  for _ in range(saturation.MAX_BISECTION_STEPS):
    mid = 0.5 * (lo + hi)
    above = fn(mid) >= level
    lo = np.where(above, mid, lo)
    hi = np.where(above, hi, mid)
    if np.all(hi - lo <= saturation.BISECTION_TOL * np.maximum(hi, 1.0)):
      break
  point = np.where(whole, upper, lo)
  # Next to T = 0 the last digits of fbar(T) are rounding noise, so a unit
  # that qualifies nowhere can end the bisection at a T that is a tiny share
  # of its interval.  An end at or below _ZERO_SHARE of the interval is no
  # treatment: it is set to exactly 0.
  return _without_noise(point, upper), ~whole


def allocate_sales_coupled_budget(
    family: str,
    alpha: Union[float, np.ndarray],
    theta: np.ndarray,
    t_bar: Union[float, np.ndarray],
    base_sales: np.ndarray,
    scale: Union[float, np.ndarray],
    cost_actual: np.ndarray,
    t_ref: Union[float, np.ndarray],
    threshold_roi: Union[float, np.ndarray] = 1.0,
    budget_mode: str = "fixed",
    budget_increment: float = 0.0,
    budget_reallocate: bool = True,
    threshold_roi_type: str = "average",
    treatment_type: str = "percentage",
) -> SaturationAllocation:
  """The saturation-aware allocation under the sales-coupled cost.

  The counterpart of :func:`allocate_saturation_budget` for the cost function
  ``"sales_coupled"`` (:class:`_SalesCoupledCost`): the same notation, budget
  modes and threshold types, with the cost ``C_t(T)`` in the place of ``T``:

  * the ROI of a unit is ``theta_t fbar(T) / C_t(T)`` and its marginal ROI
    ``theta_t fbar'(T) / C_t'(T)``; the ROI cap ``T_t^r`` is the largest
    ``T <= T_bar_t`` at which the quantity named by ``threshold_roi_type`` is
    ``>= r``;
  * the budget counts money: ``K = (1 + b) sum_t C_t^actual`` and ``sum_t
    C_t(T_t*) <= K``.  Under ``fixed`` the KKT condition names the marginal
    ROI of every funded unit below its cap: one common ``mu`` under
    ``"average"`` and ``r_t + nu / m_t`` under ``"marginal"``, as in
    :func:`allocate_saturation_budget`.  ``T_t*`` is the largest ``T`` up to
    the cap of the unit with a marginal ROI at or above that level, and the
    multiplier (``mu`` or ``nu``) is found by bisection on ``sum_t C_t(T_t*)
    = K'``.

  ``C_t`` has no closed-form inverse, so the caps and ``T_t*`` are found by
  bisection on ``T`` over ``[0, cap_t]`` (vectorized over the units).  Every
  search stops by the rule shared with :func:`allocate_saturation_budget`
  (``saturation.BISECTION_TOL``, ``saturation.BUDGET_TOL``,
  ``saturation.MAX_BISECTION_STEPS``).  The support cap is also kept below
  ``MAX_DISCOUNT_SHARE * scale_t``.

  Args:
    family: One of ``saturation.SUPPORTED_FAMILIES``.
    alpha: ``alpha_hat`` (scalar or one value per unit, raw-scale).
    theta: ``theta_hat_t`` per unit.
    t_bar: Support cap ``T_bar_t`` (scalar or per unit).
    base_sales: ``S_t(0) >= 0``, the sales of the unit without the treatment.
    scale: ``scale_t > 0`` (1 for a rate, the benchmark price for a price
      gap).
    cost_actual: The actual cost of every unit (the budget is built from it).
    t_ref: ``T_ref > 0`` (scalar or per unit; the normalized ``fbar`` is
      required).
    threshold_roi: ``r >= 0``: one number, or one value per unit.
    budget_mode: ``"fixed"`` | ``"roi_target"``.
    budget_increment: ``b >= -1`` (fixed only).
    budget_reallocate: As in :func:`allocate_saturation_budget` (fixed only).
    threshold_roi_type: ``"average"`` (default) | ``"marginal"``.
    treatment_type: As in :func:`allocate_saturation_budget` (``"price"`` or
      ``"percentage"``).

  Returns:
    The :class:`SaturationAllocation`; ``allocation`` is in units of the
    treatment, ``cost`` and the budget fields are in money.

  Raises:
    ValueError: On an unknown ``budget_mode`` or ``threshold_roi_type``, a
      negative threshold, ``roi_target`` with ``threshold_roi = 0``, a
      ``scale`` or ``t_ref`` that is not finite and positive, or ``fixed``
      under ``"marginal"`` with thresholds that differ by unit and include 0.
  """
  mode, roi_type, r_arr = _check_allocation_settings(
      budget_mode, threshold_roi_type, threshold_roi
  )
  theta = np.nan_to_num(np.asarray(theta, dtype=float), nan=0.0)
  shape = theta.shape
  negative = theta <= 0.0

  def _rows(values: Any) -> np.ndarray:
    return np.broadcast_to(np.asarray(values, dtype=float), shape).astype(
        float, copy=True
    )

  # The cost divides by the reference price (`scale`) and the curve by its
  # value at `t_ref`: a value that is not finite and positive is an error of
  # the caller, not a unit to skip.
  scale_arr = _rows(scale)
  t_ref_arr = _rows(t_ref)
  for name, values in (("scale", scale_arr), ("t_ref", t_ref_arr)):
    if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
      raise ValueError(f"{name} must be finite and > 0 for every unit.")
  t_bar_arr = _rows(t_bar)
  t_bar_arr = np.where(np.isfinite(t_bar_arr), np.maximum(t_bar_arr, 0.0), 0.0)
  t_bar_arr = np.minimum(t_bar_arr, MAX_DISCOUNT_SHARE * scale_arr)
  cost_actual = np.nan_to_num(_rows(cost_actual), nan=0.0)
  # A unit of Z_0 is never funded; a placeholder theta keeps its functions
  # finite.
  model = _SalesCoupledCost(
      family=family,
      alpha=_rows(alpha),
      theta=np.where(negative, 1.0, theta),
      t_ref=t_ref_arr,
      base_sales=np.maximum(np.nan_to_num(_rows(base_sales), nan=0.0), 0.0),
      scale=scale_arr,
  )

  # The ROI cap T_t^r of the threshold type and the effective cap.
  r_rows = _rows(r_arr)
  bounded = model.marginal_roi if roi_type == "marginal" else model.roi
  point, binds = _largest_at_or_above(bounded, r_rows, t_bar_arr)
  t_roi = np.where(binds & (r_rows > 0.0), point, np.inf)
  t_roi = np.where(negative, 0.0, t_roi)
  t_bar_eff = np.minimum(t_bar_arr, t_roi)

  def _cost_of(allocation: np.ndarray) -> np.ndarray:
    return np.where(negative, 0.0, model.cost(allocation))

  def _solve(
      budget: float,
      caps: np.ndarray,
      roi_offset: Optional[np.ndarray] = None,
      roi_weight: Optional[np.ndarray] = None,
  ) -> np.ndarray:
    """The KKT allocation within ``budget``.

    At the multiplier ``mu`` every unit gets the largest ``T`` up to its cap
    with a marginal ROI at or above ``mu`` or, with ``roi_weight``
    (:func:`_gross_profit_target`), at or above ``r_t + mu / m_t``.

    Args:
      budget: ``K'``, in money.
      caps: The cap of every unit, in units of the treatment.
      roi_offset: ``r_t`` per unit, or ``None`` for one common marginal ROI.
      roi_weight: ``1 / m_t`` per unit, or ``None``.

    Returns:
      ``T_t*`` per unit.
    """
    caps = np.where(negative, 0.0, caps)
    if budget <= 0.0 or bool(np.all(negative)):
      return np.zeros(shape)

    def _allocation(mu: float) -> np.ndarray:
      level = mu if roi_weight is None else roi_offset + mu * roi_weight
      point, _ = _largest_at_or_above(model.marginal_roi, level, caps)
      return np.where(negative, 0.0, point)

    def _spent(mu: float) -> float:
      return float(_cost_of(_allocation(mu)).sum())

    # The budget does not bind at the multiplier 0: every unit at its cap or,
    # with roi_weight, at the marginal ROI r_t.
    unbound = caps if roi_weight is None else _allocation(0.0)
    if float(_cost_of(unbound).sum()) <= budget:
      return unbound

    # Geometric bracket [mu_lo, mu_hi] with spent(mu_lo) >= K' >= spent(mu_hi).
    mu_hi = 1.0
    for _ in range(saturation.MAX_BISECTION_STEPS):
      if _spent(mu_hi) <= budget:
        break
      mu_hi *= 2.0
    mu_lo = mu_hi
    for _ in range(saturation.MAX_BISECTION_STEPS):
      if _spent(mu_lo) >= budget:
        break
      mu_lo /= 2.0
    for _ in range(saturation.MAX_BISECTION_STEPS):
      mu_mid = math.sqrt(mu_lo * mu_hi)
      total = _spent(mu_mid)
      if total > budget:
        mu_lo = mu_mid
      else:
        mu_hi = mu_mid
        if budget - total <= saturation.BUDGET_TOL * max(budget, 1.0):
          break
      if mu_hi / mu_lo - 1.0 <= 1e-15:
        break
    # mu_hi is the side that stays within the budget.
    return _allocation(mu_hi)

  marginal_roi = None
  if mode == "roi_target":
    allocation = np.where(negative, 0.0, t_bar_eff)
    budget_k = budget_k_prime = unspent = float("nan")
  else:
    budget_k = compute_budget(cost_actual, budget_increment)
    budget_k_prime = (
        budget_k
        if budget_reallocate
        else compute_budget(cost_actual[~negative], budget_increment)
    )
    if budget_reallocate or roi_type == "marginal":
      # One KKT solve (see allocate_saturation_budget).
      allocation = _solve(
          budget_k_prime,
          t_bar_eff,
          *_gross_profit_target(r_arr, roi_type, treatment_type, shape),
      )
    else:
      # "average" without reallocation: cut only, no redistribution.
      allocation = np.minimum(_solve(budget_k_prime, t_bar_arr), t_roi)
    allocation = np.minimum(np.where(negative, 0.0, allocation), t_bar_arr)
    # A search over [0, cap_t] drops what is noise for its interval; drop
    # what is noise for the support cap as well.
    allocation = _without_noise(allocation, t_bar_arr)
    unspent = budget_k - float(_cost_of(allocation).sum())
    marginal_roi = model.marginal_roi(allocation)
  cost = _cost_of(allocation)
  return _allocation_result(
      allocation, mode, roi_type, budget_k, budget_k_prime, float(cost.sum()),
      unspent, marginal_roi, t_bar_arr, t_roi, t_bar_eff, negative, cost=cost,
  )


def _cell_cap(
    values: np.ndarray,
    keys: Optional[pd.DataFrame],
    quantile: float = DEFAULT_CAP_QUANTILE,
) -> np.ndarray:
  """The support cap ``T_bar_t = max(Q_q(cell_t), T_t^actual)``.

  ``Q_q(cell_t)`` is the ``q``-quantile of the POSITIVE actual treatment
  within the geo x item cell of the unit (over the whole frame; zero-spend
  rows do not shift it, consistent with ``T_ref = q95(T | T > 0)``), and the
  floor at the unit's own actual treatment means that a unit above the
  quantile (an outlier day) keeps its own actual spend as its cap: the
  optimizer may still cut it (KKT marginal condition, ROI cap) but never
  pushes any unit above ``T_bar_t``.  With ``q = 1`` the quantile is the cell
  maximum and the floor never binds (the historical behaviour).  A cell
  without positive treatment has cap ``T_t^actual`` (= 0).

  Args:
    values: Actual treatment per row.
    keys: The geo / item key columns (``None`` or no columns: one cell).
    quantile: ``q`` in ``(0, 1]``.

  Returns:
    ``T_bar_t`` per row.

  Raises:
    ValueError: If ``quantile`` is outside ``(0, 1]``.
  """
  q = float(quantile)
  if not (0.0 < q <= 1.0):
    raise ValueError(f"cap_quantile must be in (0, 1] (got {quantile}).")
  values = np.asarray(values, dtype=float)
  values = np.where(np.isfinite(values), values, 0.0)

  def _positive_quantile(v: np.ndarray) -> float:
    pos = v[v > 0.0]
    return float(np.quantile(pos, q)) if pos.size else 0.0

  if keys is None or keys.shape[1] == 0:
    cell_q = np.full(values.shape, _positive_quantile(values))
  else:
    frame = keys.copy()
    frame["__v__"] = values
    cols = [c for c in frame.columns if c != "__v__"]
    cell_q = (
        frame.groupby(cols, observed=False, dropna=False)["__v__"]
        .transform(lambda s: _positive_quantile(s.to_numpy(dtype=float)))
        .to_numpy(dtype=float)
    )
  return np.maximum(cell_q, values)


class _Columns(NamedTuple):
  """The columns of the consolidated frame that belong to one treatment.

  Attributes:
    kpi: The estimated incremental KPI (Phases 1-3).
    opt_treatment: The treatment after the optimization.
    opt_transformed: The response ``f`` of the optimized treatment.
    opt_spend: The cost of the optimized treatment.
    opt_kpi: The incremental KPI of the optimized treatment.
    opt_roi: The ROI of the optimized treatment.
    profit: The incremental gross profit (with a gross margin only).
    opt_profit: The incremental gross profit of the optimized treatment (with
      a gross margin only).
  """

  kpi: str
  opt_treatment: str
  opt_transformed: str
  opt_spend: str
  opt_kpi: str
  opt_roi: str
  profit: str
  opt_profit: str


def _columns(treatment: str) -> _Columns:
  """Returns the names of the columns of ``treatment``."""
  return _Columns(
      kpi=f"estimated_incremental_KPI_{treatment}",
      opt_treatment=f"optimized_{treatment}",
      opt_transformed=f"optimized_{treatment}_transformed",
      opt_spend=f"optimized_{treatment}_spend",
      opt_kpi=f"optimized_incremental_KPI_{treatment}",
      opt_roi=f"optimized_roi_{treatment}",
      profit=f"incremental_gross_profit_{treatment}",
      opt_profit=f"optimized_incremental_gross_profit_{treatment}",
  )


@dataclasses.dataclass
class _TreatmentCost:
  """The money of the treatment of every row of the frame.

  Attributes:
    actual: The actual cost of every row.
    unit_cost: ``c_t``, the actual cost per unit of the actual treatment (1
      where the data give no cost).
    scale: ``scale_t`` of the sales-coupled cost (1 otherwise).
    base_sales: ``S_t(0)`` of the sales-coupled cost (0 otherwise).
    is_unit: Whether the row is an allocation unit.
    fixed_zero: Rows of the target set that keep no treatment.
    fixed_no_cost: Rows of the target set that keep a treatment whose cost the
      data do not give.
  """

  actual: np.ndarray
  unit_cost: np.ndarray
  scale: np.ndarray
  base_sales: np.ndarray
  is_unit: np.ndarray
  fixed_zero: np.ndarray
  fixed_no_cost: np.ndarray


@dataclasses.dataclass
class _SaturationRun:
  """One saturation-aware optimization: its settings and its rows.

  :func:`optimize_saturation` builds it once; the allocation
  (:func:`_allocate_units`) and the metrics (:func:`_metrics_rows`) read it.
  Every array holds one value per row of the frame.

  Attributes:
    treatment: The treatment column.
    treatment_amt: The cost column of the treatment.
    columns: The columns of the frame that belong to the treatment.
    family: The saturation family.
    budget_mode: ``"fixed"`` | ``"roi_target"``.
    budget_increment: ``b`` (fixed only).
    budget_reallocate: See :func:`allocate_saturation_budget` (fixed only).
    threshold_roi_type: ``"average"`` | ``"marginal"``.
    reallocate_within: One of ``REALLOCATE_WITHIN``.
    cap_quantile: ``q`` of the support cap.
    treatment_type: The treatment type.
    cost_function: One of ``COST_FUNCTIONS``.
    in_scope: Rows inside ``opt_periods`` and ``opt_geos x opt_items``.
    t_actual: The actual treatment.
    theta: ``theta_t`` as the allocators maximize it (times the gain of the
      un-normalized ``f``).
    alpha: ``alpha_i`` in raw treatment units.
    t_ref: ``T_ref_i`` in raw treatment units, or ``None`` for the
      un-normalized ``f``.
    t_bar: The support cap ``T_bar_t``.
    threshold: The ROI threshold ``r_t``.
    threshold_scalar: The threshold when one number holds for every row,
      otherwise ``None``.
    margin: The gross margin ``m_t``, or ``None`` when none was given.
    cost: The money of the treatment.
  """

  treatment: str
  treatment_amt: str
  columns: _Columns
  family: str
  budget_mode: str
  budget_increment: float
  budget_reallocate: bool
  threshold_roi_type: str
  reallocate_within: str
  cap_quantile: float
  treatment_type: str
  cost_function: str
  in_scope: np.ndarray
  t_actual: np.ndarray
  theta: np.ndarray
  alpha: np.ndarray
  t_ref: Optional[np.ndarray]
  t_bar: np.ndarray
  threshold: np.ndarray
  threshold_scalar: Optional[float]
  margin: Optional[np.ndarray]
  cost: _TreatmentCost


def _optimization_scope(
    df_work: pd.DataFrame,
    date_col: Optional[str],
    periods: Tuple[Any, Any],
    opt_geos: Optional[Sequence[Any]],
    opt_items: Optional[Sequence[Any]],
    geo_col: Optional[str],
    item_col: Optional[str],
) -> Tuple[pd.Series, Any, Any, np.ndarray]:
  """The dates of the frame and the rows of the target set.

  Args:
    df_work: The frame.
    date_col: The date column (``None`` or missing: no period filter).
    periods: ``(start, end)`` of ``opt_periods`` (a missing end is the end of
      the data).
    opt_geos: Geos of the target set (``None`` = all).
    opt_items: Items of the target set (``None`` = all).
    geo_col: The geo column.
    item_col: The item column.

  Returns:
    ``(dates, start_date, end_date, in_scope)``: the date of every row, the
    period, and whether a row lies inside ``opt_periods`` and ``opt_geos x
    opt_items``.
  """
  if date_col and date_col in df_work.columns:
    dates = pd.to_datetime(df_work[date_col], errors="coerce")
  else:
    dates = pd.Series(pd.NaT, index=df_work.index)

  if periods and periods[0] is not None:
    start_date = pd.to_datetime(periods[0])
  else:
    start_date = dates.min()
  if periods and periods[1] is not None:
    end_date = pd.to_datetime(periods[1])
  else:
    end_date = dates.max()
  if dates.notna().any():
    period_mask = (dates >= start_date) & (dates <= end_date)
  else:
    period_mask = pd.Series(True, index=df_work.index)
  in_period = period_mask.fillna(False).to_numpy()

  # Allocation units = opt_periods AND opt_geos x opt_items.
  in_scope = in_period.copy()
  if opt_geos is not None and geo_col and geo_col in df_work.columns:
    in_scope &= df_work[geo_col].isin(list(opt_geos)).to_numpy()
  if opt_items is not None and item_col and item_col in df_work.columns:
    in_scope &= df_work[item_col].isin(list(opt_items)).to_numpy()
  return dates, start_date, end_date, in_scope


def _treatment_cost(
    df_work: pd.DataFrame,
    treatment: str,
    treatment_amt: str,
    cost_fn: str,
    cost_scale_col: Optional[str],
    sales_col: Optional[str],
    t_actual: np.ndarray,
    theta: np.ndarray,
    response: Any,
    has_t_ref: bool,
    in_scope: np.ndarray,
) -> _TreatmentCost:
  """The money of the treatment of every row, and the allocation units.

  Args:
    df_work: The frame.
    treatment: The treatment column.
    treatment_amt: The cost column of the treatment.
    cost_fn: One of ``COST_FUNCTIONS``.
    cost_scale_col: ``"sales_coupled"`` only: the column of ``scale_t``, or
      ``None`` for a rate.
    sales_col: ``"sales_coupled"`` only: the sales column.
    t_actual: The actual treatment of every row.
    theta: ``theta_t`` of every row, as Phases 1-3 estimated it.
    response: Maps the treatment of every row to its response on the scale
      Phases 1-3 used.
    has_t_ref: Whether the response is the normalized ``fbar``.
    in_scope: The rows of the target set.

  Returns:
    The :class:`_TreatmentCost`.

  Raises:
    ValueError: For a cost function other than ``"treatment"`` without the
      cost column in the frame, or ``"sales_coupled"`` without ``t_ref``,
      without ``sales_col`` or with a ``cost_scale_col`` that is not a column.
  """
  n_rows = len(df_work)
  # The actual money of every row: the cost column (`treatment_spend_cols`),
  # or the treatment itself when it is the money and no such column exists.
  # A treatment that is not money has no cost without its cost column.
  if treatment_amt in df_work.columns:
    actual_cost = (
        pd.to_numeric(df_work[treatment_amt], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
  elif cost_fn == COST_TREATMENT:
    actual_cost = t_actual
  else:
    raise ValueError(
        f"treatment_amt '{treatment_amt}' is not a column of the frame."
        f" cost_function='{cost_fn}' needs this cost column: it holds the"
        f" money that the treatment '{treatment}' cost on every row."
    )
  unit_cost = np.ones(n_rows)
  scale = np.ones(n_rows)
  base_sales = np.zeros(n_rows)
  if cost_fn == COST_TREATMENT:
    is_unit = in_scope.copy()
  else:
    # A row is an allocation unit only where the data give the cost of its
    # treatment: a positive actual treatment with a positive actual cost.
    has_cost = (t_actual > 0.0) & (actual_cost > 0.0)
    if cost_fn == COST_SALES_COUPLED:
      if not has_t_ref:
        raise ValueError(
            "cost_function='sales_coupled' needs t_ref (the normalized fbar)."
        )
      if not sales_col or sales_col not in df_work.columns:
        raise ValueError(
            "cost_function='sales_coupled' needs sales_col, the sales the"
            " cost of the discount is coupled to."
        )
      if cost_scale_col:
        if cost_scale_col not in df_work.columns:
          raise ValueError(
              f"cost_scale_col '{cost_scale_col}' is not a column of the"
              " frame."
          )
        scale = pd.to_numeric(
            df_work[cost_scale_col], errors="coerce"
        ).to_numpy(dtype=float)
      valid_scale = np.isfinite(scale) & (scale > 0.0)
      scale = np.where(valid_scale, scale, 1.0)
      has_cost &= valid_scale & (t_actual < MAX_DISCOUNT_SHARE * scale)
      sales_actual = (
          pd.to_numeric(df_work[sales_col], errors="coerce")
          .fillna(0.0)
          .to_numpy(dtype=float)
      )
      # S_t(0): the sales of the row without its treatment.
      base_sales = np.maximum(sales_actual - theta * response(t_actual), 0.0)
    unit_cost = np.divide(
        actual_cost, t_actual, out=np.ones(n_rows), where=has_cost
    )
    is_unit = in_scope & has_cost
  # Rows of the target set that are not allocation units keep their actual
  # treatment: without treatment (0 stays 0), or with a treatment whose cost
  # the data do not give.
  return _TreatmentCost(
      actual=actual_cost,
      unit_cost=unit_cost,
      scale=scale,
      base_sales=base_sales,
      is_unit=is_unit,
      fixed_zero=in_scope & ~is_unit & ~(t_actual > 0.0),
      fixed_no_cost=in_scope & ~is_unit & (t_actual > 0.0),
  )


def _scope_keys(
    scope: str,
    df_work: pd.DataFrame,
    dates: pd.Series,
    geo_col: Optional[str],
    item_col: Optional[str],
) -> Optional[pd.Series]:
  """The value by which ``reallocate_within`` groups the rows of the frame.

  Args:
    scope: One of ``REALLOCATE_WITHIN``.
    df_work: The frame.
    dates: The date of every row.
    geo_col: The geo column.
    item_col: The item column.

  Returns:
    The date, the geo or the item of every row; ``None`` for ``"all"``.

  Raises:
    ValueError: For ``"geo"`` / ``"item"`` without that column in the frame.
  """
  if scope == "all":
    return None
  if scope == "date":
    return dates
  column = geo_col if scope == "geo" else item_col
  if not column or column not in df_work.columns:
    raise ValueError(
        f"reallocate_within='{scope}' needs {scope}_col, the column that"
        f" holds the {scope} of every row."
    )
  return df_work[column]


def _allocation_groups(
    unit_idx: np.ndarray, keys: Optional[pd.Series]
) -> List[np.ndarray]:
  """The allocation units of every KKT problem, as positions in the frame.

  One problem over all units, or one per value of ``keys`` (the date, the geo
  or the item of the rows).  The budget of a problem is built from the cost
  of its own units, ``K_g = (1 + b) sum_{t in g} C_t^actual``, so no budget
  moves between two values.  Rows without a value form one group of their
  own.

  Args:
    unit_idx: The positions of the allocation units.
    keys: The value of every row of the frame that ``reallocate_within``
      groups by (:func:`_scope_keys`), or ``None`` for one problem.

  Returns:
    One array of positions per KKT problem.
  """
  if keys is None or not unit_idx.size:
    return [unit_idx]
  codes, _ = pd.factorize(keys.iloc[unit_idx].astype(str))
  return [unit_idx[codes == c] for c in np.unique(codes)]


def _allocate_group(
    run: _SaturationRun, group_idx: np.ndarray
) -> SaturationAllocation:
  """Solves the KKT problem of the units ``group_idx`` of ``run``."""
  group_threshold = (
      run.threshold[group_idx]
      if run.threshold_scalar is None
      else run.threshold_scalar
  )
  if run.cost_function == COST_SALES_COUPLED:
    return allocate_sales_coupled_budget(
        family=run.family,
        alpha=run.alpha[group_idx],
        theta=run.theta[group_idx],
        t_bar=run.t_bar[group_idx],
        base_sales=run.cost.base_sales[group_idx],
        scale=run.cost.scale[group_idx],
        cost_actual=run.cost.actual[group_idx],
        t_ref=run.t_ref[group_idx],
        threshold_roi=group_threshold,
        budget_mode=run.budget_mode,
        budget_increment=run.budget_increment,
        budget_reallocate=run.budget_reallocate,
        threshold_roi_type=run.threshold_roi_type,
        treatment_type=run.treatment_type,
    )
  return allocate_saturation_budget(
      family=run.family,
      alpha=run.alpha[group_idx],
      theta=run.theta[group_idx],
      t_actual=run.t_actual[group_idx],
      t_bar=run.t_bar[group_idx],
      threshold_roi=group_threshold,
      t_ref=None if run.t_ref is None else run.t_ref[group_idx],
      budget_mode=run.budget_mode,
      budget_increment=run.budget_increment,
      budget_reallocate=run.budget_reallocate,
      threshold_roi_type=run.threshold_roi_type,
      unit_cost=(
          None
          if run.cost_function == COST_TREATMENT
          else run.cost.unit_cost[group_idx]
      ),
      treatment_type=run.treatment_type,
  )


def _allocate_units(
    run: _SaturationRun, keys: Optional[pd.Series]
) -> Tuple[
    np.ndarray, np.ndarray, List[Tuple[np.ndarray, SaturationAllocation]]
]:
  """Allocates the units of ``run``, one KKT problem per group.

  Args:
    run: The optimization.
    keys: The value of every row that ``reallocate_within`` groups by
      (:func:`_scope_keys`), or ``None`` for one problem.

  Returns:
    ``(t_opt, cost_opt, group_results)``: the treatment and the cost of every
    row after the allocation (a row that is no allocation unit keeps its
    actual values), and the positions and the result of every KKT problem.
  """
  t_opt = run.t_actual.copy()
  cost_opt = run.cost.actual.copy()
  group_results: List[Tuple[np.ndarray, SaturationAllocation]] = []
  groups = _allocation_groups(np.flatnonzero(run.cost.is_unit), keys)
  for group_idx in groups:
    if not (group_idx.size and np.any(run.t_bar[group_idx] > 0)):
      continue
    group_result = _allocate_group(run, group_idx)
    t_opt[group_idx] = group_result.allocation
    if group_result.cost is not None:
      cost_opt[group_idx] = group_result.cost
    group_results.append((group_idx, group_result))
  return t_opt, cost_opt, group_results


def _metrics_rows(
    run: _SaturationRun,
    df_work: pd.DataFrame,
    group_results: List[Tuple[np.ndarray, SaturationAllocation]],
    t_opt: np.ndarray,
    cost_opt: np.ndarray,
    periods: Tuple[Any, Any],
    start_date: Any,
    end_date: Any,
    other_cost_variables: List[str],
    target_geo: str,
    target_item: str,
    geo_col: Optional[str],
    item_col: Optional[str],
    threshold_record: Optional[Dict[str, Any]],
    cost_record: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
  """The rows of ``optimization_metrics.csv``: all, per geo and per item.

  Args:
    run: The optimization.
    df_work: The frame, with the ``optimized_*`` columns of the treatment.
    group_results: The positions and the result of every KKT problem.
    t_opt: The treatment of every row after the allocation.
    cost_opt: The cost of every row after the allocation.
    periods: ``(start, end)`` of ``opt_periods``.
    start_date: The first date of the period.
    end_date: The last date of the period.
    other_cost_variables: ``opt_other_cost_variables``.
    target_geo: Target geography (``"all"``: every geo gets a row).
    target_item: Target item (``"all"``: every item gets a row).
    geo_col: The geo column.
    item_col: The item column.
    threshold_record: Where the threshold comes from
      (:func:`threshold_columns`).
    cost_record: Further columns that describe the cost function.

  Returns:
    One dict per row of the file, its keys in the order of the columns.
  """
  treatment, treatment_amt = run.treatment, run.treatment_amt
  mode, family = run.budget_mode, run.family
  in_scope, cost_fn = run.in_scope, run.cost_function
  cols = run.columns
  alpha_series = pd.Series(run.alpha, index=df_work.index)
  # Per-unit statistics kept index-aligned so that every
  # geo / item / 'all' row of the metrics aggregates exactly its own units.
  unit_frame = pd.DataFrame(
      {
          "is_unit": run.cost.is_unit,
          "negative": False,
          "capped": False,
          "at_support_cap": False,
          "fixed_zero": run.cost.fixed_zero,
          "fixed_no_cost": run.cost.fixed_no_cost,
          "t_bar": run.t_bar,
      },
      index=df_work.index,
  )
  for group_idx, group_result in group_results:
    rows = df_work.index[group_idx]
    unit_frame.loc[rows, "negative"] = group_result.negative_roi
    unit_frame.loc[rows, "capped"] = group_result.capped_by_roi
    unit_frame.loc[rows, "at_support_cap"] = group_result.capped_by_support
  # The marginal ROI at the optimum of every solve (the smallest one among
  # its funded units; NaN under roi_target), and the solve that allocates
  # every row (-1: a row that is no unit of a solve).  A row of the metrics
  # reports the solves of its own units: their median with the min / max.
  solve_marginal = np.asarray(
      [r.marginal_roi_at_optimum for _, r in group_results], dtype=float
  )
  solve_of_row = np.full(len(df_work), -1)
  for solve, (group_idx, _) in enumerate(group_results):
    solve_of_row[group_idx] = solve
  b_inc = float(run.budget_increment) if mode == "fixed" else None
  b_realloc = bool(run.budget_reallocate) if mode == "fixed" else None
  # The money the budget is built from and the money the allocation costs,
  # per unit (the treatment itself when it is the money).
  if cost_fn == COST_TREATMENT:
    budget_base, budget_used = run.t_actual, t_opt
  else:
    budget_base = np.where(run.cost.is_unit, run.cost.actual, 0.0)
    budget_used = np.where(run.cost.is_unit, cost_opt, 0.0)

  geos = [target_geo] if target_geo != "all" else ["all"]
  if target_geo == "all" and geo_col and geo_col in df_work.columns:
    geos.extend(sorted(df_work.loc[in_scope, geo_col].dropna().unique()))
  items = [target_item] if target_item != "all" else ["all"]
  if target_item == "all" and item_col and item_col in df_work.columns:
    items.extend(sorted(df_work.loc[in_scope, item_col].dropna().unique()))

  df_scope = df_work.loc[in_scope]
  results = []
  for geo_value in geos:
    for item_value in items:
      df_sub = df_scope
      if geo_value != "all":
        df_sub = df_sub[df_sub[geo_col] == geo_value]
      if item_value != "all":
        df_sub = df_sub[df_sub[item_col] == item_value]
      if df_sub.empty:
        continue

      if treatment_amt in df_sub.columns:
        total_cost = float(df_sub[treatment_amt].sum())
      else:
        total_cost = float(df_sub[treatment].sum())
      optimized_total = float(df_sub[cols.opt_spend].sum())
      inc_kpi = (
          float(df_sub[cols.kpi].sum()) if cols.kpi in df_sub.columns else 0.0
      )
      opt_inc_kpi = float(df_sub[cols.opt_kpi].sum())

      total_cost_cv = 0.0
      for cost_var in other_cost_variables:
        if cost_var in df_sub.columns:
          total_cost_cv += float(df_sub[cost_var].sum())
      reduction = total_cost - optimized_total
      increase_pct = reduction / total_cost_cv if total_cost_cv != 0 else 0.0

      # alpha_i is row-varying under population_median_normalize,
      # so summarise over exactly the rows this metrics row aggregates.
      sub_alpha = alpha_series.loc[df_sub.index]
      sub_pos = df_work.index.get_indexer(df_sub.index)
      sub_units = unit_frame.loc[df_sub.index]
      sub_budget_base = float(np.sum(budget_base[sub_pos]))
      budget_sub = (
          (1.0 + float(run.budget_increment)) * sub_budget_base
          if mode == "fixed"
          else None
      )
      allocated_cost_sub = float(np.sum(budget_used[sub_pos]))
      threshold_cols = threshold_columns(
          run.threshold[sub_pos],
          None if run.margin is None else run.margin[sub_pos],
          run.treatment_type,
          threshold_record,
      )
      sub_solves = np.unique(solve_of_row[sub_pos])
      sub_marginal = solve_marginal[sub_solves[sub_solves >= 0]]
      sub_marginal = sub_marginal[np.isfinite(sub_marginal)]

      row = {
          "treatment": treatment,
          "other_cost_variables": other_cost_variables,
          "target_geo": geo_value,
          "target_item": item_value,
          "periods_start_date": (
              periods[0] if periods else str(start_date.date())
          ),
          "periods_end_date": periods[1] if periods else str(end_date.date()),
          "threshold_roi": threshold_cols.pop("threshold_roi"),
          # What the threshold bounds: the ROI of every unit ("average") or
          # its marginal ROI ("marginal").
          "threshold_roi_type": run.threshold_roi_type,
          "saturation_family": family,
          "alpha_hat": float(sub_alpha.median()),
          # Equal to alpha_hat unless the normalization made alpha_i vary.
          "alpha_hat_min": float(sub_alpha.min()),
          "alpha_hat_max": float(sub_alpha.max()),
          # The reference point of fbar in RAW units
          # (median over the aggregated rows; None for the un-normalized f).
          "T_ref_raw": (
              None
              if run.t_ref is None
              else float(np.median(run.t_ref[sub_pos]))
          ),
          "budget_increment": b_inc,
          # Adjacent to total_cost_of_treatment_in_periods.
          "total_cost_of_treatment_in_periods": total_cost,
          f"incremental_KPI_{treatment}": inc_kpi,
          f"roi_{treatment}": inc_kpi / total_cost if total_cost else 0.0,
          # Adjacent to optimized_total_cost_of_treatment_in_periods.
          "optimized_total_cost_of_treatment_in_periods": optimized_total,
          f"optimized_incremental_KPI_{treatment}": opt_inc_kpi,
          f"optimized_roi_{treatment}": (
              opt_inc_kpi / optimized_total if optimized_total else 0.0
          ),
          "reduction_of_cost_of_treatment": reduction,
          "total_cost_of_other_cost_variables": total_cost_cv,
          "increase_pct_of_total_cost_of_other_cost_variables": increase_pct,
          # Optimization statistics.  budget / allocated_cost /
          # unspent_budget and the unit counts are aggregated over the units
          # of this row (so a geo row may show a negative unspent_budget when
          # budget was reallocated INTO the geo); the marginal ROI at the
          # optimum is that of the solves that allocate the units of this row
          # (one solve under reallocate_within = "all"; otherwise one per
          # date / geo / item: median with min / max); budget_mode and the
          # scope are properties of the whole problem.  budget and
          # allocated_cost are in money (the cost of the allocation units);
          # budget is empty under budget_mode = "roi_target".
          "budget_mode": mode,
          "budget_reallocate": b_realloc,
          "reallocate_within": run.reallocate_within,
          "cap_quantile": float(run.cap_quantile),
          # Modelling premise of the allocation (documented in the README):
          # no carryover / adstock, so spend moves across the allocation
          # units (rows) as allowed by reallocate_within.
          "assumptions": "no_carryover",
          "budget": budget_sub,
          "allocated_cost": allocated_cost_sub,
          "unspent_budget": (
              None
              if budget_sub is None
              else float(budget_sub - allocated_cost_sub)
          ),
          "marginal_roi_at_optimum": (
              float(np.median(sub_marginal)) if sub_marginal.size else None
          ),
          "marginal_roi_at_optimum_min": (
              float(sub_marginal.min()) if sub_marginal.size else None
          ),
          "marginal_roi_at_optimum_max": (
              float(sub_marginal.max()) if sub_marginal.size else None
          ),
          "n_units": int(sub_units["is_unit"].sum()),
          "n_units_excluded_negative_roi": int(sub_units["negative"].sum()),
          "n_units_capped_by_roi": int(sub_units["capped"].sum()),
          "n_units_at_support_cap": int(sub_units["at_support_cap"].sum()),
          # The treatment type, the cost function in force and the rows of
          # the target set that keep their actual treatment because the data
          # give no cost for it.
          "treatment_type": run.treatment_type,
          "cost_function": cost_fn,
          "n_rows_fixed_zero_treatment": int(sub_units["fixed_zero"].sum()),
          "n_rows_fixed_no_cost": int(sub_units["fixed_no_cost"].sum()),
      }
      row.update(cost_record or {})
      row.update(threshold_cols)
      if run.margin is not None:
        row[cols.profit] = float(df_sub[cols.profit].sum())
        row[cols.opt_profit] = float(df_sub[cols.opt_profit].sum())
      results.append(row)
  return results


def optimize_saturation(
    df_1a_consolidated: pd.DataFrame,
    treatment: str,
    treatment_amt: str,
    periods: Tuple[Any, Any],
    family: str,
    alpha: Union[float, np.ndarray],
    theta: np.ndarray,
    gain: Optional[np.ndarray] = None,
    budget_increment: float = 0.0,
    threshold_roi: Union[float, Sequence[float]] = 1.0,
    other_cost_variables: Optional[Sequence[str]] = None,
    target_geo: str = "all",
    target_item: str = "all",
    outcome_col: Optional[str] = None,
    t_ref: Optional[Union[float, np.ndarray]] = None,
    budget_mode: str = "fixed",
    budget_reallocate: bool = True,
    opt_geos: Optional[Sequence[Any]] = None,
    opt_items: Optional[Sequence[Any]] = None,
    cap_quantile: float = DEFAULT_CAP_QUANTILE,
    reallocate_within: str = "all",
    threshold_roi_type: str = "average",
    treatment_type: str = "spend",
    cost_function: str = COST_TREATMENT,
    cost_scale_col: Optional[str] = None,
    gross_margin: Optional[Union[float, Sequence[float]]] = None,
    threshold_record: Optional[Dict[str, Any]] = None,
    cost_record: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> pd.DataFrame:
  """Runs the saturation-aware optimization and writes the Phase 4 outputs.

  The budget and the ROI count money.  ``cost_function`` says how the
  treatment ``T_t`` of a unit becomes money ``C_t(T_t)``:

  * ``"treatment"`` (``treatment_type="spend"``): the treatment is the money.
  * ``"fixed_unit_cost"``: ``C_t(T) = c_t T`` with the unit cost of the row,
    ``c_t = actual cost / actual treatment`` (``treatment_amt`` / the
    treatment).  It reproduces the actual cost of every unit exactly.
  * ``"sales_coupled"`` (a ``price`` / ``percentage`` discount on all sales of
    the row, with the sales as the outcome): ``C_t(T) = S_t(T) d / (1 - d)``,
    ``d = T / scale_t``, where the sales ``S_t(T) = S_t(0) + theta_t fbar(T)``
    follow the treatment and ``S_t(0) = max(S_t^actual - theta_t
    fbar(T_t^actual), 0)`` (:func:`allocate_sales_coupled_budget`).

  With a cost function other than ``"treatment"`` a row is an allocation unit
  only where the data give the cost of its treatment, i.e. where both its
  actual treatment and its actual cost are positive.  Every other row of the
  target set keeps its actual treatment: a row without treatment stays
  without (no new discount, no new delivery), because the data do not say
  what its treatment would cost.

  The allocation units are the rows (geo x item x date) inside
  ``opt_periods`` that belong to ``opt_geos x opt_items`` (``None`` = all);
  the support cap of a unit is ``T_bar_t = max(Q_q(cell_t), T_t^actual)``
  with ``Q_q`` the ``cap_quantile``-quantile of the positive actual treatment
  within its geo x item cell over the whole frame (``q = 1``: the cell
  maximum; :func:`_cell_cap`); the ROI threshold is the per-unit cap
  ``T_t^r`` on the ROI of the unit or on its marginal ROI
  (``threshold_roi_type``); the problem is solved in one KKT pass by
  :func:`allocate_saturation_budget` (``reallocate_within = "all"``) or in
  one KKT pass per date, per geo or per item, each with the budget of its own
  units, ``K_g = (1 + b) sum_{t in g} C_t^actual`` (``reallocate_within =
  "date"``: spend moves across geos and items within a day but never across
  days; ``"geo"`` / ``"item"``: it moves within a geo / an item but never
  between two).  Rows outside the target set keep their pre-optimization
  values in the ``optimized_*`` columns.

  Carryover (adstock) is NOT modelled: the response of a row depends on that
  row's spend only, which is what lets the KKT problem separate across units.
  Under ``"all"`` the optimizer therefore moves spend freely across days as
  well as across geos and items; interpret the result at the geo x item x
  period level (totals over ``opt_periods``) rather than day by day, or use
  ``"date"`` to keep each day's total fixed.

  With ``t_ref`` (the reference point in RAW
  treatment units, ``c_i * T_ref``) the objective is
  ``sum_t theta_t fbar(T_t; alpha_i, T_ref_raw_i)`` -- exactly what Phases 1-3
  estimated ``theta`` against.  Without ``t_ref`` the pre-normalization
  ``gain * f`` objective is used (legacy call sites).

  Args:
    df_1a_consolidated: The consolidated frame (a working copy is returned; the
      input is never modified in place).
    treatment: Treatment column ``T``.
    treatment_amt: Monetary spend column associated with the treatment. Equal to
      ``treatment`` for spend treatments.
    periods: ``(start, end)`` of ``opt_periods``.
    family: The saturation family.
    alpha: The fixed ``alpha_hat`` from Phase 0, expressed in RAW treatment
      units. A scalar, or one value per row when ``population_median_normalize``
      induces a row-varying ``alpha_i`` (treatment normalization bridge).
    theta: ``theta_hat_t = p(X_t)' beta_hat`` in KPI units (one value per row),
      as estimated by Phases 1-3 against ``fbar``.
    gain: Treatment normalization bridge for the un-normalized ``f``. The
      per-row factor satisfying ``f(T/c; alpha) = gain * f(T; alpha_i)``; ``1``
      for ``exp`` / ``log`` and ``c ** (-alpha)`` for ``power``. ``None`` means
      no normalization.  Ignored when ``t_ref`` is given.
    budget_increment: ``b >= -1`` (``budget_mode = fixed`` only).
    threshold_roi: ``r = opt_threshold_roi >= 0``: one number, or one value
      per row (a threshold column, or the thresholds of a gross margin
      column).
    other_cost_variables: Existing ``opt_other_cost_variables``.
    target_geo: Target geography (kept for output parity).
    target_item: Target item (kept for output parity).
    outcome_col: The outcome column, used for ``optimized_<outcome>``.
    t_ref: ``T_ref`` in RAW treatment units (scalar, or one
      value per row -- ``saturation.raw_scale_reference``).  ``None`` keeps the
      un-normalized objective.
    budget_mode: ``"fixed"`` (default) | ``"roi_target"``.
    budget_reallocate: See :func:`allocate_saturation_budget` (fixed only).
    opt_geos: Geos whose rows are allocation units (``None`` = all).
    opt_items: Items whose rows are allocation units (``None`` = all).
    cap_quantile: ``q`` of the support cap ``T_bar_t = max(Q_q(cell_t),
      T_t^actual)`` (``optimization.cap_quantile``; default 1.0 = cell
      maximum).
    reallocate_within: ``"all"`` (default: one KKT problem over all units) |
      ``"date"`` | ``"geo"`` | ``"item"`` (one KKT problem per date / geo /
      item with the budget of its own units; no budget moves between two
      dates / geos / items).  ``optimization.reallocate_within``.
    threshold_roi_type: ``"average"`` (default: the ROI of every unit is
      ``>= r``) | ``"marginal"`` (the marginal ROI of every unit is ``>= r``);
      see :func:`allocate_saturation_budget`.
      ``optimization.threshold_roi_type``.
    treatment_type: ``"spend"`` (default), ``"impressions"``, ``"price"`` or
      ``"percentage"``: it decides how the treatment is aggregated on the
      treatment chart, how the gross profit counts the cost, and which gross
      margin a threshold stands for (:func:`margin_from_threshold`).
    cost_function: One of ``COST_FUNCTIONS``; see above.
    cost_scale_col: ``"sales_coupled"`` only: the column holding ``scale_t``
      (the benchmark price of a ``price`` treatment); ``None`` for a rate
      (``scale_t = 1``).
    gross_margin: The gross margin ``m`` (one number, or one value per row),
      or ``None``.  When given, the incremental gross profit before and after
      the optimization is added to the outputs
      (:func:`incremental_gross_profit`).
    threshold_record: Where ``threshold_roi`` comes from, for
      ``optimization_metrics.csv`` (:func:`threshold_columns`).
    cost_record: Further columns for ``optimization_metrics.csv`` that
      describe how the cost function was selected (e.g. the result of the
      check of a ``percentage`` cost column).
    **kwargs: ``date_col``, ``geo_col``, ``item_col``, ``sales_col``,
      ``out_dir``.

  Returns:
    A copy of ``df_1a_consolidated`` carrying the ``optimized_*`` columns.

  Raises:
    ValueError: On an unknown ``budget_mode`` / ``reallocate_within`` /
      ``threshold_roi_type`` / ``cost_function``, a ``cap_quantile`` outside
      ``(0, 1]``, ``reallocate_within`` of ``"geo"`` / ``"item"`` without
      ``geo_col`` / ``item_col`` in the frame, a cost function other than
      ``"treatment"`` without the cost column ``treatment_amt`` in the frame,
      or ``"sales_coupled"`` without ``t_ref`` or ``sales_col``.
  """
  other_cost_variables = list(other_cost_variables or [])
  date_col = kwargs.get("date_col", "Date")
  geo_col = kwargs.get("geo_col", None)
  item_col = kwargs.get("item_col", None)
  sales_col = kwargs.get("sales_col", None)
  out_dir = kwargs.get("out_dir", "")
  # ---- Input checks ---------------------------------------------------
  mode = _setting("budget_mode", budget_mode, BUDGET_MODES, "fixed")
  scope = _setting(
      "reallocate_within", reallocate_within, REALLOCATE_WITHIN, "all"
  )
  roi_type = _setting(
      "threshold_roi_type", threshold_roi_type, THRESHOLD_ROI_TYPES, "average"
  )
  cost_fn = str(cost_function or COST_TREATMENT)
  if cost_fn not in COST_FUNCTIONS:
    raise ValueError(
        f"cost_function must be one of {list(COST_FUNCTIONS)} (got"
        f" '{cost_function}')."
    )

  cols = _columns(treatment)
  opt_dir = os.path.join(out_dir, "007_optimization")
  os.makedirs(opt_dir, exist_ok=True)

  # ---- The rows of the optimization -------------------------------------
  df_work = df_1a_consolidated.copy()
  dates, start_date, end_date, in_scope = _optimization_scope(
      df_work, date_col, periods, opt_geos, opt_items, geo_col, item_col
  )
  scope_keys = _scope_keys(scope, df_work, dates, geo_col, item_col)

  t_actual = (
      pd.to_numeric(df_work[treatment], errors="coerce")
      .fillna(0.0)
      .to_numpy(dtype=float)
  )
  kpi_actual = (
      pd.to_numeric(df_work.get(cols.kpi, 0.0), errors="coerce")
      .fillna(0.0)
      .to_numpy(dtype=float)
  )
  theta = np.nan_to_num(np.asarray(theta, dtype=float), nan=0.0)

  # Treatment normalization bridge.  Phases 1-3 estimated theta against
  # `fbar(T/c; alpha, T_ref)`; Phase 4 budgets in RAW units.  The identity
  # `fbar(T/c; alpha, T_ref) = fbar(T; alpha_i, c T_ref)` holds exactly, so with
  # `t_ref` the objective is `theta` against the per-row `alpha_i` and
  # `T_ref_raw_i` -- no gain.  Without `t_ref` (un-normalized f) the two are
  # reconciled by `f(T/c; alpha) = gain_i * f(T; alpha_i)`, i.e. by optimizing
  # `theta * gain`.
  alpha_vec = np.broadcast_to(np.asarray(alpha, dtype=float), t_actual.shape)
  if t_ref is not None:
    t_ref_vec: Optional[np.ndarray] = np.broadcast_to(
        np.asarray(t_ref, dtype=float), t_actual.shape
    )
    gain_vec = np.ones_like(t_actual)
  else:
    t_ref_vec = None
    if gain is None:
      gain_vec = np.ones_like(t_actual)
    else:
      gain_vec = np.broadcast_to(np.asarray(gain, dtype=float), t_actual.shape)

  def _response(t_values: np.ndarray) -> np.ndarray:
    """The response on the SAME scale Phases 1-3 used."""
    if t_ref_vec is not None:
      return saturation.normalized_saturation(
          t_values, family, alpha_vec, t_ref_vec
      )
    return gain_vec * saturation.apply_saturation(t_values, family, alpha_vec)

  # The ROI threshold and the gross margin of every row (a scalar is repeated).
  n_rows = len(df_work)
  threshold_all = _per_row(threshold_roi, n_rows)
  threshold_scalar = _constant_threshold(threshold_roi)
  margin_all = None if gross_margin is None else _per_row(gross_margin, n_rows)

  # ---- The cost of the treatment --------------------------------------
  cost = _treatment_cost(
      df_work,
      treatment,
      treatment_amt,
      cost_fn,
      cost_scale_col,
      sales_col,
      t_actual,
      theta,
      _response,
      t_ref_vec is not None,
      in_scope,
  )

  # T_bar_t = max(Q_q(cell_t), T_t^actual): the cap_quantile-quantile of the
  # positive actual treatment within the geo x item cell of the unit (over
  # the whole frame), floored at the unit's own actual treatment.
  key_cols = [c for c in (geo_col, item_col) if c and c in df_work.columns]
  t_bar_all = _cell_cap(
      t_actual, df_work[key_cols] if key_cols else None, cap_quantile
  )
  run = _SaturationRun(
      treatment=treatment,
      treatment_amt=treatment_amt,
      columns=cols,
      family=family,
      budget_mode=mode,
      budget_increment=budget_increment,
      budget_reallocate=budget_reallocate,
      threshold_roi_type=roi_type,
      reallocate_within=scope,
      cap_quantile=cap_quantile,
      treatment_type=treatment_type,
      cost_function=cost_fn,
      in_scope=in_scope,
      t_actual=t_actual,
      theta=theta * gain_vec,
      alpha=alpha_vec,
      t_ref=t_ref_vec,
      t_bar=t_bar_all,
      threshold=threshold_all,
      threshold_scalar=threshold_scalar,
      margin=margin_all,
      cost=cost,
  )

  # ---- The allocation -------------------------------------------------
  t_opt, cost_opt, group_results = _allocate_units(run, scope_keys)

  # `f` is reported on the SAME scale Phases 1-3 used, i.e.
  # fbar(T/c; alpha, T_ref) or, without t_ref, f(T/c; alpha).
  f_opt = _response(t_opt)
  kpi_opt = f_opt * theta
  # Rows that were not optimized keep their pre-optimization values: the rows
  # outside the target set and, with a cost function, the rows that are not
  # allocation units.
  kpi_opt = np.where(cost.is_unit, kpi_opt, kpi_actual)
  if cost_fn == COST_TREATMENT:
    # The treatment IS the money, so C(T) = T.
    cost_opt = np.where(in_scope, t_opt, cost.actual)

  # ---- Outputs: consolidated CSV columns -----------------------------
  df_work[cols.opt_treatment] = t_opt
  df_work[cols.opt_transformed] = np.where(
      in_scope, f_opt, _response(t_actual)
  )
  df_work[cols.opt_kpi] = kpi_opt
  df_work[cols.opt_spend] = cost_opt

  with np.errstate(divide="ignore", invalid="ignore"):
    df_work[cols.opt_roi] = np.divide(
        kpi_opt,
        cost_opt,
        out=np.zeros_like(kpi_opt, dtype=float),
        where=cost_opt != 0,
    )

  if outcome_col and outcome_col in df_work.columns:
    y_actual = pd.to_numeric(df_work[outcome_col], errors="coerce").fillna(0.0)
    df_work[f"optimized_{outcome_col}"] = y_actual.to_numpy(dtype=float) + (
        kpi_opt - kpi_actual
    )

  if margin_all is not None:
    df_work[cols.profit] = incremental_gross_profit(
        kpi_actual, cost.actual, margin_all, treatment_type
    )
    df_work[cols.opt_profit] = incremental_gross_profit(
        kpi_opt, cost_opt, margin_all, treatment_type
    )

  # ---- Outputs: optimization_metrics.csv -----------------------------
  results = _metrics_rows(
      run,
      df_work,
      group_results,
      t_opt,
      cost_opt,
      periods,
      start_date,
      end_date,
      other_cost_variables,
      target_geo,
      target_item,
      geo_col,
      item_col,
      threshold_record,
      cost_record,
  )
  if results:
    pd.DataFrame(results).to_csv(
        os.path.join(opt_dir, "optimization_metrics.csv"), index=False
    )

  # ---- Outputs: charts -----------------------------------------------
  opt_outcome_col = (
      f"optimized_{outcome_col}"
      if outcome_col and f"optimized_{outcome_col}" in df_work.columns
      else None
  )
  _plot_saturation_optimization(
      df_work,
      treatment=treatment,
      treatment_amt=treatment_amt,
      kpi_col=cols.kpi,
      opt_treatment_col=cols.opt_treatment,
      opt_spend_col=cols.opt_spend,
      opt_kpi_col=cols.opt_kpi,
      date_col=date_col,
      geo_col=geo_col,
      item_col=item_col,
      sales_col=sales_col,
      outcome_col=outcome_col,
      opt_outcome_col=opt_outcome_col,
      threshold_roi=threshold_roi,
      opt_dir=opt_dir,
      start_date=start_date,
      end_date=end_date,
      treatment_type=treatment_type,
      threshold_roi_type=roi_type,
      profit_col=cols.profit if margin_all is not None else None,
      opt_profit_col=cols.opt_profit if margin_all is not None else None,
  )
  return df_work


def _timeseries_line_chart(
    dates: Any,
    series: Sequence[Tuple[Any, str, str]],
    out_path: str,
    title: str,
    start_date: Any,
    end_date: Any,
    y_label: str = "Amount",
) -> None:
  """Draws a date-indexed line chart with one line per entry of ``series``.

  One panel of the shared 007_optimization geometry
  (:func:`_timeseries_figure`).

  Args:
    dates: The x values (the date column of the aggregated frame).
    series: ``(values, color, label)`` triples, drawn in order.
    out_path: Destination png path.
    title: Chart title.
    start_date: Inclusive start of the optimization period (shaded band with
      dashed edges, see :func:`_mark_period`).
    end_date: Inclusive end of the optimization period.
    y_label: Y-axis label.
  """
  fig, (ax,) = _timeseries_figure(1)
  for values, color, label in series:
    ax.plot(dates, values, color=color, linewidth=3, label=label)
  _mark_period(ax, start_date, end_date)
  _style_timeseries_panel(ax, title, y_label)
  _style_date_axis(ax)
  fig.savefig(out_path, dpi=200)
  plt.close(fig)


def _plot_outcome_chart(
    df_ts: pd.DataFrame,
    date_col: str,
    prefix: str,
    title_prefix: str,
    outcome_col: Optional[str],
    opt_outcome_col: Optional[str],
    opt_dir: str,
    threshold_roi: Any,
    start_date: Any,
    end_date: Any,
) -> None:
  """Writes ``<prefix>_<outcome>.png`` -- the business bottom line.

  One two-line chart: the observed outcome (red, ``Original KPI``) against the
  projected outcome under the optimized spend (blue, ``Estimated total KPI
  with optimal treatment``), i.e. ``Y + (KPI_opt - KPI)`` summed per date.
  Shared by both optimizers so the HTML report shows the chart in the same
  position whatever ``simple_optimization`` is.  Nothing is written when
  either column is missing from ``df_ts``.

  Args:
    df_ts: Date-aggregated frame for this dimension, sorted by date.
    date_col: Date column name.
    prefix: Filename prefix (``total``, ``geo_<geo>`` or ``item_<item>``).
    title_prefix: Human-readable prefix for the chart title.
    outcome_col: The outcome column ``Y``, if available.
    opt_outcome_col: The projected outcome under the optimized spend, if
      available.
    opt_dir: Destination directory.
    threshold_roi: The ROI floor, annotated in the title.
    start_date: Inclusive start of the optimization period.
    end_date: Inclusive end of the optimization period.
  """
  if not (
      outcome_col
      and opt_outcome_col
      and outcome_col in df_ts.columns
      and opt_outcome_col in df_ts.columns
  ):
    return
  _timeseries_line_chart(
      df_ts[date_col],
      [
          (df_ts[outcome_col], "red", f"Original KPI ({outcome_col})"),
          (
              df_ts[opt_outcome_col],
              "blue",
              "Estimated total KPI with optimal treatment",
          ),
      ],
      os.path.join(opt_dir, f"{prefix}_{outcome_col}.png"),
      f"{title_prefix} {outcome_col}{_threshold_text(threshold_roi)}",
      start_date,
      end_date,
  )


def _plot_spend_charts(
    df_ts: pd.DataFrame,
    date_col: str,
    prefix: str,
    title_prefix: str,
    treatment: str,
    opt_treatment_col: str,
    outcome_col: Optional[str],
    opt_outcome_col: Optional[str],
    opt_dir: str,
    threshold_roi: Any,
    start_date: Any,
    end_date: Any,
    treatment_y_label: str = "Amount",
) -> None:
  """Writes the two-line charts of the saturation optimizer for one dimension.

  Each chart carries exactly two lines so the comparison it is meant to
  support is unambiguous:

  * ``<prefix>_original_vs_optimal_treatment.png`` - purple actual treatment
    against green optimized treatment (the decision).
  * ``<prefix>_<outcome>.png`` - red observed outcome against blue projected
    outcome (the business bottom line; :func:`_plot_outcome_chart`, which the
    simple optimizer draws as well).

  The causal gain (incremental KPI before / after the optimization) is the
  ``<prefix>_timeseries_incremental_effect_before_after.png`` chart written by
  :func:`plot_before_after_charts` for both optimizers.

  Args:
    df_ts: Date-aggregated frame for this dimension, sorted by date.
    date_col: Date column name.
    prefix: Filename prefix (``total``, ``geo_<geo>`` or ``item_<item>``).
    title_prefix: Human-readable prefix for chart titles.
    treatment: Actual treatment column ``T``.
    opt_treatment_col: ``optimized_<treatment>``.
    outcome_col: The outcome column, if available.
    opt_outcome_col: ``optimized_<outcome>``, if available.
    opt_dir: Destination directory.
    threshold_roi: The ROI floor, annotated in the titles.
    start_date: Inclusive start of the optimization period.
    end_date: Inclusive end of the optimization period.
    treatment_y_label: Y-axis label of the treatment chart (a non-spend
      treatment names its unit and aggregation there).
  """
  dates = df_ts[date_col]

  if treatment in df_ts.columns and opt_treatment_col in df_ts.columns:
    _timeseries_line_chart(
        dates,
        [
            (df_ts[treatment], "purple", f"Original treatment ({treatment})"),
            (df_ts[opt_treatment_col], "green", "Optimal treatment"),
        ],
        os.path.join(opt_dir, f"{prefix}_original_vs_optimal_treatment.png"),
        f"{title_prefix} Original vs Optimal Treatment"
        f"{_threshold_text(threshold_roi)}",
        start_date,
        end_date,
        y_label=treatment_y_label,
    )

  _plot_outcome_chart(
      df_ts,
      date_col=date_col,
      prefix=prefix,
      title_prefix=title_prefix,
      outcome_col=outcome_col,
      opt_outcome_col=opt_outcome_col,
      opt_dir=opt_dir,
      threshold_roi=threshold_roi,
      start_date=start_date,
      end_date=end_date,
  )


def _with_weighted_means(
    df_ts: pd.DataFrame,
    subset: pd.DataFrame,
    date_col: str,
    value_cols: Sequence[str],
    weight_col: Optional[str],
) -> pd.DataFrame:
  """Replaces the per-date sums of ``value_cols`` by weighted means.

  Args:
    df_ts: The date-aggregated frame (sums), sorted by date.
    subset: The row-level frame ``df_ts`` was aggregated from.
    date_col: Date column.
    value_cols: The columns to average (the actual and the optimized
      treatment).
    weight_col: The actual sales, the weights; a date whose weights add up to
      0 (or a missing ``weight_col``) gets the plain mean.

  Returns:
    ``df_ts`` with ``value_cols`` holding the weighted mean of every date.
  """
  if not value_cols:
    return df_ts
  frame = pd.DataFrame({date_col: subset[date_col].to_numpy()})
  if weight_col and weight_col in subset.columns:
    weights = np.maximum(_numeric(subset[weight_col]), 0.0)
  else:
    weights = np.zeros(len(subset))
  frame["__weight__"] = weights
  frame["__count__"] = 1.0
  for col in value_cols:
    values = _numeric(subset[col])
    frame[f"__weighted__{col}"] = weights * values
    frame[f"__plain__{col}"] = values
  sums = frame.groupby(date_col, as_index=False, observed=False).sum()
  means = pd.DataFrame({date_col: sums[date_col]})
  weight_total = sums["__weight__"].where(sums["__weight__"] > 0.0)
  for col in value_cols:
    weighted = sums[f"__weighted__{col}"] / weight_total
    plain = sums[f"__plain__{col}"] / sums["__count__"]
    means[col] = weighted.fillna(plain)
  out = df_ts.drop(columns=list(value_cols)).merge(
      means, on=date_col, how="left"
  )
  return out.sort_values(date_col)


def _plot_saturation_optimization(
    df_work: pd.DataFrame,
    treatment: str,
    treatment_amt: str,
    kpi_col: str,
    opt_treatment_col: str,
    opt_spend_col: str,
    opt_kpi_col: str,
    date_col: str,
    geo_col: Optional[str],
    item_col: Optional[str],
    sales_col: Optional[str],
    outcome_col: Optional[str],
    opt_outcome_col: Optional[str],
    threshold_roi: Any,
    opt_dir: str,
    start_date: Any,
    end_date: Any,
    treatment_type: str = "spend",
    threshold_roi_type: Optional[str] = None,
    profit_col: Optional[str] = None,
    opt_profit_col: Optional[str] = None,
) -> None:
  """Draws the optimization charts for every dimension.

  Emits, for ``total``, each geo and each item, the two two-line charts of
  :func:`_plot_spend_charts` and the before / after charts shared with the
  simple optimizer (:func:`plot_before_after_charts`).  Every treatment type
  gets the same charts.  The treatment chart of a non-spend treatment shows
  the treatment in its own unit, aggregated per date as
  :func:`treatment_aggregation` says (impressions: sum; ``percentage`` /
  ``price``: mean weighted by the actual sales).

  Args:
    df_work: The working frame already carrying the ``optimized_*`` columns.
    treatment: Treatment column ``T``.
    treatment_amt: Actual monetary spend column.
    kpi_col: ``estimated_incremental_KPI_<treatment>``.
    opt_treatment_col: ``optimized_<treatment>``.
    opt_spend_col: ``optimized_<treatment>_spend``.
    opt_kpi_col: ``optimized_incremental_KPI_<treatment>``.
    date_col: Date column used for the time axis.
    geo_col: Optional geography column.
    item_col: Optional item column.
    sales_col: Optional sales column, aggregated for parity with the previous
      output.
    outcome_col: The outcome column ``Y``.
    opt_outcome_col: ``optimized_<outcome>``.
    threshold_roi: The ROI floor, annotated on the charts.
    opt_dir: Destination directory (``.../007_optimization``).
    start_date: Inclusive start of the optimization period.
    end_date: Inclusive end of the optimization period.
    treatment_type: The treatment type.
    threshold_roi_type: ``"average"`` or ``"marginal"`` (named next to the
      threshold line of the ROI chart).
    profit_col: Incremental gross profit before the optimization, or ``None``
      when no gross margin was given.
    opt_profit_col: Incremental gross profit after the optimization, or
      ``None``.
  """
  if not date_col or date_col not in df_work.columns:
    return
  treatment_agg = treatment_aggregation(treatment_type)

  spend_col = treatment_amt if treatment_amt in df_work.columns else treatment

  chart_frame = df_work.copy()
  chart_frame[date_col] = pd.to_datetime(chart_frame[date_col], errors="coerce")

  # Yearly before / after summary (the matrix under the charts in the HTML
  # report).  `g(T) = T` for spend treatments, so the actual spend column is
  # the treatment itself unless a separate spend column was given.
  write_yearly_summary(
      chart_frame,
      treatment=treatment,
      date_col=date_col,
      geo_col=geo_col,
      item_col=item_col,
      spend_col=spend_col,
      opt_spend_col=opt_spend_col,
      kpi_col=kpi_col,
      opt_kpi_col=opt_kpi_col,
      treatment_col=treatment if treatment_agg else None,
      opt_treatment_col=opt_treatment_col if treatment_agg else None,
      treatment_agg=treatment_agg,
      weight_col=sales_col,
      profit_col=profit_col,
      opt_profit_col=opt_profit_col,
      out_dir=opt_dir,
  )

  levels = _dimension_levels(chart_frame, geo_col, item_col)

  candidate_cols = [
      sales_col,
      spend_col,
      kpi_col,
      opt_spend_col,
      opt_kpi_col,
      treatment,
      opt_treatment_col,
      outcome_col,
      opt_outcome_col,
      profit_col,
      opt_profit_col,
  ]
  agg_dict = {
      col: "sum" for col in candidate_cols if col and col in chart_frame.columns
  }
  if not agg_dict:
    return
  treatment_y_label = "Amount"
  if treatment_agg == TREATMENT_AGG_SUM:
    treatment_y_label = f"{treatment} (sum)"
  elif treatment_agg == TREATMENT_AGG_WEIGHTED_MEAN:
    treatment_y_label = f"{treatment} (mean weighted by actual sales)"

  for level_type, level_value in levels:
    if level_type == "total":
      subset = chart_frame
      prefix, title_prefix = "total", "Total"
    elif level_type == "geo":
      subset = chart_frame[chart_frame[geo_col] == level_value]
      prefix, title_prefix = f"geo_{level_value}", f"[{level_value}]"
    else:
      subset = chart_frame[chart_frame[item_col] == level_value]
      prefix, title_prefix = f"item_{level_value}", f"[{level_value}]"
    if subset.empty:
      continue

    df_ts = (
        subset.groupby(date_col, as_index=False, observed=False)
        .agg(agg_dict)
        .sort_values(date_col)
    )
    if treatment_agg == TREATMENT_AGG_WEIGHTED_MEAN:
      # A rate or a price gap does not add up over rows: replace the sums by
      # the mean of every date with the actual sales as weights.
      df_ts = _with_weighted_means(
          df_ts,
          subset,
          date_col,
          [c for c in (treatment, opt_treatment_col) if c in subset.columns],
          sales_col,
      )

    _plot_spend_charts(
        df_ts,
        date_col=date_col,
        prefix=prefix,
        title_prefix=title_prefix,
        treatment=treatment,
        opt_treatment_col=opt_treatment_col,
        outcome_col=outcome_col,
        opt_outcome_col=opt_outcome_col,
        opt_dir=opt_dir,
        threshold_roi=threshold_roi,
        start_date=start_date,
        end_date=end_date,
        treatment_y_label=treatment_y_label,
    )
    plot_before_after_charts(
        df_ts,
        date_col=date_col,
        prefix=prefix,
        title_prefix=title_prefix,
        spend_col=spend_col,
        opt_spend_col=opt_spend_col,
        kpi_col=kpi_col,
        opt_kpi_col=opt_kpi_col,
        opt_dir=opt_dir,
        threshold_roi=threshold_roi,
        start_date=start_date,
        end_date=end_date,
        threshold_roi_type=threshold_roi_type,
        profit_col=profit_col,
        opt_profit_col=opt_profit_col,
    )
