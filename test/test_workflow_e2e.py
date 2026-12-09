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

"""End-to-end guards: full ``run_full_pipeline`` runs of the orchestrator.

* ``family=None`` (no ``saturation`` block): the legacy path is intact (no
  ``<d_col>_transformed`` column, no ``step0_saturation/``) and the
  cluster-key determination rule still records the adopted 2-way keys.
* A raw ``price`` treatment runs as its gap from the benchmark price
  (``price_gap``), with the benchmark among the covariates and the price
  investment built from ``sales_col``.
* ``family`` set: Phase 0 (Stage A split + Stage B alpha selection) and the
  Phase 4 saturation-aware optimizer both run and emit their artifacts,
  including under ``population_median_normalize_cols`` with widely varying geo
  populations.
* Non-spend treatments (``percentage`` / ``impressions`` / ``price``) run the
  saturation-aware optimizer with a cost function: the unit cost of every
  row, or the sales-coupled cost of a discount on all sales.
* The Phase 4 linear fallback when Phase 0 decides "linear".
* The ``geo=6, daily, no item_col`` cell-level split case.
* ``optimization.threshold_roi_type = "marginal"`` reaches the saturation-aware
  optimizer, the allocation and every output that names the setting.
* The unique-index guard fails fast before any phase runs.

The other full-pipeline runs of the test suite are the spec acceptance tests
(test_acceptance.py) and the hyperparameter-policy tests
(test_hparam_policy.py).

Environment constraints (do not "fix" these without checking):

* ``rf`` is the only FLAML learner that works here; ``lgbm`` and ``xgboost``
  raise inside FLAML's own code.
* ``n_jobs=1`` is required because joblib/loky cannot fork under the test
  runner (``sys.executable`` is None).
* Every orchestrator passes ``hparam_policy="per_fold"`` explicitly: these
  tests patch (``helpers.deterministic_fit``) or time-box the per-fold FLAML
  search, and the default policy is ``"global"``.

Each full run takes one to three minutes, so the BUILD target is ``large``
and sharded.  The pytest shard plugin assigns the collected test cases
round-robin, so the heavy classes are listed first (one test each) and the
cheap index-guard tests last: no shard runs more than two full pipelines.
"""

import contextlib
import glob
import io
import json
import os
import tempfile
import unittest
from unittest import mock
import warnings

from doubleml_pipeline import workflow
from doubleml_pipeline.evaluation import alpha_selection
from doubleml_pipeline.evaluation import saturation_evaluation
from doubleml_pipeline.evaluation import sensitivity
from doubleml_pipeline.models import flaml_dml
from doubleml_pipeline.preprocessing import scalers
from doubleml_pipeline.test import helpers
from doubleml_pipeline.utils import io as pipeline_io
from doubleml_pipeline.visualization import html_extraction
import numpy as np
import pandas as pd


DATE_BLOCK = alpha_selection.DATE_BLOCK_COL


def make_panel(n_geo: int = 6, n_periods: int = 30, seed: int = 0):
  """Deterministic geo x week panel with a concave response to spend.

  Sales follow `base + 2 * sqrt(spend) + 3 * X1 - 1.5 * X2 + noise`, so the
  true dose-response is saturating and the Phase 0 alpha search has a real
  signal to recover.

  Args:
    n_geo: Number of geos; each is assigned to one of two items.
    n_periods: Number of weekly periods starting at 2022-01-03.
    seed: Seed for the random number generator.

  Returns:
    A DataFrame with date, geo, item, spend, X1, X2, sales and population
    columns, holding `n_geo * n_periods` rows.
  """
  rng = np.random.default_rng(seed)
  rows = []
  dates = pd.date_range("2022-01-03", periods=n_periods, freq="W")
  for g in range(n_geo):
    base = rng.uniform(50, 150)
    for d in dates:
      spend = float(max(0.0, rng.gamma(2.0, 20.0)))
      x1 = float(rng.normal())
      x2 = float(rng.normal())
      sales = (
          base + 2.0 * np.sqrt(spend) + 3.0 * x1 - 1.5 * x2 + rng.normal(0, 2.0)
      )
      rows.append({
          "date": d,
          "geo": f"G{g}",
          "item": f"I{g % 2}",
          "spend": spend,
          "X1": x1,
          "X2": x2,
          "sales": sales,
          "population": 1000.0,
      })
  return pd.DataFrame(rows)


class FamilyNoneEndToEndTest(unittest.TestCase):
  """Backward compatibility of the ``family=None`` path, end to end.

  Runs the WHOLE pipeline (Phase 0 skip -> 1 -> 2 -> 3 -> 4) with no
  `saturation` config and asserts that none of the Saturation DML machinery
  leaks into the output: no `<d_col>_transformed` column and no
  `step0_saturation/` directory (the extension is additive; existing
  ``family=None`` behaviour is untouched).  Without a ``saturation_config``
  the cluster-key determination rule still selects the 2-way Cluster DML keys
  automatically and ``metadata.json`` must say which keys were adopted.

  This is the only runtime proof that adding Phase 0 left the legacy path
  intact, so please keep it green rather than deleting it.

  FLAML searches are wall-clock bounded and therefore non-deterministic, so
  the FLAML wrapper is patched with ``helpers.deterministic_fit``.  Everything
  else (DoubleML cross-fitting, cluster keys, CATE basis, consolidation,
  Phase 4) runs exactly as in production.
  """

  def _run(self, out_dir, **extra):
    """Runs the full pipeline on the spend panel; returns the input frame."""
    df = make_panel(n_geo=6, n_periods=30)
    scaler = scalers.CausalDataScaler(
        standardize_cols=["spend", "X1", "X2", "sales"],
        population_col="population",
    )
    orch = workflow.CausalWorkflowOrchestrator(
        y_col="sales",
        d_cols=["spend"],
        x_cols_list=[["X1", "X2"]],
        ml_models_y=["rf"],
        ml_models_t=["rf"],
        n_folds_list=[3],
        output_dir=out_dir,
        covariates_for_cate_list=[["X1"]],
        time_budget=1,
        n_jobs=1,
        # This test patches the per-fold FLAML search: keep the legacy
        # hyperparameter policy (the default is "global").
        hparam_policy="per_fold",
        date_col="date",
        geo_col="geo",
        item_col="item",
        run_sensitivity=False,
        generate_html=False,
        treatment_types={"spend": "spend"},
        treatment_spend_cols={"spend": "spend"},
        sales_col="sales",
        optimize=True,
        **extra,
    )
    with mock.patch.object(
        flaml_dml.FlamlRegressorDoubleML, "fit", helpers.deterministic_fit
    ), warnings.catch_warnings():
      warnings.simplefilter("ignore")
      orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=2)
    return df

  def test_family_none_runs(self):
    """No Phase 0 artifacts leak in, and the cluster keys are recorded."""
    with tempfile.TemporaryDirectory() as out_dir:
      df = self._run(out_dir)
      self.assertFalse(
          os.path.isdir(os.path.join(out_dir, "step0_saturation")),
          sorted(os.listdir(out_dir)),
      )
      out = pd.read_csv(helpers.find(out_dir, "consolidated_1a_full_df.csv"))
      print("\n[family=None] rows:", len(out))
      print("[family=None] has transformed col:",
            "spend_transformed" in out.columns)
      self.assertEqual(len(out), len(df))
      self.assertNotIn("spend_transformed", out.columns)
      self.assertIn("estimated_incremental_KPI_spend", out.columns)
      # Phase 4 took the simple optimizer (no saturation-aware columns) and
      # wrote its metrics.
      self.assertNotIn("optimized_spend_transformed", out.columns)
      self.assertTrue(
          os.path.exists(helpers.find(out_dir, "optimization_metrics.csv"))
      )
      summary = pd.read_csv(
          helpers.find(out_dir, "consolidated_3b_summary.csv")
      )
      self.assertGreater(len(summary), 0)

      # The cluster-key determination rule: 6 geos x 2 items x 30 weeks ->
      # monthly date blocks and geo beat item, and date/item/geo keep their
      # visualization role.
      with open(helpers.find(out_dir, "metadata.json"), encoding="utf-8") as fh:
        metadata = json.load(fh)
      self.assertIn("cluster_dml", metadata)
      cluster_dml = metadata["cluster_dml"]
      self.assertEqual(cluster_dml["keys"], ["cluster_date_block", "geo"])
      self.assertEqual(cluster_dml["n_way"], 2)
      self.assertEqual(cluster_dml["keys_used"], cluster_dml["keys"])
      self.assertEqual(cluster_dml["cluster_counts"]["geo"], 6)
      self.assertGreater(cluster_dml["cluster_counts"]["cluster_date_block"], 2)
      self.assertEqual(cluster_dml["not_adopted"], {"item": 2})
      self.assertEqual(
          cluster_dml["visualization_cols"],
          {
              "date_col": "date",
              "item_col": "item",
              "geo_col": "geo",
              "note": cluster_dml["visualization_cols"]["note"],
          },
      )
      self.assertIn(
          "whether or not saturation_config", cluster_dml["applies_to"]
      )


def _make_price_panel(n_geo: int = 6, n_periods: int = 30, seed: int = 0):
  """Geo x week panel whose treatment is a raw shelf price.

  Each geo sells one of two items (list price 100 / 200).  In about 40% of
  the weeks the item is discounted by 5-30%; units respond linearly to the
  gap `list price - price`, and `sales = price * units` is the revenue.

  Args:
    n_geo: Number of geos; each is assigned to one of two items.
    n_periods: Number of weekly periods starting at 2022-01-03.
    seed: Seed for the random number generator.

  Returns:
    A DataFrame with date, geo, item, price, units, X1, X2, sales and
    population columns.
  """
  rng = np.random.default_rng(seed)
  rows = []
  dates = pd.date_range("2022-01-03", periods=n_periods, freq="W")
  for g in range(n_geo):
    list_price = 100.0 if g % 2 == 0 else 200.0
    base = rng.uniform(50, 150)
    for d in dates:
      discount = rng.uniform(0.05, 0.3) if rng.uniform() < 0.4 else 0.0
      price = list_price * (1.0 - discount)
      x1 = float(rng.normal())
      x2 = float(rng.normal())
      units = max(
          1.0,
          base + 0.8 * (list_price - price) + 3.0 * x1 - 1.5 * x2
          + rng.normal(0, 2.0),
      )
      rows.append({
          "date": d,
          "geo": f"G{g}",
          "item": f"I{g % 2}",
          "price": price,
          "units": units,
          "X1": x1,
          "X2": x2,
          "sales": price * units,
          "population": 1000.0,
      })
  return pd.DataFrame(rows)


class PriceTreatmentEndToEndTest(unittest.TestCase):
  """A raw ``price`` treatment runs end to end as its gap from the benchmark.

  ``treatment_types={"price": "price"}`` without a benchmark: the column is a
  price (all values > 0), so the pipeline resolves the group maximum
  (``q_100``), renames the treatment to ``price_gap``, adds
  ``price_benchmark`` to ``x_cols`` and builds ``price_investment`` from
  ``sales_col``; Phases 1-4 (ROI output and the simple optimizer) then run on
  the gap.  ``family=None`` keeps the run cheap.
  """

  def test_price_runs_as_gap(self):
    """The gap, its benchmark covariate and its investment reach Phase 4."""
    with tempfile.TemporaryDirectory() as out_dir:
      df = _make_price_panel()
      scaler = scalers.CausalDataScaler(
          standardize_cols=["price", "X1", "X2", "sales"],
          population_col="population",
      )
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=["price"],
          x_cols_list=[["X1", "X2"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[3],
          output_dir=out_dir,
          covariates_for_cate_list=[["X1"]],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          item_col="item",
          run_sensitivity=False,
          generate_html=False,
          treatment_types={"price": "price"},
          sales_col="sales",
          optimize=True,
      )
      # The scaler lists Phases 1-3 are fitted with.
      phase1_lists = []
      prepare_run_inputs = workflow.runner.prepare_run_inputs

      def spy_prepare(df_fit, run_scaler, *args):
        phase1_lists.append(list(run_scaler.standardize_cols))
        return prepare_run_inputs(df_fit, run_scaler, *args)

      with mock.patch.object(
          flaml_dml.FlamlRegressorDoubleML, "fit", helpers.deterministic_fit
      ), mock.patch.object(
          workflow.runner, "prepare_run_inputs", side_effect=spy_prepare
      ), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=1)
      messages = [str(w.message) for w in caught]
      self.assertTrue(
          any("gives no benchmark" in m and "q_100" in m for m in messages),
          messages,
      )
      # The caller's frame and scaler are untouched: the gap and benchmark
      # columns joined the list of the run's own copy of the scaler.
      self.assertNotIn("price_gap", df.columns)
      self.assertEqual(scaler.standardize_cols, ["price", "X1", "X2", "sales"])
      self.assertEqual(
          phase1_lists,
          [["price", "X1", "X2", "sales", "price_gap", "price_benchmark"]],
      )
      # The run-time configuration.
      self.assertEqual(orch.d_cols, ["price_gap"])
      self.assertEqual(orch.x_cols_list, [["X1", "X2", "price_benchmark"]])
      self.assertEqual(
          orch.treatment_spend_cols, {"price_gap": "price_investment"}
      )
      # Per-row outputs on the gap.
      out = pd.read_csv(helpers.find(out_dir, "consolidated_1a_full_df.csv"))
      self.assertEqual(len(out), len(df))
      for col in (
          "price",
          "price_gap",
          "price_benchmark",
          "price_investment",
          "estimated_incremental_KPI_price_gap",
          "roi_amount_based_price_gap",
      ):
        self.assertIn(col, out.columns)
      self.assertTrue((out["price_gap"] >= 0).all())
      expected_bench = out.groupby(["item", "geo"])["price"].transform("max")
      np.testing.assert_allclose(out["price_benchmark"], expected_bench)
      np.testing.assert_allclose(
          out["price_investment"], out["units"] * out["price_gap"], rtol=1e-6
      )
      self.assertTrue(
          (out.loc[out["price_gap"] == 0, "roi_amount_based_price_gap"] == 0)
          .all()
      )
      # ROI output tree and the simple optimizer of the gap treatment.
      roi_dir = os.path.join(
          out_dir, "step4_consolidated_results", "roi_output", "price_gap"
      )
      self.assertTrue(os.path.isdir(roi_dir), sorted(os.listdir(out_dir)))
      self.assertTrue(
          os.path.exists(
              os.path.join(
                  roi_dir, "007_optimization", "optimization_metrics.csv"
              )
          )
      )
      self.assertTrue(
          os.path.exists(
              os.path.join(out_dir, "price_benchmark", "price_benchmark.csv")
          )
      )
      summary = pd.read_csv(
          helpers.find(out_dir, "consolidated_3b_summary.csv")
      )
      self.assertIn("price_gap", summary["Channel"].tolist())
      # metadata.json.
      with open(helpers.find(out_dir, "metadata.json"), encoding="utf-8") as fh:
        metadata = json.load(fh)
      self.assertEqual(metadata["treatment_cols"], ["price_gap"])
      self.assertEqual(metadata["treatment_types"], {"price_gap": "price"})
      self.assertEqual(
          metadata["treatment_spend_cols"], {"price_gap": "price_investment"}
      )
      self.assertEqual(
          metadata["x_cols_list"], [["X1", "X2", "price_benchmark"]]
      )
      record = metadata["price_benchmarks"]["price_gap"]
      self.assertEqual(record["source_column"], "price")
      self.assertEqual(record["benchmark"]["description"], "q_100")
      self.assertEqual(record["benchmark_resolution"], "auto")
      self.assertEqual(record["benchmark_column"], "price_benchmark")
      self.assertEqual(record["group_cols"], ["item", "geo"])
      self.assertEqual(record["n_rows_gap_negative"], 0)
      self.assertEqual(record["cost_source"], "auto")
      self.assertEqual(record["cost_column"], "price_investment")
      # HTML header: the benchmark next to the type, and the origin of the
      # investment next to the spend column.
      report_path = html_extraction.generate_html_report(out_dir)
      with open(report_path, encoding="utf-8") as fh:
        html = fh.read()
      self.assertIn(
          "<strong>Treatment Types:</strong> price_gap: price (benchmark:"
          " q_100, automatic)",
          html,
      )
      self.assertIn(
          "<strong>Treatment Spend Col(s):</strong> price_gap:"
          " price_investment (not specified; computed from the benchmark:"
          " sales / price * max(price_gap, 0))",
          html,
      )


# Per-treatment Phase 0 files (tanh is bounded: the Diag5 figure exists) plus
# the Diag6 record written at the start of Phase 1 and the run-level files.
# The grid construction and the seed-wise alpha distribution are panels of
# the alpha profile chart (no stand-alone files).
_STEP0_FILES = (
    pipeline_io.SUMMARY_JSON,
    pipeline_io.ALPHA_GRID_CSV,
    pipeline_io.RLOSS_CURVES_CSV,
    pipeline_io.ALPHA_SEED_DISTRIBUTION_CSV,
    pipeline_io.FOLD_ASSIGNMENTS_CSV,
    pipeline_io.DIAG3_IDENTIFICATION_CSV,
    pipeline_io.COVERAGE_CHECK_CSV,
    pipeline_io.DIAG6_T_REF_CONSISTENCY_CSV,
    pipeline_io.DIAG1_BASIS_APPROX_ERROR_PNG,
    pipeline_io.DIAG2_RLOSS_PROFILE_PNG,
    pipeline_io.DIAG4_F_TRANSFORM_QUANTILES_PNG,
    pipeline_io.DIAG5_SATURATION_AT_T_REF_PNG,
    pipeline_io.SPLIT_COVERAGE_PNG,
    pipeline_io.SUMMARY_CSV,
    pipeline_io.PHASE0_DIAGNOSTICS_JSON,
    pipeline_io.alpha_profile_png("spend"),
)


class LinearFallbackEndToEndTest(unittest.TestCase):
  """Phase 4 linear fallback end to end.

  Runs the whole pipeline with ``family: tanh`` and an absurdly conservative
  ``linear_test_k`` so that Phase 0 always decides "linear".  It then checks
  that:

  * the fallback warning is emitted and Phase 4 takes the existing (simple)
    optimization path, while the config value ``simple_optimization`` is NOT
    rewritten;
  * ``step0_saturation/`` holds the complete Phase 0 file set, and
    ``summary_alpha_selection.json`` records ``phase4_optimization``;
  * ``metadata.json`` and the HTML report carry the Phase 0 tab and the
    fallback notice;
  * the Phase 0 / Stage B log is the Phase 0 progress display: it gives the
    number of ML trainings, states the linear fallback explicitly, and
    nothing of the former Stage B logging remains;
  * the held-out ``D_sel`` rows are scored with the fitted CATE so the
    consolidated outputs cover every input row (``estimation_sample``), and
    ``metadata.json`` records the auto-selected Cluster DML keys.

  FLAML is patched with ``helpers.deterministic_fit`` so the test is fast
  and reproducible.
  """

  def test_linear_fallback_pipeline(self):
    """selected_family=None -> warning + simple optimization + outputs."""
    with tempfile.TemporaryDirectory() as out_dir:
      df = make_panel(n_geo=6, n_periods=30)
      scaler = scalers.CausalDataScaler(
          median_normalize_cols=["spend"],
          standardize_cols=["X1", "X2", "sales"],
          population_col="population",
      )
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=["spend"],
          x_cols_list=[["X1", "X2"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[3],
          output_dir=out_dir,
          covariates_for_cate_list=[["X1"]],
          time_budget=1,
          n_jobs=1,
          # This test patches the per-fold FLAML search: keep the per-fold
          # hyperparameter policy (the default is "global").
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          item_col="item",
          # The sensitivity outputs are checked
          # below (total scope keeps the run fast).
          run_sensitivity=True,
          sensitivity_scope=["total"],
          generate_html=True,
          treatment_types={"spend": "spend"},
          treatment_spend_cols={"spend": "spend"},
          sales_col="sales",
          optimize=True,
          saturation_config={
              "saturation": {"family": "tanh"},
              "alpha_selection": {
                  "n_seeds": 2,
                  "k_folds": 2,
                  # d_bar < -1e9 * se never holds -> decision "linear".
                  "linear_test_k": 1e9,
              },
          },
      )
      self.assertFalse(orch.simple_optimization)
      # The scatter matrix reports the font size of its legend; record it and
      # what the response curves are called with.
      real_scatter_matrix = workflow.plots.plot_cate_scatter_matrix
      cate_matrices = []

      def scatter_matrix_spy(*args, **kwargs):
        """Draws the scatter matrix and records what it returns.

        Args:
          *args: Passed on to `plot_cate_scatter_matrix`.
          **kwargs: Passed on to `plot_cate_scatter_matrix`.

        Returns:
          What `plot_cate_scatter_matrix` returns.
        """
        cate_matrices.append(real_scatter_matrix(*args, **kwargs))
        return cate_matrices[-1]

      log_buffer = io.StringIO()
      with mock.patch.object(
          flaml_dml.FlamlRegressorDoubleML, "fit", helpers.deterministic_fit
      ), mock.patch.object(
          workflow.plots, "plot_cate_scatter_matrix", scatter_matrix_spy
      ), mock.patch.object(
          workflow.plots,
          "plot_cate_response_curves",
          wraps=workflow.plots.plot_cate_response_curves,
      ) as response_curves_spy, warnings.catch_warnings(
          record=True
      ) as caught, contextlib.redirect_stdout(log_buffer):
        warnings.simplefilter("always")
        orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=1)
      log = log_buffer.getvalue()
      print(log)  # keep the pipeline log visible in the test output

      # Warning + the config value is not rewritten.
      messages = [str(w.message) for w in caught]
      self.assertTrue(
          any(
              "saturation was not identified; falling back to linear"
              " optimization" in m
              for m in messages
          ),
          messages[:20],
      )
      self.assertFalse(orch.simple_optimization)

      # The ML-training count line of the progress display
      # (1 treatment x 2 nuisance models x 2 seeds x 2 folds = 8).
      self.assertIn(
          "Stage B: Number of ML trainings = 1 x 2 nuisance models x 2 x 2"
          " = 8", log,
      )
      # The linear fallback is stated explicitly.
      self.assertIn("FALLBACK TO LINEAR DML", log)
      # The former Stage B logging and the internal markers are gone.
      for banned in ("Stage B schedules", "one unit = one ML training",
                     "Alpha is estimated on the normalized treatment",
                     "[Phase 0 / Stage B]", "[v4-"):
        self.assertNotIn(banned, log)
      # The divisor c of T/c is kept in the JSON / HTML (not in the display)
      # and is checked next to alpha_hat below.
      # The Cluster DML keys and the rejected candidate are named.
      self.assertIn(
          "Cluster DML keys (determination rule): 2-way:"
          " cluster_date_block (7 clusters), geo (6 clusters); not adopted:"
          " item (2 clusters)",
          log,
      )
      # The D_sel rows are scored and the consolidated frame covers
      # every input row.
      self.assertIn("scored with the fitted CATE", log)
      self.assertIn(f"Consolidated frame covers all {len(df)} rows:", log)

      # Phase 0 file set with the diag / summary / others prefixes.
      step0 = os.path.join(out_dir, "step0_saturation")
      self.assertTrue(os.path.isdir(step0), sorted(os.listdir(out_dir)))
      written = sorted(os.listdir(step0))
      print("\n[e2e] step0_saturation/:", written)
      for name in _STEP0_FILES:
        self.assertIn(name, written)
      for name in written:
        self.assertTrue(
            name.startswith(("summary_", "others_", "diag")), name
        )
      # The former alpha_profile_<treatment>.csv is merged into
      # summary_alpha_grid.csv (mean_r_loss / in_1se_set columns).
      self.assertNotIn("alpha_profile_spend.csv", written)
      grid = pd.read_csv(os.path.join(step0, pipeline_io.ALPHA_GRID_CSV))
      for column in ("alpha", "mean_r_loss", "se_alpha", "in_1se_set"):
        self.assertIn(column, grid.columns)
      # Diag6 is skipped (recorded, not run) under the linear
      # fallback: no treatment replacement, hence no unit check.
      diag6 = pd.read_csv(
          os.path.join(step0, pipeline_io.DIAG6_T_REF_CONSISTENCY_CSV)
      )
      self.assertEqual(list(diag6.columns),
                       list(saturation_evaluation.DIAG6_COLUMNS))
      self.assertEqual(diag6.loc[0, "treatment"], "spend")
      self.assertEqual(diag6.loc[0, "status"], "skipped")

      with open(os.path.join(step0, saturation_evaluation.SUMMARY_JSON)) as fh:
        summary = json.load(fh)
      for key in saturation_evaluation.SUMMARY_KEYS:
        self.assertIn(key, summary)
      self.assertEqual(summary["diag6_status"], "skipped")
      self.assertEqual(summary["family"], "tanh")
      self.assertIsNone(summary["selected_family"])
      self.assertEqual(summary["decision"], "linear")
      self.assertEqual(summary["linear_test_k"], 1e9)
      self.assertEqual(summary["phase4_optimization"], "linear_fallback")
      # A linear decision carries its
      # reason, and the Phase 4 fallback record repeats it.
      self.assertIn(
          summary["decision_reason"], ("1se_fail", "grid_edge_upper")
      )
      self.assertIn(summary["grid_edge_hit"], ("none", "upper", "lower"))
      if summary["decision_reason"] == "grid_edge_upper":
        self.assertEqual(summary["grid_edge_hit"], "upper")
      self.assertGreater(summary["T_ref"], 0.0)
      self.assertGreaterEqual(summary["T_max"], summary["T_ref"])
      self.assertEqual(
          summary["phase4_fallback_decision_reason"], summary["decision_reason"]
      )
      # The divisor of T/c is recorded next to alpha_hat.
      self.assertEqual(summary["normalization"], "median_normalize")
      self.assertTrue(
          summary["divisor_formula"].startswith(
              "c = median(spend | spend != 0) = "
          ),
          summary["divisor_formula"],
      )
      self.assertGreater(summary["divisor_constant"], 0.0)
      self.assertIn("T/c = spend / ", summary["divisor_description"])

      # Phase 1-3 ran on the raw (linear) treatment: no *_transformed columns
      # from the saturation optimizer.
      consolidated = pd.read_csv(
          helpers.find(out_dir, "consolidated_1a_full_df.csv")
      )
      self.assertNotIn("optimized_spend_transformed", consolidated.columns)

      # The consolidated frame covers EVERY input row.  The D_inf
      # rows were fitted, the D_sel rows were scored with the fitted CATE, and
      # the split sizes match Phase 0's own record.
      self.assertEqual(len(consolidated), len(df))
      self.assertIn("estimation_sample", consolidated.columns)
      sample_counts = consolidated["estimation_sample"].value_counts()
      self.assertEqual(int(sample_counts["D_inf"]), int(summary["n_inf"]))
      self.assertEqual(int(sample_counts["D_sel"]), int(summary["n_sel"]))
      self.assertEqual(int(summary["n_inf"]) + int(summary["n_sel"]), len(df))
      kpi_col = "estimated_incremental_KPI_spend"
      self.assertIn(kpi_col, consolidated.columns)
      scored = consolidated[consolidated["estimation_sample"] == "D_sel"]
      self.assertTrue(np.isfinite(scored[kpi_col]).all())
      # The 1c metrics of the fitted model carry the split sizes as well.
      metrics_files = glob.glob(
          os.path.join(out_dir, "**", "1c_metrics_*.csv"), recursive=True
      )
      self.assertTrue(metrics_files, sorted(os.listdir(out_dir)))
      metrics_1c = pd.read_csv(metrics_files[0])
      self.assertEqual(
          int(metrics_1c["number_of_fitted_rows"].iloc[0]),
          int(summary["n_inf"]),
      )
      self.assertEqual(
          int(metrics_1c["number_of_scored_rows"].iloc[0]),
          int(summary["n_sel"]),
      )

      # Metadata + HTML.
      with open(helpers.find(out_dir, "metadata.json")) as fh:
        metadata = json.load(fh)
      self.assertIn("saturation_phase0", metadata)
      self.assertIn("phase4_optimization", metadata)
      phase0_meta = metadata["saturation_phase0"]["spend"]
      self.assertEqual(
          phase0_meta["decision_reason"], summary["decision_reason"]
      )
      self.assertAlmostEqual(phase0_meta["T_ref"], summary["T_ref"])
      # The auto-selected Cluster DML keys are recorded.  On this
      # panel the date blocks (7) and the geos (6) beat the items (2).
      cluster_dml = metadata["cluster_dml"]
      self.assertEqual(cluster_dml["keys"], ["cluster_date_block", "geo"])
      self.assertEqual(cluster_dml["n_way"], 2)
      self.assertEqual(cluster_dml["keys_used"], cluster_dml["keys"])
      self.assertEqual(cluster_dml["not_adopted"], {"item": 2})
      self.assertEqual(
          cluster_dml["visualization_cols"]["geo_col"], "geo"
      )
      html_files = glob.glob(os.path.join(out_dir, "*.html"))
      self.assertTrue(html_files, sorted(os.listdir(out_dir)))
      with open(html_files[0], encoding="utf-8") as fh:
        html = fh.read()
      self.assertIn("000_saturation", html)
      self.assertNotIn("000_phase0", html)
      self.assertIn("linear_fallback", html)
      self.assertIn("falling back to linear optimization", html)
      self.assertIn("Cluster DML Keys", html)
      self.assertIn("Meaning of T/c", html)
      # Header: the user's selection (not set; derived False here) and the
      # final decision (True: the simple optimizer ran through the linear
      # fallback); the family the user configured; and the Phase 0 outcome
      # (the 1-SE test kept the treatment linear).
      self.assertIn(
          "<strong>Simple Optimization:</strong> user selection: not set"
          " (default False: a saturation family is configured) | final"
          " decision: True (linear fallback: Phase 0 selected linear for"
          " spend)",
          html,
      )
      self.assertIn("<strong>Selected family:</strong> tanh <br>", html)
      self.assertIn("<strong>Decision:</strong> linear <br>", html)
      self.assertIsNone(metadata["simple_optimization_requested"])
      self.assertFalse(metadata["simple_optimization_derived"])
      # The four CATE settings share one row, right above `Selected family`.
      self.assertIn(
          "<strong>CATE Structure:</strong> auto_additive,"
          " <strong>CATE DF:</strong> 3.0, <strong>CATE Degree:</strong> 2.0,"
          " <strong>CATE Intercept:</strong> 0.0 <br>",
          html,
      )
      self.assertLess(
          html.index("<strong>CATE Intercept:</strong>"),
          html.index("<strong>Selected family:</strong>"),
      )
      self.assertLess(
          html.index("<strong>Decision:</strong>"),
          html.index("<strong>Simple Optimization:</strong>"),
      )
      # 007_optimization (spend): the simple optimizer's chart, the outcome
      # chart (observed vs projected sales, shared with the saturation-aware
      # optimizer), the three before / after charts and the yearly matrix are
      # wired into the tab, in that order.
      self.assertIn("img_007_spend_vs_est", html)
      self.assertIn("img_007_outcome", html)
      self.assertIn("img_007_before_after", html)
      self.assertIn("img_007_incremental_before_after", html)
      self.assertIn("img_007_roi_before_after", html)
      self.assertIn("yearly_matrix_007_main", html)
      self.assertIn("renderYearlyMatrix", html)
      self.assertLess(
          html.index('id="img_007_spend_vs_est"'),
          html.index('id="img_007_outcome"'),
      )
      self.assertLess(
          html.index('id="img_007_outcome"'),
          html.index('id="img_007_before_after"'),
      )
      self.assertLess(
          html.index('id="img_007_before_after"'),
          html.index('id="img_007_incremental_before_after"'),
      )
      self.assertLess(
          html.index('id="img_007_incremental_before_after"'),
          html.index('id="img_007_roi_before_after"'),
      )
      self.assertLess(
          html.index('id="img_007_roi_before_after"'),
          html.index('id="yearly_matrix_007_main"'),
      )
      self.assertIn("_timeseries_incremental_effect_before_after.png", html)
      self.assertIn("_timeseries_roi_before_after.png", html)
      # 004_cate: the response-curve chart sits under the scatter matrix (one
      # treatment: the two tiles are not put in a row), and its legend takes
      # the font size of the scatter matrix's legend.
      self.assertIn("cate_response_curves.png", html)
      self.assertIn('<div class="cate-tiles">', html)
      self.assertEqual(len(cate_matrices), 1)
      response_curves_spy.assert_called_once()
      self.assertEqual(
          response_curves_spy.call_args.kwargs["legend_fontsize"],
          cate_matrices[0]["legend_fontsize"],
      )

      # Phase 4 (simple optimizer, spend): before / after charts, yearly
      # summary and the CATE response curves exist on disk.
      opt_dir = os.path.join(
          out_dir, "step4_consolidated_results", "graph", "007_optimization"
      )
      opt_files = sorted(os.listdir(opt_dir))
      self.assertIn("total_timeseries_spend_vs_est.png", opt_files)
      # The outcome chart is written by the simple optimizer as well.
      self.assertIn("total_sales.png", opt_files)
      for prefix in ("total", "geo_G0", "item_I0"):
        self.assertIn(f"{prefix}_timeseries_spend_before_after.png", opt_files)
        self.assertIn(
            f"{prefix}_timeseries_incremental_effect_before_after.png",
            opt_files,
        )
        self.assertIn(f"{prefix}_timeseries_roi_before_after.png", opt_files)
      self.assertIn("optimization_yearly_summary.csv", opt_files)
      yearly = pd.read_csv(
          os.path.join(opt_dir, "optimization_yearly_summary.csv")
      )
      self.assertEqual(
          list(yearly.columns),
          list(workflow.optimization.YEARLY_SUMMARY_COLUMNS),
      )
      total_rows = yearly[yearly["dimension"] == "total"]
      self.assertEqual(list(total_rows["year"]), ["2022", "Total"])
      self.assertEqual(
          set(yearly["dimension"]), {"total", "geo", "item"}
      )
      self.assertEqual(
          set(yearly.loc[yearly["dimension"] == "geo", "level"]),
          set(df["geo"].unique()),
      )
      total_all = total_rows[total_rows["year"] == "Total"].iloc[0]
      self.assertAlmostEqual(total_all["spend_before"], df["spend"].sum())
      self.assertAlmostEqual(
          total_all["incremental_kpi_before"], consolidated[kpi_col].sum()
      )
      self.assertLessEqual(total_all["spend_after"], total_all["spend_before"])
      cate_dir = os.path.join(
          out_dir, "step4_consolidated_results", "graph", "004_cate"
      )
      self.assertIn("cate_scatter_matrix.png", os.listdir(cate_dir))
      self.assertIn("cate_response_curves.png", os.listdir(cate_dir))

      # sensitivity_metrics.csv on the
      # selected_family=None path -- D = T, the Phase 0 values are still
      # reported from summary_alpha_selection.json, and the RV / f_q / n_obs
      # follow the closed form on the fitted (D_inf) rows.
      sens = pd.read_csv(helpers.find(out_dir, "sensitivity_metrics.csv"))
      for column in (
          "theta", "se", "robustness_value", "n_obs", "f_q", "sigma2", "nu2",
          "scale", "benchmark_cf_d", "benchmark_cf_y", "treatment", "scope",
          "group", "benchmark_covariate", "treatment_variable",
          "selected_family", "alpha_hat", "half_saturation_T", "T_ref",
      ):
        self.assertIn(column, sens.columns)
      total = sens[sens["scope"] == "total"].iloc[0]
      self.assertEqual(total["treatment_variable"], "T")
      self.assertTrue(pd.isna(total["selected_family"]))
      self.assertAlmostEqual(total["alpha_hat"], summary["alpha_hat"])
      self.assertAlmostEqual(total["T_ref"], summary["T_ref"])
      self.assertEqual(int(total["n_obs"]), int(summary["n_inf"]))
      self.assertGreater(total["sigma2"], 0.0)
      self.assertGreater(total["nu2"], 0.0)
      # scale = sqrt(sigma2 nu2) (never se sqrt(n)); the RV is
      # the closed form of (theta, se, scale) and lies on the zero contour.
      self.assertAlmostEqual(
          total["scale"], np.sqrt(total["sigma2"] * total["nu2"])
      )
      for _, row in sens.iterrows():
        expected_rv, expected_f_q = sensitivity.robustness_value(
            float(row["theta"]), float(row["se"]), float(row["scale"])
        )
        self.assertAlmostEqual(row["robustness_value"], expected_rv)
        self.assertAlmostEqual(row["f_q"], expected_f_q)
        if expected_rv > 0:
          contour = (
              abs(float(row["theta"]))
              - float(sensitivity.bias_bound(
                  expected_rv, expected_rv, float(row["scale"])
              ))
              - sensitivity.T_STAR_ALPHA * float(row["se"])
          )
          self.assertAlmostEqual(contour, 0.0, delta=1e-8)
      self.assertIn(total["benchmark_covariate"], ("X1", "X2"))
      self.assertTrue(
          os.path.exists(
              helpers.find(out_dir, "spend_total_sensitivity_contour.png")
          )
      )
      # HTML: the sensitivity note hook exists; with selected_family=None the
      # per-treatment map carries null, so the line stays hidden.
      self.assertIn('id="sens_note_006"', html)
      self.assertIn('const sensSelectedFamily = {"spend": null};', html)


def _make_percentage_panel(n_geo=5, n_periods=26, seed=0, cost="coupon"):
  """Builds a geo/week panel whose treatment is a discount *rate*.

  `discount` lives in [0, 0.4] so it passes the `percentage` validation, and
  `discount_amount` is the monetary cost of that rate. Sales respond concavely
  to the rate, giving Phase 0 a real signal.  Every seventh week of a geo has
  no discount.

  Args:
    n_geo: Number of geos; each is assigned to one of two items.
    n_periods: Number of weekly periods starting at 2022-01-03.
    seed: Seed for the random number generator.
    cost: `"coupon"`: `discount_amount = discount * sales` (not a discount on
      all sales); `"all_sales"`: `discount_amount = sales * d / (1 - d)`, the
      money a discount at the rate `d` on all sales gives away.

  Returns:
    A DataFrame with date, geo, item, discount, discount_amount, X1, X2, sales
    and population columns.
  """
  rng = np.random.default_rng(seed)
  rows = []
  dates = pd.date_range("2022-01-03", periods=n_periods, freq="W")
  for g in range(n_geo):
    base = rng.uniform(50, 150)
    for week, d in enumerate(dates):
      discount = float(rng.uniform(0.01, 0.4))
      if week % 7 == 3:
        discount = 0.0
      x1 = float(rng.normal())
      x2 = float(rng.normal())
      sales = (
          base
          + 40.0 * np.sqrt(discount)
          + 3.0 * x1
          - 1.5 * x2
          + rng.normal(0, 2.0)
      )
      if cost == "all_sales":
        amount = sales * discount / (1.0 - discount)
      else:
        amount = discount * sales
      rows.append({
          "date": d,
          "geo": f"G{g}",
          "item": f"I{g % 2}",
          "discount": discount,
          # Monetary cost of the promotion for this row.
          "discount_amount": amount,
          "X1": x1,
          "X2": x2,
          "sales": sales,
          "population": 1000.0,
      })
  return pd.DataFrame(rows)


class NonSpendSaturationOptimizerTest(unittest.TestCase):
  """`treatment_types != "spend"` runs the saturation-aware optimizer too.

  The optimizer counts money.  For ``"percentage"``, ``"impressions"`` and
  ``"price"`` a cost function turns the treatment into its cost
  (``optimization.COST_FUNCTIONS``; the orchestrator selects it from the
  treatment type and the cost column), and a row without treatment keeps
  none.  No treatment type forces the simple optimizer.
  """

  def _make_orchestrator(self, out_dir, **overrides):
    """A percentage-treatment orchestrator with a saturation family."""
    kwargs = dict(
        y_col="sales",
        d_cols=["discount"],
        x_cols_list=[["X1", "X2"]],
        ml_models_y=["rf"],
        ml_models_t=["rf"],
        n_folds_list=[3],
        output_dir=out_dir,
        covariates_for_cate_list=[["X1"]],
        time_budget=1,
        n_jobs=1,
        # This test patches the per-fold FLAML search: keep the legacy
        # hyperparameter policy (the default is "global").
        hparam_policy="per_fold",
        date_col="date",
        geo_col="geo",
        item_col="item",
        run_sensitivity=False,
        generate_html=False,
        treatment_types={"discount": "percentage"},
        treatment_spend_cols={"discount": "discount_amount"},
        sales_col="sales",
        optimize=True,
        saturation_config={
            "saturation": {
                "family": "power",
                "grid": {
                    "min": 0.2,
                    "max": 0.8,
                    "num": 5,
                    "scale": "linear",
                },
                "basis_dim_T": 4,
            },
            "alpha_selection": {
                "n_seeds": 1,
                "k_folds": 2,
                "refine": "none",
                # As in SaturationEndToEndTest: the tiny T-basis makes Diag1
                # fire, so this fallback keeps the family (alpha = 0.5) and
                # Phase 4 always runs the saturation-aware optimizer.
                "fallback_half_saturation_T": 0.5,
            },
        },
    )
    kwargs.update(overrides)
    return workflow.CausalWorkflowOrchestrator(**kwargs)

  def _run(self, orch, df):
    """Runs the pipeline; returns the frame, the total metrics, the metadata."""
    scaler = scalers.CausalDataScaler(
        median_normalize_cols=["discount"],
        standardize_cols=["X1", "X2", "sales"],
        population_col="population",
    )
    with warnings.catch_warnings():
      warnings.simplefilter("ignore")
      orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=1)
    out_dir = orch.output_dir
    with open(helpers.find(out_dir, "summary_alpha_selection.json")) as fh:
      summary = json.load(fh)
    # The saturation family was kept (through the fallback), so Phase 4 ran
    # the saturation-aware optimizer.
    self.assertEqual(summary["selected_family"], "power")
    metrics = pd.read_csv(helpers.find(out_dir, "optimization_metrics.csv"))
    out = pd.read_csv(helpers.find(out_dir, "consolidated_1a_full_df.csv"))
    with open(os.path.join(out_dir, "metadata.json")) as fh:
      metadata = json.load(fh)
    total = metrics[
        (metrics["target_geo"] == "all") & (metrics["target_item"] == "all")
    ].iloc[0]
    return out, total, metadata

  def test_non_spend_keeps_the_saturation_optimizer(self):
    """A non-spend treatment does not force simple_optimization=True."""
    with tempfile.TemporaryDirectory() as out_dir:
      # Derived from the saturation family: False, without a warning.
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        orch = self._make_orchestrator(out_dir)
      self.assertFalse(orch.simple_optimization)
      self.assertFalse(
          [w for w in caught if "simple_optimization" in str(w.message)],
          [str(w.message) for w in caught],
      )
      # A discount is judged by the return of its last unit and has no budget
      # to move between rows: roi_target / marginal unless the caller says
      # otherwise.
      self.assertEqual(orch.budget_mode, "roi_target")
      self.assertEqual(orch.threshold_roi_type, "marginal")
      self.assertFalse(orch.budget_mode_given)
      self.assertFalse(orch.threshold_roi_type_given)
      self.assertEqual(orch.opt_threshold_roi, workflow.DEFAULT_THRESHOLD_ROI)
      # Explicit True is accepted, with the warning that Phase 0 still runs.
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        orch_true = self._make_orchestrator(out_dir, simple_optimization=True)
      self.assertTrue(orch_true.simple_optimization)
      self.assertTrue(
          any(
              "simple_optimization=True was passed explicitly" in str(w.message)
              for w in caught
          ),
          [str(w.message) for w in caught],
      )
      # Without a saturation family the simple optimizer is the only one.
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        orch_linear = self._make_orchestrator(out_dir, saturation_config=None)
      self.assertTrue(orch_linear.simple_optimization)
      self.assertFalse(
          [w for w in caught if "simple_optimization" in str(w.message)]
      )

  def test_coupon_cost_uses_the_unit_cost_of_every_row(self):
    """A cost column that is not a discount on all sales: `fixed_unit_cost`."""
    with tempfile.TemporaryDirectory() as out_dir:
      df = _make_percentage_panel()
      orch = self._make_orchestrator(out_dir)
      out, total, metadata = self._run(orch, df)

    self.assertEqual(total["treatment_type"], "percentage")
    self.assertEqual(total["cost_function"], "fixed_unit_cost")
    self.assertEqual(total["cost_column"], "discount_amount")
    # The check of the cost column against sales * d / (1 - d): every row
    # with a discount fails it, only the rows without a discount (and without
    # a cost) match.
    n_zero = int((df["discount"] == 0).sum())
    self.assertGreater(n_zero, 0)
    self.assertEqual(int(total["n_rows_cost_formula_checked"]), len(df))
    self.assertEqual(int(total["n_rows_cost_formula_match"]), n_zero)
    # The defaults of a percentage treatment and of the threshold.
    self.assertEqual(total["budget_mode"], "roi_target")
    self.assertEqual(total["threshold_roi_type"], "marginal")
    self.assertEqual(total["threshold_roi"], 1.0)
    self.assertEqual(total["threshold_roi_source"], "default")
    self.assertTrue(pd.isna(total["gross_margin"]))
    self.assertAlmostEqual(total["implied_gross_margin"], 0.5)
    self.assertTrue(pd.isna(total["budget"]))
    # A row without a discount stays without; the others cost their unit
    # cost times the optimized discount.
    out = out.sort_values(["geo", "date"]).reset_index(drop=True)
    df = df.sort_values(["geo", "date"]).reset_index(drop=True)
    np.testing.assert_allclose(out["discount"], df["discount"])
    zero = (df["discount"] == 0).to_numpy()
    self.assertEqual(int(total["n_rows_fixed_zero_treatment"]), n_zero)
    self.assertEqual(int(total["n_units"]), len(df) - n_zero)
    np.testing.assert_array_equal(out["optimized_discount"][zero], 0.0)
    unit_cost = (df["discount_amount"] / df["discount"])[~zero]
    np.testing.assert_allclose(
        out["optimized_discount_spend"][~zero],
        unit_cost * out["optimized_discount"][~zero],
    )
    cell_max = df.groupby(["geo", "item"])["discount"].transform("max")
    self.assertTrue((out["optimized_discount"] <= cell_max + 1e-12).all())
    self.assertNotIn("incremental_gross_profit_discount", out.columns)
    # metadata.json: the simple optimizer was not used, the two settings are
    # the defaults of the treatment type, the threshold is recorded per
    # treatment, and Phase 4 records the cost function and why.
    self.assertFalse(metadata["simple_optimization"])
    self.assertNotIn("simple_optimization_forced", metadata)
    self.assertFalse(metadata["budget_mode_given"])
    self.assertFalse(metadata["threshold_roi_type_given"])
    self.assertEqual(metadata["opt_threshold_roi_source"], "default")
    self.assertEqual(
        metadata["opt_threshold_roi_by_treatment"], {"discount": 1.0}
    )
    self.assertIsNone(metadata["opt_gross_margin"])
    phase4 = metadata["phase4_optimization"]["discount"]
    self.assertEqual(phase4["phase4_optimization"], "saturation")
    self.assertEqual(phase4["treatment_type"], "percentage")
    self.assertEqual(phase4["cost_function"], "fixed_unit_cost")
    self.assertIn("sales_col * d / (1 - d)", phase4["cost_function_reason"])

  def test_discount_on_all_sales_uses_the_sales_coupled_cost(self):
    """`cost = sales * d / (1 - d)` on every row, with a gross margin."""
    with tempfile.TemporaryDirectory() as out_dir:
      df = _make_percentage_panel(cost="all_sales")
      orch = self._make_orchestrator(
          out_dir, opt_gross_margin=0.4, generate_html=True
      )
      # r = (1 - m) / m for a discount; a margin makes the threshold bound
      # the marginal ROI.
      self.assertAlmostEqual(orch.opt_threshold_roi, 1.5)
      self.assertEqual(orch.threshold_roi_type, "marginal")
      out, total, metadata = self._run(orch, df)
      html_files = glob.glob(os.path.join(out_dir, "*.html"))
      self.assertTrue(html_files, sorted(os.listdir(out_dir)))
      with open(html_files[0]) as fh:
        html = fh.read()

    self.assertEqual(total["cost_function"], "sales_coupled")
    self.assertEqual(int(total["n_rows_cost_formula_checked"]), len(df))
    self.assertEqual(int(total["n_rows_cost_formula_match"]), len(df))
    self.assertAlmostEqual(total["threshold_roi"], 1.5)
    self.assertEqual(total["threshold_roi_source"], "opt_gross_margin")
    self.assertEqual(total["threshold_roi_formula"], "(1 - m) / m")
    self.assertAlmostEqual(total["gross_margin"], 0.4)
    self.assertTrue(pd.isna(total["implied_gross_margin"]))
    out = out.sort_values(["geo", "date"]).reset_index(drop=True)
    df = df.sort_values(["geo", "date"]).reset_index(drop=True)
    zero = (df["discount"] == 0).to_numpy()
    np.testing.assert_array_equal(out["optimized_discount"][zero], 0.0)
    # The cost of the optimized discount is charged on the optimized sales.
    d_opt = out["optimized_discount"]
    np.testing.assert_allclose(
        out["optimized_discount_spend"][~zero],
        (out["optimized_sales"] * d_opt / (1.0 - d_opt))[~zero],
        rtol=1e-6,
    )
    # Gross profit of a discount: m KPI - (1 - m) cost, before and after.
    np.testing.assert_allclose(
        out["incremental_gross_profit_discount"],
        0.4 * out["estimated_incremental_KPI_discount"]
        - 0.6 * out["discount_amount"],
    )
    np.testing.assert_allclose(
        out["optimized_incremental_gross_profit_discount"],
        0.4 * out["optimized_incremental_KPI_discount"]
        - 0.6 * out["optimized_discount_spend"],
    )
    self.assertAlmostEqual(
        total["optimized_incremental_gross_profit_discount"],
        out["optimized_incremental_gross_profit_discount"].sum(),
        places=5,
    )
    # "marginal" with the break-even threshold maximizes the gross profit of
    # every allocation unit, and the actual plan is one of the candidates.
    self.assertGreaterEqual(
        out["optimized_incremental_gross_profit_discount"].sum(),
        out["incremental_gross_profit_discount"].sum() - 1e-6,
    )
    self.assertEqual(metadata["opt_gross_margin"], 0.4)
    self.assertAlmostEqual(metadata["opt_threshold_roi"], 1.5)
    self.assertAlmostEqual(
        metadata["opt_threshold_roi_by_treatment"]["discount"], 1.5
    )
    self.assertEqual(metadata["opt_threshold_roi_source"], "opt_gross_margin")
    self.assertEqual(metadata["opt_threshold_roi_formula"], "(1 - m) / m")
    phase4 = metadata["phase4_optimization"]["discount"]
    self.assertEqual(phase4["cost_function"], "sales_coupled")
    # The report: the treatment chart and the gross-profit chart of the tab,
    # and the data behind the gross-profit rows of the yearly matrix.
    self.assertIn('id="img_discount_007_treatment"', html)
    self.assertIn('id="img_discount_007_profit_before_after"', html)
    self.assertIn("sales_coupled", html)
    self.assertIn('"treatment_aggregation": "sales_weighted_mean"', html)


class SaturationEndToEndTest(unittest.TestCase):
  """End-to-end guard for the Saturation DML path (`family` set).

  Runs the WHOLE pipeline with a `saturation` block and asserts that Phase 0
  (Stage A split + Stage B alpha selection) and the Phase 4 saturation-aware
  optimizer both execute and emit their artifacts.

  Note on what is NOT asserted: the consolidated CSV deliberately carries RAW
  treatment units (`df_1a_consolidated = df_est.copy()`), so
  `<d_col>_transformed` is absent by design and lives only in the
  per-repetition `df_1a` frames. Assert on the `optimized_*` block instead.

  The Phase 0 search space is kept deliberately small (basis_dim_T=4, 1 seed,
  2 folds => 2 x 1 x 2 = 4 nuisance fits with the fixed RidgeCV small-sample
  learners) so the test stays well inside the timeout; the saturation path is
  pinned through `alpha_selection.fallback_half_saturation_T` (see the config
  comment) so that the Phase 4 saturation optimizer always runs.
  """

  def test_saturation_runs(self):
    """Runs the pipeline with a saturation block and checks its artifacts."""
    with tempfile.TemporaryDirectory() as out_dir:
      df = make_panel(n_geo=5, n_periods=26)
      # Treatment normalization bridge: a saturated treatment must use a
      # DIVISIVE normalization. `standardize` shifts, so T = 0 would no longer
      # be 0 and f(0) = 0 would no longer mean "no treatment"; the pipeline
      # rejects that combination outright.  Covariates and the outcome are
      # unconstrained.
      scaler = scalers.CausalDataScaler(
          median_normalize_cols=["spend"],
          standardize_cols=["X1", "X2", "sales"],
          population_col="population",
      )
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=["spend"],
          x_cols_list=[["X1", "X2"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[3],
          output_dir=out_dir,
          covariates_for_cate_list=[["X1"]],
          time_budget=1,
          n_jobs=1,
          # This test patches the per-fold FLAML search: keep the previous
          # hyperparameter policy (the default is "global").
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          item_col="item",
          run_sensitivity=False,
          generate_html=False,
          treatment_types={"spend": "spend"},
          treatment_spend_cols={"spend": "spend"},
          sales_col="sales",
          optimize=True,
          # simple_optimization is omitted on purpose: it is derived as False
          # because a saturation family is set.
          saturation_config={
              "saturation": {
                  "family": "power",
                  "grid": {
                      "min": 0.2,
                      "max": 0.8,
                      "num": 5,
                      "scale": "linear",
                  },
                  "basis_dim_T": 4,
              },
              "alpha_selection": {
                  "n_seeds": 1,
                  "k_folds": 2,
                  "refine": "none",
                  # This guard exercises the saturation-aware Phase 4 path,
                  # not the power of the 1-SE test: with 26 D_sel rows, one
                  # seed and two folds the honest (out-of-fold) 1-SE decision
                  # sits on a knife edge.  The deliberately tiny T-basis
                  # (J = 4) makes Diag1 fire deterministically (eps(J) ~ 0.15
                  # >= basis_tol), so the fixed fallback below keeps the
                  # family with alpha = 0.5 (the sqrt truth; for `power` the
                  # value is alpha itself) and Phase 4 always runs the
                  # saturation optimizer.
                  "fallback_half_saturation_T": 0.5,
              },
          },
      )
      self.assertFalse(orch.simple_optimization)
      orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=1)

      path = None
      for root, _, files in os.walk(out_dir):
        for f in files:
          if f == "consolidated_1a_full_df.csv":
            path = os.path.join(root, f)
      self.assertIsNotNone(path, os.listdir(out_dir))
      out = pd.read_csv(path)
      print("\n[saturation] rows:", len(out))
      print("[saturation] cols:", list(out.columns))
      print("[saturation] tree:", sorted(os.listdir(out_dir)))
      # Consolidated CSV is intentionally in RAW treatment units, so the
      # evidence that the saturation path ran is the optimized_* block
      # produced by optimization.optimize_saturation.
      for col in (
          "optimized_spend",
          "optimized_spend_transformed",
          "optimized_incremental_KPI_spend",
          "optimized_roi_spend",
      ):
        self.assertIn(col, out.columns)
      # Raw treatment must be restored (not the power-transformed values).
      self.assertGreater(out["spend"].max(), 10.0)
      self.assertTrue(
          os.path.isdir(os.path.join(out_dir, "step0_saturation")),
          sorted(os.listdir(out_dir)),
      )

      # optimization_metrics.csv reports the alpha range, because
      # population_median_normalize makes alpha_i row-varying. This run uses
      # 'power', for which alpha_i is constant, so all three must coincide.
      metrics_path = None
      for root, _, files in os.walk(out_dir):
        for f in files:
          if f == "optimization_metrics.csv":
            metrics_path = os.path.join(root, f)
      self.assertIsNotNone(metrics_path, sorted(os.listdir(out_dir)))
      metrics = pd.read_csv(metrics_path)
      for col in ("alpha_hat", "alpha_hat_min", "alpha_hat_max"):
        self.assertIn(col, metrics.columns)
      self.assertTrue((metrics["alpha_hat_min"] <= metrics["alpha_hat"]).all())
      self.assertTrue((metrics["alpha_hat"] <= metrics["alpha_hat_max"]).all())
      # 'power' keeps alpha_i constant, so the range must be degenerate.
      self.assertTrue(
          np.allclose(metrics["alpha_hat_min"], metrics["alpha_hat_max"]),
          metrics[["alpha_hat_min", "alpha_hat_max"]],
      )
      self.assertTrue((metrics["threshold_roi"] == 1.0).all())
      self.assertTrue((metrics["threshold_roi_type"] == "average").all())
      self.assertTrue(metrics["budget_reallocate"].astype(bool).all())
      # Allocation-scope defaults and the stated premise.
      self.assertTrue((metrics["cap_quantile"] == 1.0).all())
      self.assertTrue((metrics["reallocate_within"] == "all").all())
      self.assertTrue((metrics["assumptions"] == "no_carryover").all())
      self.assertIn("n_units_at_support_cap", metrics.columns)

      # The family was kept through the configured fallback (Diag1 fires with
      # J = 4), with alpha fixed at 0.5.
      summary_path = None
      for root, _, files in os.walk(out_dir):
        for f in files:
          if f == "summary_alpha_selection.json":
            summary_path = os.path.join(root, f)
      self.assertIsNotNone(summary_path, sorted(os.listdir(out_dir)))
      with open(summary_path) as handle:
        summary = json.load(handle)
      self.assertEqual(summary["selected_family"], "power")
      self.assertTrue(summary["diag1_fired"])
      self.assertTrue(summary["fallback_half_saturation_T_used"])
      self.assertAlmostEqual(summary["alpha_hat"], 0.5)
      self.assertEqual(summary["se_method"], "two-way")


class PopulationMedianSaturationEndToEndTest(unittest.TestCase):
  """End-to-end guard for Saturation DML x ``population_median_normalize_cols``.

  Existing end-to-end tests in this file either use ``median_normalize_cols``
  or a constant ``population=1000.0``. When ``population`` varies widely across
  geos and both treatment and outcome are in
  ``population_median_normalize_cols``, scaling the saturation-transformed
  treatment column again by population in Phases 1-3 would collapse large-geo
  KPI and ROI while starving large geos in Phase 4 optimization.

  FLAML is patched with ``helpers.deterministic_fit`` so nuisance estimation
  stays fast and deterministic.
  """

  def test_varying_population_recovers_geo_roi_and_allocation(self):
    """Per-geo ROI matches truth across 20x population differences."""
    rng = np.random.default_rng(123)
    pops = [100.0, 100.0, 500.0, 500.0, 2000.0, 2000.0]
    dates = pd.date_range("2022-01-03", periods=35, freq="W")
    rows = []
    for g, pop in enumerate(pops):
      for w, d in enumerate(dates):
        x1 = float(rng.normal())
        x2 = float(rng.normal())
        # Include ~10% zero-spend rows: the optimizer needs theta there too.
        if w % 10 == 0:
          spend_per_pop = 0.0
        else:
          spend_per_pop = float(
              max(0.2, 1.5 + 0.3 * x1 - 0.2 * x2 + rng.gamma(1.5, 0.8))
          )
        spend = pop * spend_per_pop
        true_effect = pop * 3.0 * np.sqrt(spend_per_pop)
        sales = (
            pop * (30.0 + 3.0 * x1 - 1.5 * x2 + rng.normal(0.0, 0.3))
            + true_effect
        )
        rows.append({
            "date": d,
            "geo": f"G{g}",
            "item": f"I{g % 2}",
            "spend": spend,
            "X1": x1,
            "X2": x2,
            "sales": sales,
            "true_effect": true_effect,
            "population": pop,
        })
    df = pd.DataFrame(rows)

    with tempfile.TemporaryDirectory() as out_dir:
      scaler = scalers.CausalDataScaler(
          population_median_normalize_cols=["spend", "sales"],
          standardize_cols=["X1", "X2"],
          population_col="population",
      )
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=["spend"],
          x_cols_list=[["X1", "X2"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[3],
          output_dir=out_dir,
          covariates_for_cate_list=[["X1"]],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          item_col="item",
          ground_truth_existence=True,
          ground_truth_effect_column=["true_effect"],
          run_sensitivity=False,
          generate_html=False,
          treatment_types={"spend": "spend"},
          treatment_spend_cols={"spend": "spend"},
          sales_col="sales",
          optimize=True,
          saturation_config={
              "saturation": {
                  "family": "power",
                  "grid": {"min": 0.2, "max": 0.8, "num": 5, "scale": "linear"},
                  "basis_dim_T": 4,
              },
              "alpha_selection": {
                  "n_seeds": 1,
                  "k_folds": 2,
                  "refine": "none",
                  "linear_test_k": -1e12,
                  "fallback_half_saturation_T": 0.5,
              },
          },
      )
      with mock.patch.object(
          flaml_dml.FlamlRegressorDoubleML, "fit", helpers.deterministic_fit
      ), warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=1)

      out = pd.read_csv(helpers.find(out_dir, "consolidated_1a_full_df.csv"))
      summary = pd.read_csv(os.path.join(out_dir, pipeline_io.SUMMARY_FILE))
      # pylint: disable=protected-access
      self.assertEqual(orch._selected_family["spend"], "power")
      # pylint: enable=protected-access
      self.assertGreater(float(summary["R_squared"].iloc[0]), 0.80)

      geo_agg = out.groupby("geo", as_index=False)[[
          "spend",
          "true_effect",
          "estimated_incremental_KPI_spend",
          "optimized_spend",
          "population",
      ]].sum()
      geo_agg["true_roi"] = geo_agg["true_effect"] / geo_agg["spend"]
      geo_agg["est_roi"] = (
          geo_agg["estimated_incremental_KPI_spend"] / geo_agg["spend"]
      )
      # Every geo (small pop=100 and large pop=2000) recovers true ROI closely.
      rel_roi_err = (
          np.abs(geo_agg["est_roi"] - geo_agg["true_roi"]) / geo_agg["true_roi"]
      )
      self.assertTrue(
          (rel_roi_err < 0.20).all(),
          geo_agg[["geo", "population", "true_roi", "est_roi"]],
      )
      small_roi = geo_agg.loc[
          geo_agg["geo"].isin(["G0", "G1"]), "est_roi"
      ].mean()
      large_roi = geo_agg.loc[
          geo_agg["geo"].isin(["G4", "G5"]), "est_roi"
      ].mean()
      self.assertGreater(large_roi / small_roi, 0.8)
      self.assertLess(large_roi / small_roi, 1.25)

      # Phase 4 optimization allocates substantially larger budget to pop=2000
      # geos instead of starving them.
      small_opt = geo_agg.loc[
          geo_agg["geo"].isin(["G0", "G1"]), "optimized_spend"
      ].mean()
      large_opt = geo_agg.loc[
          geo_agg["geo"].isin(["G4", "G5"]), "optimized_spend"
      ].mean()
      self.assertGreater(large_opt / small_opt, 12.0)

      # Zero-spend rows preserve population-scaled theta in optimization too.
      zero_rows = out[out["spend"] == 0.0]
      small_zero_opt = zero_rows.loc[
          zero_rows["geo"].isin(["G0", "G1"]), "optimized_spend"
      ].mean()
      large_zero_opt = zero_rows.loc[
          zero_rows["geo"].isin(["G4", "G5"]), "optimized_spend"
      ].mean()
      self.assertGreater(large_zero_opt / small_zero_opt, 12.0)

      opt_metrics = pd.read_csv(
          helpers.find(out_dir, "optimization_metrics.csv")
      )
      self.assertEqual(opt_metrics["saturation_family"].iloc[0], "power")


def _daily_geo_panel(n_geo=6, n_days=70, seed=0):
  """geo=6 x daily panel without item_col (the acceptance-test case)."""
  rng = np.random.default_rng(seed)
  rows = []
  dates = pd.date_range("2022-01-03", periods=n_days, freq="D")
  for g in range(n_geo):
    base = rng.uniform(50, 150)
    for d in dates:
      spend = float(max(0.0, rng.gamma(2.0, 20.0)))
      x1 = float(rng.normal())
      x2 = float(rng.normal())
      rows.append({
          "date": d,
          "geo": f"G{g}",
          "spend": spend,
          "X1": x1,
          "X2": x2,
          "sales": base + 2.0 * np.sqrt(spend) + 3.0 * x1 - 1.5 * x2
                   + rng.normal(0, 2.0),
          "population": 1000.0,
      })
  return pd.DataFrame(rows)


class GeoSixDailyEndToEndTest(unittest.TestCase):
  """(iii) geo=6, daily, no item_col: cells = geo x week block, end to end."""

  def test_pipeline_runs_with_cell_level_split(self):
    """The full pipeline runs with the cell-level split and reports it."""
    with tempfile.TemporaryDirectory() as out_dir:
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=["spend"],
          x_cols_list=[["X1", "X2"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[3],
          output_dir=out_dir,
          covariates_for_cate_list=[["X1"]],
          time_budget=1,
          n_jobs=1,
          # This test patches the per-fold FLAML search: keep the previous
          # hyperparameter policy (the default is "global").
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          run_sensitivity=False,
          generate_html=False,
          treatment_types={"spend": "spend"},
          treatment_spend_cols={"spend": "spend"},
          sales_col="sales",
          saturation_config={
              "saturation": {"family": "tanh"},
              "alpha_selection": {"n_seeds": 2, "k_folds": 5},
          },
      )
      scaler = scalers.CausalDataScaler(
          median_normalize_cols=["spend"],
          standardize_cols=["X1", "X2", "sales"],
          population_col="population",
      )
      with mock.patch.object(
          flaml_dml.FlamlRegressorDoubleML, "fit", helpers.deterministic_fit
      ), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        orch.run_full_pipeline(
            df=_daily_geo_panel(), scaler=scaler, top_n=1, n_reps=1
        )

      step0 = os.path.join(out_dir, "step0_saturation")
      diagnostics_path = os.path.join(
          step0, pipeline_io.PHASE0_DIAGNOSTICS_JSON
      )
      with open(diagnostics_path) as fh:
        diagnostics = json.load(fh)
      self.assertEqual(diagnostics["cluster_keys"], [DATE_BLOCK, "geo"])
      self.assertEqual(diagnostics["split_unit"], "cell")
      self.assertEqual(diagnostics["split_keys"], ["geo", DATE_BLOCK])
      self.assertTrue(diagnostics["coverage_ok"])
      self.assertEqual(diagnostics["final_fit"], "d_inf")

      with open(os.path.join(step0, saturation_evaluation.SUMMARY_JSON)) as fh:
        summary = json.load(fh)
      self.assertEqual(summary["fold_unit"], "cell")
      self.assertEqual(summary["fold_keys"], ["geo", DATE_BLOCK])
      self.assertIn("cell-level", summary["cluster_fallback_tier"])

      # coverage_check.csv: one row per level of every key.
      coverage = pd.read_csv(
          os.path.join(step0, pipeline_io.COVERAGE_CHECK_CSV)
      )
      self.assertEqual(list(coverage.columns),
                       list(saturation_evaluation.COVERAGE_COLUMNS))
      self.assertEqual(len(coverage), 6 + 10)  # 6 geos + 10 week blocks.
      self.assertTrue(coverage["covered"].all())
      self.assertTrue((coverage["n_cells_sel"] >= 1).all())
      self.assertTrue((coverage["n_cells_inf"] >= 1).all())

      # fold_assignments.csv carries the cell's key values.
      folds = pd.read_csv(
          os.path.join(step0, pipeline_io.FOLD_ASSIGNMENTS_CSV)
      )
      self.assertEqual(list(folds.columns),
                       list(saturation_evaluation.FOLD_ASSIGNMENT_COLUMNS))
      self.assertEqual(set(folds["split"]), {"sel", "inf"})
      self.assertEqual(
          (folds["key1_value"] + "|" + folds["key2_value"]).tolist(),
          folds["cluster_id"].tolist(),
      )
      self.assertFalse(folds.duplicated(["seed", "cluster_id"]).any())
      self.assertEqual(folds.groupby("seed")["cluster_id"].nunique().iloc[0],
                       6 * 10)


class MarginalThresholdEndToEndTest(unittest.TestCase):
  """``threshold_roi_type = "marginal"`` and a threshold column, end to end.

  The ``power`` family has ``fbar'(T) = alpha fbar(T) / T``, so a marginal ROI
  of ``r`` is an ROI of ``r / alpha``.  Under ``roi_target`` every row funded
  below its support cap therefore shows ``optimized_roi = r / alpha`` with the
  threshold ``r`` of that row, where the default ``"average"`` would show
  ``r``.

  FLAML is patched with ``helpers.deterministic_fit``.
  """

  def test_marginal_type_reaches_the_optimizer_and_the_outputs(self):
    """The settings drive the allocation and are named in every output."""
    df = make_panel(n_geo=6, n_periods=30)
    # One ROI threshold per row, in a column: 0.3 for the first three geos
    # and 0.2 for the others.
    geos = sorted(df["geo"].unique())
    df["roi_floor"] = np.where(df["geo"].isin(geos[:3]), 0.3, 0.2)
    # One base level for every geo and little noise (make_panel draws a base
    # per geo), so that the effect of the spend is estimated closely.
    df["sales"] = (
        100.0
        + 2.0 * np.sqrt(df["spend"])
        + 3.0 * df["X1"]
        - 1.5 * df["X2"]
        + np.random.default_rng(1).normal(0.0, 0.5, len(df))
    )
    log = io.StringIO()
    with tempfile.TemporaryDirectory() as out_dir:
      scaler = scalers.CausalDataScaler(
          median_normalize_cols=["spend"],
          standardize_cols=["X1", "X2", "sales"],
          population_col="population",
      )
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=["spend"],
          x_cols_list=[["X1", "X2"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[3],
          output_dir=out_dir,
          covariates_for_cate_list=[["X1"]],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          item_col="item",
          run_sensitivity=False,
          generate_html=False,
          treatment_types={"spend": "spend"},
          treatment_spend_cols={"spend": "spend"},
          sales_col="sales",
          optimize=True,
          opt_threshold_roi="roi_floor",
          saturation_config={
              "saturation": {
                  "family": "power",
                  "grid": {"min": 0.2, "max": 0.8, "num": 5, "scale": "linear"},
                  "basis_dim_T": 4,
              },
              "alpha_selection": {
                  "n_seeds": 1,
                  "k_folds": 2,
                  "refine": "none",
                  # Always adopt the family (see SaturationEndToEndTest for
                  # the fixed fallback).
                  "linear_test_k": -1e12,
                  "fallback_half_saturation_T": 0.5,
              },
              "optimization": {
                  "budget_mode": "roi_target",
                  "threshold_roi_type": "Marginal",
              },
          },
      )
      self.assertEqual(orch.threshold_roi_type, "marginal")
      self.assertEqual(orch.opt_threshold_roi_col, "roi_floor")
      with mock.patch.object(
          flaml_dml.FlamlRegressorDoubleML, "fit", helpers.deterministic_fit
      ), warnings.catch_warnings(), contextlib.redirect_stdout(log):
        warnings.simplefilter("ignore")
        orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=1)

      out = pd.read_csv(helpers.find(out_dir, "consolidated_1a_full_df.csv"))
      metrics = pd.read_csv(helpers.find(out_dir, "optimization_metrics.csv"))
      with open(os.path.join(out_dir, "metadata.json"), encoding="utf-8") as fh:
        metadata = json.load(fh)
      report_path = html_extraction.generate_html_report(out_dir)
      with open(report_path, encoding="utf-8") as fh:
        html = fh.read()

    # The setting: the Phase 4 log line, the metrics, the metadata, the report.
    self.assertIn("threshold_roi_type=marginal", log.getvalue())
    self.assertTrue((metrics["threshold_roi_type"] == "marginal").all())
    self.assertTrue((metrics["budget_mode"] == "roi_target").all())
    self.assertEqual(metadata["threshold_roi_type"], "marginal")
    self.assertEqual(
        metadata["phase4_optimization"]["spend"]["threshold_roi_type"],
        "marginal",
    )
    self.assertIn('"threshold_roi_type": "marginal"', html)
    # The threshold column: no single number holds for the run, and the
    # metadata, the metrics and the report name the column.
    self.assertEqual(metadata["opt_threshold_roi_column"], "roi_floor")
    self.assertEqual(metadata["opt_threshold_roi_source"], "opt_threshold_roi")
    self.assertIsNone(metadata["opt_threshold_roi"])
    self.assertEqual(
        metadata["opt_threshold_roi_by_treatment"], {"spend": None}
    )
    self.assertTrue((metrics["threshold_roi_column"] == "roi_floor").all())
    total = metrics[
        (metrics["target_geo"] == "all") & (metrics["target_item"] == "all")
    ].iloc[0]
    self.assertEqual(total["threshold_roi_min"], 0.2)
    self.assertEqual(total["threshold_roi_max"], 0.3)
    by_geo = metrics[metrics["target_item"] == "all"].set_index("target_geo")
    self.assertEqual(by_geo.loc[geos[0], "threshold_roi"], 0.3)
    self.assertEqual(by_geo.loc[geos[-1], "threshold_roi"], 0.2)
    self.assertIn('"threshold_column": "roi_floor"', html)

    # The allocation: an ROI of r / alpha below the support cap (the maximum
    # spend of the geo x item cell) and at least that at the cap, with the
    # threshold r of the row.
    self.assertEqual(metrics["saturation_family"].iloc[0], "power")
    alpha = float(metrics["alpha_hat"].iloc[0])
    r = out["roi_floor"]
    self.assertEqual(sorted(r.unique()), [0.2, 0.3])
    spend = out["optimized_spend"]
    cell_max = out.groupby(["geo", "item"])["spend"].transform("max")
    funded = spend > 1e-9
    below_cap = funded & (spend < cell_max * (1 - 1e-9))
    self.assertGreater(int(below_cap.sum()), len(out) // 2)
    self.assertEqual(sorted(r[below_cap].unique()), [0.2, 0.3])
    np.testing.assert_allclose(
        out.loc[below_cap, "optimized_roi_spend"],
        r[below_cap] / alpha,
        rtol=1e-6,
    )
    self.assertTrue(
        (
            out.loc[funded, "optimized_roi_spend"]
            >= r[funded] / alpha * (1 - 1e-6)
        ).all()
    )


def _make_minimal_panel(n_geo: int = 4, n_periods: int = 12, seed: int = 0):
  """Builds a small synthetic geo x period panel with a unique index."""
  rng = np.random.default_rng(seed)
  rows = []
  dates = pd.date_range("2022-01-03", periods=n_periods, freq="W")
  for g in range(n_geo):
    for d in dates:
      spend = float(rng.gamma(2.0, 20.0))
      x1 = float(rng.normal())
      rows.append({
          "date": d,
          "geo": f"G{g}",
          "spend": spend,
          "X1": x1,
          "sales": 100.0 + 2.0 * np.sqrt(spend) + 3.0 * x1,
          "population": 1000.0,
      })
  return pd.DataFrame(rows)


def _orchestrator(out_dir: str, saturation: bool):
  return workflow.CausalWorkflowOrchestrator(
      y_col="sales",
      d_cols=["spend"],
      x_cols_list=[["X1"]],
      ml_models_y=["rf"],
      ml_models_t=["rf"],
      n_folds_list=[3],
      output_dir=out_dir,
      covariates_for_cate_list=[["X1"]],
      time_budget=1,
      n_jobs=1,
      # This test patches the per-fold FLAML search: keep the legacy
      # hyperparameter policy (the default is "global").
      hparam_policy="per_fold",
      date_col="date",
      geo_col="geo",
      run_sensitivity=False,
      generate_html=False,
      treatment_types={"spend": "spend"},
      treatment_spend_cols={"spend": "spend"},
      sales_col="sales",
      saturation_config=(
          {"saturation": {"family": "tanh"}} if saturation else None
      ),
  )


class UniqueIndexGuardTest(unittest.TestCase):
  """The orchestrator rejects input frames whose index is not unique.

  Rows are tracked by index label throughout the pipeline (Phase 0 D_sel /
  D_inf selection, divisor and cell-id alignment, Phase 4 raw-treatment
  restoration).  A duplicated label must therefore fail fast with an
  actionable message, in both the saturation and the non-saturation
  (family=None) scenario, before any phase runs.
  """

  def _assert_rejected(self, df: pd.DataFrame, saturation: bool):
    """Runs the orchestrator on ``df`` and expects the index guard to fire."""
    with tempfile.TemporaryDirectory() as out_dir:
      orch = _orchestrator(out_dir, saturation)
      scaler = scalers.CausalDataScaler(
          median_normalize_cols=["spend"],
          standardize_cols=["X1", "sales"],
          population_col="population",
      )
      with self.assertRaisesRegex(ValueError, "index must be unique"):
        orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=1)
      # Fails before any phase writes output.
      written = os.listdir(out_dir) if os.path.isdir(out_dir) else []
      self.assertFalse(
          [name for name in written if name.startswith("step")], written
      )

  def test_duplicate_labels_rejected_in_both_scenarios(self):
    df = _make_minimal_panel()
    idx = np.arange(len(df))
    idx[-3:] = [0, 1, 2]
    df.index = idx
    for saturation in (False, True):
      with self.subTest(saturation=saturation):
        self._assert_rejected(df, saturation)

  def test_every_label_twice_rejected(self):
    df = _make_minimal_panel()
    df.index = np.arange(len(df)) % (len(df) // 2)
    self._assert_rejected(df, saturation=True)

  def test_error_message_names_duplicates_and_fix(self):
    df = _make_minimal_panel()
    df.index = [7] * 2 + list(range(100, 100 + len(df) - 2))
    with tempfile.TemporaryDirectory() as out_dir:
      orch = _orchestrator(out_dir, saturation=False)
      with self.assertRaises(ValueError) as ctx:
        orch.run_full_pipeline(df=df, scaler=None, top_n=1, n_reps=1)
    message = str(ctx.exception)
    self.assertIn("1 duplicated label(s)", message)
    self.assertIn("[7]", message)
    self.assertIn("reset_index(drop=True)", message)


if __name__ == "__main__":
  unittest.main()
