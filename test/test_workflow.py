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

"""Unit tests of ``workflow.CausalWorkflowOrchestrator``.

* Initialization, treatment validation, CATE equation formatting, prior
  extraction and a single (mocked) exploration run.
* The ``saturation_config`` schema: the legacy defaults, the derived
  ``simple_optimization``, the default family resolution, the accepted keys of
  every block and the rejection of unknown / retired keys and out-of-range
  values.
* The optimization settings: ``opt_threshold_roi``, ``budget_mode`` /
  ``budget_reallocate``, ``threshold_roi_type``, ``cap_quantile`` /
  ``reallocate_within``, ``opt_geos`` / ``opt_items``, the treatment-lag (no
  carryover) warning and the fact that an explicit
  ``simple_optimization=False`` is never rewritten at initialization.
* The ``hparam_policy`` argument, the worker / thread allocation of the
  parallel plan and the joblib parallel section.
* ``_model_group_label``: FLAML learner names that contain an underscore
  (``extra_tree``, ``xgb_limitdepth``) must not collide.
* The Phase 0 progress display (the eight display items, their order and
  formats), Diag6 (unit consistency of T_ref at the Phase 1 hand-over; the
  mismatch case stops ``run_full_pipeline`` before Phase 1 starts) and the
  Phase 1-3 scaler filtering that keeps a saturated treatment from being
  scaled twice.

Nothing here runs a complete pipeline: the full ``run_full_pipeline`` guards
live in test_workflow_e2e.py, the spec acceptance tests in test_acceptance.py
and the hyperparameter-policy tests in test_hparam_policy.py.
"""

import contextlib
import copy
import io
import json
import math
import os
import re
import shutil
import tempfile
import threading
import unittest
from unittest import mock
import warnings

from doubleml_pipeline import workflow
from doubleml_pipeline.evaluation import alpha_selection
from doubleml_pipeline.evaluation import runner
from doubleml_pipeline.models import flaml_dml
from doubleml_pipeline.models import saturation
from doubleml_pipeline.preprocessing import features
from doubleml_pipeline.preprocessing import scalers
from doubleml_pipeline.test import helpers
import numpy as np
import pandas as pd


class WorkflowTest(unittest.TestCase):
  """Initialization, validation, formatting and one mocked run."""

  # pylint: disable=protected-access

  def setUp(self):
    """Sets up temporary directory and basic orchestrator for tests."""
    super().setUp()
    self.test_dir = tempfile.mkdtemp()
    self.orchestrator = workflow.CausalWorkflowOrchestrator(
        y_col="Y",
        d_cols=["T1"],
        x_cols_list=[["X1", "X2"]],
        ml_models_y=["lgbm"],
        ml_models_t=["lgbm"],
        n_folds_list=[3],
        output_dir=self.test_dir,
    )

    # Create dummy data
    np.random.seed(42)
    n_samples = 100
    self.df = pd.DataFrame({
        "Y": np.random.normal(0, 1, n_samples),
        "T1": np.random.uniform(0, 1, n_samples),
        "X1": np.random.normal(0, 1, n_samples),
        "X2": np.random.normal(0, 1, n_samples),
        "sales": np.random.uniform(10, 100, n_samples),
        "date": pd.date_range(start="2020-01-01", periods=n_samples),
        "geo": np.random.choice(["A", "B", "C"], n_samples),
    })

  def tearDown(self):
    """Cleans up temporary directory after tests."""
    super().tearDown()
    shutil.rmtree(self.test_dir)

  def test_initialization(self):
    """Tests workflow initialization."""
    self.assertEqual(self.orchestrator.y_col, "Y")
    self.assertEqual(self.orchestrator.d_cols, ["T1"])
    self.assertEqual(self.orchestrator.x_cols_list, [["X1", "X2"]])
    self.assertEqual(self.orchestrator.output_dir, self.test_dir)
    self.assertTrue(self.orchestrator.generate_html)

  def test_validate_treatments_spend(self):
    """Tests treatment validation for spend types."""
    self.orchestrator.treatment_types = {"T1": "spend"}
    self.orchestrator.treatment_spend_cols = {"T1": "T1"}

    # Should not raise an error
    self.orchestrator._validate_treatments(self.df)

  def test_validate_treatments_percentage_valid(self):
    """Tests treatment validation for valid percentage types."""
    self.orchestrator.treatment_types = {"T1": "percentage"}
    self.orchestrator.sales_col = "sales"

    # Should not raise an error
    self.orchestrator._validate_treatments(self.df)

  def test_validate_treatments_percentage_invalid_values(self):
    """A percentage treatment is a rate with 0 <= rate < 1."""
    self.orchestrator.treatment_types = {"T1": "percentage"}
    self.orchestrator.sales_col = "sales"

    # A rate of 1.0 gives the whole price away: the sales after the discount
    # are 0 and its cost `sales * d / (1 - d)` is undefined.
    for bad in (-0.1, 1.0, 1.5):
      with self.subTest(rate=bad):
        invalid_df = self.df.copy()
        invalid_df.loc[0, "T1"] = bad
        with self.assertRaisesRegex(ValueError, "0 <= rate < 1"):
          self.orchestrator._validate_treatments(invalid_df)

  def test_validate_treatments_missing_sales_col(self):
    """Tests treatment validation missing sales column for percentage type."""
    self.orchestrator.treatment_types = {"T1": "percentage"}
    self.orchestrator.sales_col = None

    with self.assertRaisesRegex(ValueError, "valid 'sales_col'"):
      self.orchestrator._validate_treatments(self.df)

  def test_validate_columns_passes_when_all_present(self):
    """All required columns present and optional ones unset: no error."""
    self.orchestrator._validate_columns(self.df)

  def test_validate_columns_missing_y_col(self):
    """A missing outcome column is reported under y_col."""
    self.orchestrator.y_col = "Y_typo"
    with self.assertRaisesRegex(ValueError, r"y_col: 'Y_typo'"):
      self.orchestrator._validate_columns(self.df)

  def test_validate_columns_missing_d_col(self):
    """A missing treatment column is reported under d_cols."""
    self.orchestrator.d_cols = ["T1", "T_typo"]
    with self.assertRaisesRegex(ValueError, r"d_cols: 'T_typo'"):
      self.orchestrator._validate_columns(self.df)

  def test_validate_columns_reports_every_missing_column_at_once(self):
    """Typos across several parameters surface in ONE message."""
    self.orchestrator.x_cols_list = [["X1", "X_bad"]]
    self.orchestrator.covariates_for_cate_list = [["C_bad"]]
    self.orchestrator.geo_col = "geo_bad"
    with self.assertRaises(ValueError) as ctx:
      self.orchestrator._validate_columns(self.df)
    message = str(ctx.exception)
    self.assertIn("x_cols_list: 'X_bad'", message)
    self.assertIn("covariates_for_cate_list: 'C_bad'", message)
    self.assertIn("geo_col: 'geo_bad'", message)
    # Present columns are not reported as missing.
    reported = message.split("\nAvailable columns")[0]
    self.assertNotIn("'X1'", reported)
    self.assertNotIn("y_col", reported)
    self.assertNotIn("d_cols", reported)
    # The available columns are listed to help the user.
    self.assertIn("Available columns (7)", message)

  def test_validate_columns_did_you_mean_hint(self):
    """A near miss (here a case difference) gets a did-you-mean hint."""
    self.orchestrator.geo_col = "Geo"
    with self.assertRaisesRegex(
        ValueError, r"geo_col: 'Geo' \(did you mean 'geo'\?\)"
    ):
      self.orchestrator._validate_columns(self.df)

  def test_validate_columns_optional_params_unset_are_skipped(self):
    """Unset optional columns are not required to exist."""
    optional = (
        "date_col",
        "geo_col",
        "item_col",
        "geo_name_col",
        "item_name_col",
        "sales_col",
    )
    for name in optional:
      self.assertIsNone(getattr(self.orchestrator, name))
    self.orchestrator._validate_columns(self.df)

  def test_validate_columns_optional_param_set_but_missing_raises(self):
    """An optional column that IS set must exist: no silent fallback."""
    optional = (
        "date_col",
        "geo_col",
        "item_col",
        "geo_name_col",
        "item_name_col",
        "sales_col",
    )
    for name in optional:
      with self.subTest(name=name):
        setattr(self.orchestrator, name, "nope")
        with self.assertRaisesRegex(ValueError, rf"{name}: 'nope'"):
          self.orchestrator._validate_columns(self.df)
        setattr(self.orchestrator, name, None)

  def test_validate_columns_ground_truth_only_when_enabled(self):
    """ground_truth_effect_column is checked only if ground_truth_existence."""
    self.orchestrator.ground_truth_effect_column = ["gt_missing"]
    self.orchestrator.ground_truth_existence = False
    self.orchestrator._validate_columns(self.df)  # Not required: no error.
    self.orchestrator.ground_truth_existence = True
    with self.assertRaisesRegex(
        ValueError, r"ground_truth_effect_column: 'gt_missing'"
    ):
      self.orchestrator._validate_columns(self.df)

  def test_validate_columns_opt_other_cost_variables(self):
    """Cost variables that do not exist are reported, present ones are not."""
    self.orchestrator.opt_other_cost_variables = ["sales", "cost_typo"]
    with self.assertRaises(ValueError) as ctx:
      self.orchestrator._validate_columns(self.df)
    message = str(ctx.exception)
    self.assertIn("opt_other_cost_variables: 'cost_typo'", message)
    self.assertNotIn("'sales'", message.split("\nAvailable columns")[0])

  def test_validate_columns_reports_scaler_columns_missing_from_df(self):
    """A scaler list may only name columns of the input DataFrame."""
    scaler = scalers.CausalDataScaler(
        standardize_cols=["X1", "sale"], median_normalize_cols=["T1_gap"]
    )
    with self.assertRaises(ValueError) as ctx:
      self.orchestrator._validate_columns(self.df, scaler)
    message = str(ctx.exception)
    self.assertIn(
        "scaler.standardize_cols: 'sale' (did you mean 'sales'?)", message
    )
    self.assertIn("scaler.median_normalize_cols: 'T1_gap'", message)
    # Present columns are not reported as missing.
    self.assertNotIn("'X1'", message.split("\nAvailable columns")[0])

  def test_validate_columns_accepts_scaler_columns_of_the_df(self):
    """A scaler that names input columns only passes the check."""
    scaler = scalers.CausalDataScaler(
        standardize_cols=["X1", "X2"], median_normalize_cols=["T1", "sales"]
    )
    self.orchestrator._validate_columns(self.df, scaler)

  def test_run_full_pipeline_stops_on_scaler_column_missing_from_df(self):
    """A scaler column that is not in df stops the run before any work."""
    scaler = scalers.CausalDataScaler(standardize_cols=["X1", "X_bad"])
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
      with self.assertRaisesRegex(
          ValueError, r"scaler\.standardize_cols: 'X_bad'"
      ):
        self.orchestrator.run_full_pipeline(df=self.df, scaler=scaler)
    self.assertNotIn("Starting DML Pipeline", buffer.getvalue())
    self.assertNotIn("Phase 0", buffer.getvalue())

  def test_run_full_pipeline_stops_on_missing_column_before_any_work(self):
    """run_full_pipeline raises before Phase 0, the scaler fit or any output."""
    self.orchestrator.x_cols_list = [["X1", "X_bad"]]
    scaler = scalers.CausalDataScaler(standardize_cols=["X1", "X2"])
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
      with self.assertRaisesRegex(ValueError, r"x_cols_list: 'X_bad'"):
        self.orchestrator.run_full_pipeline(df=self.df, scaler=scaler)
    self.assertNotIn("Starting DML Pipeline", buffer.getvalue())
    self.assertNotIn("Phase 0", buffer.getvalue())
    # The scaler was never fitted.
    self.assertEqual(scaler.standard_params_, {})

  def test_format_cate_equation(self):
    """Tests formatting of CATE equation from coefficients."""
    coef_dict = {
        "Intercept_coef": 0.5,
        "bs(X1)_coef": -1.2,
        "bs(X2)[0]_coef": 0.00005,
        "Intercept_pvalue": 0.01,
        "Intercept_stderr": 0.05,
    }
    equation = self.orchestrator.format_cate_equation(coef_dict)

    self.assertIn("0.5000", equation)
    self.assertIn("-1.2000 * Spline_(X1)", equation)
    self.assertIn("+5.00e-05 * Spline_0(X2)", equation)
    # Ensure pvalue and stderr are ignored
    self.assertNotIn("0.01", equation)
    self.assertNotIn("0.05", equation)

  def test_format_cate_equation_empty(self):
    """Tests CATE equation formatting for near-zero coefficients."""
    coef_dict = {
        "Intercept_coef": 1e-11,
        "X1_coef": 1e-12,
    }
    equation = self.orchestrator.format_cate_equation(coef_dict)
    self.assertEqual(equation, "Constant Effect")

  def test_pooled_cate_coefficients_keep_the_order_of_the_model_terms(self):
    """The median over the repetitions, term by term in the model's order."""
    terms = ["Intercept", "seasonality", "holiday", "category_sales", "price"]

    def repetition(coefs, stderr):
      """The `cate_coef_dict` of one repetition, as the runner writes it."""
      coef_dict = {}
      for term, coef in zip(terms, coefs):
        coef_dict[f"{term}_coef"] = coef
        coef_dict[f"{term}_pvalue"] = 0.5
        coef_dict[f"{term}_stderr"] = stderr
      return coef_dict

    pooled = workflow._pool_cate_coefficients([
        repetition([1.0, 4.0, -2.0, 0.5, 3.0], 0.3),
        repetition([2.0, 5.0, -1.0, 0.7, 3.0], 0.4),
        repetition([6.0, 9.0, -3.0, 0.6, 3.0], 0.5),
    ])
    # The statistics table and the equation of the CATE chart read the dict
    # in its order: the terms must not be shuffled.
    for suffix in ("_coef", "_stderr", "_pvalue"):
      self.assertEqual(
          [key[: -len(suffix)] for key in pooled if key.endswith(suffix)],
          terms,
      )
    self.assertEqual(
        self.orchestrator.format_cate_equation(pooled),
        "2.0000 +5.0000 * seasonality -2.0000 * holiday +0.6000 *"
        " category_sales +3.0000 * price",
    )
    # Intercept: coefficients 1, 2, 6 -> median 2.  The variance of a
    # repetition is stderr**2 + (coef - 2)**2 = 1.09, 0.16, 16.25 -> median
    # 1.09.  The p-value is the two-sided normal one of 2 / sqrt(1.09).
    self.assertEqual(pooled["Intercept_coef"], 2.0)
    self.assertAlmostEqual(pooled["Intercept_stderr"], math.sqrt(1.09))
    self.assertAlmostEqual(
        pooled["Intercept_pvalue"],
        math.erfc(2.0 / math.sqrt(1.09) / math.sqrt(2.0)),
    )

  def test_cate_chart_covariates_keep_the_order_given(self):
    """The cells and the legend of the CATE charts follow the argument."""
    frame = pd.DataFrame({
        "seasonality": [0.1, 0.5, 0.9, 0.3],
        "holiday": [0, 1, 0, 0],
        "category_sales": [10.0, 12.0, 11.0, 15.0],
        "price": [100.0, 90.0, 95.0, 100.0],
        "flyer": [1, 1, 0, 0],
    })
    # Two treatments; a covariate named twice is listed where it comes first.
    self.orchestrator.covariates_for_cate_list = [
        ["seasonality", "holiday", "price"],
        ["price", "flyer", "category_sales", "holiday"],
    ]
    self.assertEqual(
        self.orchestrator._cate_chart_covariates(frame),
        (["seasonality", "price", "category_sales"], ["holiday", "flyer"]),
    )

  def test_extract_priors_roi_normal(self):
    """Tests extraction of Normal priors for ROI."""
    self.orchestrator.date_col = "date"
    self.df["estimated_incremental_KPI_T1"] = self.df[
        "T1"
    ] * 2.0 + np.random.normal(0, 0.1, len(self.df))

    priors = self.orchestrator.extract_priors(
        self.df, "T1", prior_type="roi", distribution_type="Normal"
    )

    self.assertIn("mu", priors)
    self.assertIn("sigma", priors)
    self.assertAlmostEqual(priors["mu"], 2.0, delta=0.5)

  def test_extract_priors_empty(self):
    """Tests prior extraction when group_cols are missing."""
    priors = self.orchestrator.extract_priors(
        self.df, "T2", prior_type="roi", distribution_type="Normal"
    )
    self.assertEqual(priors, {})

  @mock.patch("doubleml_pipeline.workflow.runner.DoubleMLPipeline")
  @mock.patch("doubleml_pipeline.workflow.metrics.aggregate_geo_item_metrics")
  @mock.patch("doubleml_pipeline.workflow.io.save_step1_outputs")
  def test_run_single_exploration(self, mock_save, mock_agg, mock_pipeline):
    """Tests a single exploration run."""
    # Setup mock returns
    mock_instance = mock.MagicMock()
    mock_pipeline.return_value = mock_instance

    mock_res = {
        "df_1a": pd.DataFrame(),
        "model_name": "mock_model",
        "metrics_1c": {"key": "value"},
    }
    mock_instance.run.return_value = mock_res

    mock_df_1b = pd.DataFrame(columns=["model"])
    mock_agg.return_value = mock_df_1b

    # Mock scaler
    mock_scaler = mock.MagicMock()

    res = self.orchestrator._run_single_exploration(
        ml_y="lgbm",
        ml_t="lgbm",
        n_folds=3,
        d_col="T1",
        x_cols=["X1"],
        cate_cols=[],
        cate_structure=None,
        gt_col=None,
        df=self.df,
        scaler=mock_scaler,
    )

    # The FULL run result is returned (it is reused as Phase 3 repetition 0),
    # not only `metrics_1c`.
    self.assertIs(res, mock_res)
    self.assertEqual(res["metrics_1c"], {"key": "value"})
    mock_pipeline.assert_called_once()
    mock_instance.run.assert_called_once()
    mock_agg.assert_called_once()
    mock_save.assert_called_once()


class SaturationConfigTest(unittest.TestCase):
  """The ``saturation_config`` rules and schema of the orchestrator."""

  def setUp(self):
    super().setUp()
    self.test_dir = tempfile.mkdtemp()
    self.base_kwargs = dict(
        y_col="Y",
        d_cols=["T1"],
        x_cols_list=[["X1", "X2"]],
        ml_models_y=["lgbm"],
        ml_models_t=["lgbm"],
        n_folds_list=[3],
        output_dir=self.test_dir,
    )

  def tearDown(self):
    super().tearDown()
    shutil.rmtree(self.test_dir)

  def _orch(self, saturation_config, **extra):
    kwargs = dict(self.base_kwargs, **extra)
    return workflow.CausalWorkflowOrchestrator(
        saturation_config=saturation_config, **kwargs
    )

  def test_defaults_keep_the_legacy_path(self):
    """Without a saturation block, Phase 0 must be inert."""
    orch = workflow.CausalWorkflowOrchestrator(**self.base_kwargs)
    self.assertIsNone(orch.sat_family)
    self.assertEqual(orch._alpha_hat, {})
    self.assertTrue(orch.simple_optimization)

  def test_detailed_optimization_without_saturation_raises(self):
    """The saturation-aware optimizer requires a saturation family."""
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(
          optimize=True,
          simple_optimization=False,
          **self.base_kwargs,
      )

  def test_detailed_optimization_with_saturation_is_accepted(self):
    """An explicit simple_optimization=False is kept (never rewritten)."""
    orch = workflow.CausalWorkflowOrchestrator(
        optimize=True,
        simple_optimization=False,
        saturation_config={"saturation": {"family": "power"}},
        **self.base_kwargs,
    )
    self.assertEqual(orch.sat_family, "power")
    self.assertFalse(orch.simple_optimization)
    self.assertEqual(orch.budget_mode, "fixed")
    self.assertTrue(orch.budget_reallocate)

  def test_several_treatments_keep_simple_optimization_false(self):
    """Several treatments do not rewrite simple_optimization at init.

    The per-treatment fallback (and its warning) happens in Phase 4 and is
    exercised end to end by test_workflow_e2e.py.
    """
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      orch = self._orch(
          {"saturation": {"family": "exp"}},
          optimize=True,
          simple_optimization=False,
          d_cols=["T1", "T2"],
          x_cols_list=[["X1"], ["X1"]],
      )
    self.assertFalse(orch.simple_optimization)
    self.assertEqual(len(orch.d_cols), 2)
    self.assertFalse(caught)

  def test_simple_optimization_without_saturation_is_unchanged(self):
    orch = workflow.CausalWorkflowOrchestrator(
        optimize=True, simple_optimization=True, **self.base_kwargs
    )
    self.assertIsNone(orch.sat_family)
    self.assertTrue(orch.optimize)

  def test_unsupported_family_raises(self):
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(
          saturation_config={"saturation": {"family": "hill"}},
          **self.base_kwargs,
      )

  def test_family_is_the_only_required_key(self):
    """Enabling saturation must be a ONE-key change; the rest defaults."""
    orch = workflow.CausalWorkflowOrchestrator(
        optimize=True,
        saturation_config={"saturation": {"family": "exp"}},
        **self.base_kwargs,
    )
    self.assertEqual(orch.sat_family, "exp")
    # Everything else falls back to its documented default.
    self.assertEqual(orch.final_fit, "d_inf")
    self.assertEqual(orch.budget_increment, 0.0)
    self.assertEqual(orch.alpha_selection_cfg, {})
    self.assertEqual(orch.saturation_cfg, {"family": "exp"})

  def test_simple_optimization_is_derived_from_the_family(self):
    """The caller should not have to remember a second flag."""
    with_sat = workflow.CausalWorkflowOrchestrator(
        optimize=True,
        saturation_config={"saturation": {"family": "exp"}},
        **self.base_kwargs,
    )
    self.assertFalse(with_sat.simple_optimization)

    without_sat = workflow.CausalWorkflowOrchestrator(
        optimize=True, **self.base_kwargs
    )
    self.assertTrue(without_sat.simple_optimization)

  def test_explicit_simple_optimization_still_wins(self):
    """An explicit value overrides the derived one, but warns."""
    with self.assertWarns(UserWarning):
      orch = workflow.CausalWorkflowOrchestrator(
          optimize=True,
          simple_optimization=True,
          saturation_config={"saturation": {"family": "exp"}},
          **self.base_kwargs,
      )
    self.assertTrue(orch.simple_optimization)

  def test_full_config_is_read_from_the_single_dict(self):
    """The whole setup is passed as ONE config object."""
    orch = workflow.CausalWorkflowOrchestrator(
        saturation_config={
            "saturation": {
                "family": "exp",
                "grid": {"min": 0.1, "max": 2.0, "num": 7, "scale": "log"},
                "basis_dim_T": 9,
                "ridge": 1e-3,
            },
            "alpha_selection": {
                "sel_fraction": 0.3,
                "n_seeds": 4,
                "k_folds": 3,
                "refine": "none",
                "flatness_ratio": 10.0,
                "t_ref_tolerance": 1.0e-9,
                "fallback_half_saturation_T": None,
                "time_budget": 7,
            },
            "final_fit": {"data": "full_sample"},
            "optimization": {"budget_increment": 0.25, "budget_mode": "fixed",
                             "budget_reallocate": True},
        },
        **self.base_kwargs,
    )
    self.assertEqual(orch.sat_family, "exp")
    self.assertEqual(orch.saturation_cfg["basis_dim_T"], 9)
    self.assertEqual(orch.alpha_selection_cfg["n_seeds"], 4)
    self.assertEqual(orch.final_fit, "full_sample")
    self.assertEqual(orch.budget_increment, 0.25)
    self.assertEqual(orch.budget_mode, "fixed")
    self.assertTrue(orch.budget_reallocate)

  def test_unknown_config_block_raises(self):
    """A typo must fail loudly, not silently skip Phase 0."""
    with self.assertRaises(ValueError) as ctx:
      workflow.CausalWorkflowOrchestrator(
          saturation_config={"saturaton": {"family": "exp"}}, **self.base_kwargs
      )
    self.assertIn("saturaton", str(ctx.exception))

  def test_unknown_config_key_raises(self):
    for block, bad in (
        ("saturation", {"family": "exp", "basis_dim": 9}),
        ("alpha_selection", {"nseeds": 4}),
        ("final_fit", {"dataset": "d_inf"}),
        ("optimization", {"budget": 0.1}),
    ):
      with self.assertRaises(ValueError, msg=block):
        workflow.CausalWorkflowOrchestrator(
            saturation_config={block: bad}, **self.base_kwargs
        )

  def test_unknown_grid_key_raises(self):
    config = {"saturation": {"family": "exp", "grid": {"lo": 0.1}}}
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(
          saturation_config=config,
          **self.base_kwargs,
      )

  def test_non_dict_config_block_raises(self):
    with self.assertRaises(TypeError):
      workflow.CausalWorkflowOrchestrator(
          saturation_config={"saturation": "exp"}, **self.base_kwargs
      )

  def test_config_does_not_mutate_the_callers_dict(self):
    """The caller's config object must never be modified in place."""
    cfg = {"saturation": {"family": "exp"}}
    snapshot = copy.deepcopy(cfg)
    workflow.CausalWorkflowOrchestrator(
        saturation_config=cfg, **self.base_kwargs
    )
    self.assertEqual(cfg, snapshot)

  def test_invalid_final_fit_raises(self):
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(
          saturation_config={"final_fit": {"data": "d_sel"}}, **self.base_kwargs
      )

  def test_budget_increment_below_minus_one_raises(self):
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(
          saturation_config={"optimization": {"budget_increment": -1.5}},
          **self.base_kwargs,
      )

  def test_family_resolution(self):
    self.assertIsNone(self._orch(None).sat_family)
    self.assertEqual(self._orch({"saturation": {}}).sat_family, "tanh")
    self.assertEqual(
        self._orch({"saturation": {"grid": {"num": 9}}}).sat_family, "tanh"
    )
    self.assertIsNone(self._orch({"saturation": {"family": None}}).sat_family)
    self.assertEqual(
        self._orch({"saturation": {"family": "exp"}}).sat_family, "exp"
    )
    self.assertEqual(saturation.DEFAULT_FAMILY, "tanh")
    self.assertIn("tanh", saturation.SUPPORTED_FAMILIES)

  def test_new_config_keys_are_accepted(self):
    """All new saturation and alpha_selection config keys pass validation."""
    orch = self._orch({
        "saturation": {
            "family": "tanh",
            "grid": {"mode": "auto", "c_min": 0.25, "c_max": 4.0, "num": 25,
                     "max_extensions": 2},
            "basis_dim_T": "auto",
            "basis_tol": 1e-3,
            "basis_dim_range": [6, 20],
        },
        "alpha_selection": {
            "linear_test_k": 2.0,
            "flatness_ratio": 10.0,
            "t_ref_tolerance": 1.0e-9,
            "fallback_half_saturation_T": None,
            "output_dir": "step0_saturation",
            "learners": {"learner_selection": False,
                         "small_sample_threshold": 2000},
        },
    })
    self.assertEqual(orch.sat_family, "tanh")

  def test_bad_new_keys_are_rejected(self):
    with self.assertRaises(ValueError):
      self._orch({"saturation": {"grid": {"c_mni": 0.2}}})
    with self.assertRaises(ValueError):
      self._orch({"alpha_selection": {"learners": {"y_modle": {}}}})
    with self.assertRaises(ValueError):
      self._orch({"saturation": {"grid": {"mode": "optuna"}}})

  def test_alpha_selection_keys_accepted(self):
    """The alpha_selection keys pass config validation."""
    orch = self._orch({
        "saturation": {"family": "tanh"},
        "alpha_selection": {
            "flatness_ratio": 10.0,
            "t_ref_tolerance": 1.0e-9,
            "fallback_half_saturation_T": None,
            "linear_test_k": 1.0,
        },
    })
    self.assertEqual(orch.sat_family, "tanh")
    self._orch({
        "saturation": {"family": "tanh"},
        "alpha_selection": {"fallback_half_saturation_T": 12.5},
    })

  def test_retired_keys_rejected(self):
    """Abolished alpha_selection keys are rejected with ValueError."""
    for key in ("se_" + "type", "flatness_" + "threshold",
                "dispersion_" + "threshold", "resid_ratio_" + "threshold",
                "fallback_" + "alpha"):
      with self.assertRaises(ValueError, msg=key):
        self._orch({"alpha_selection": {key: 1}})

  def test_out_of_range_values_rejected(self):
    """Out-of-range values for the new keys are rejected with ValueError."""
    with self.assertRaises(ValueError):
      self._orch({"alpha_selection": {"flatness_ratio": 0.5}})
    with self.assertRaises(ValueError):
      self._orch({"alpha_selection": {"t_ref_tolerance": 0.0}})
    with self.assertRaises(ValueError):
      self._orch({"alpha_selection": {"fallback_half_saturation_T": -1.0}})


class OptimizationSettingsTest(unittest.TestCase):
  """Validation and defaults of the optimization settings at init."""

  def _kwargs(self, **extra):
    kwargs = dict(
        y_col="Y",
        d_cols=["T1"],
        x_cols_list=[["X1"]],
        ml_models_y=["rf"],
        ml_models_t=["rf"],
        n_folds_list=[2],
        output_dir="/tmp/unused_k17",
    )
    kwargs.update(extra)
    return kwargs

  def test_negative_threshold_raises(self):
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(
          opt_threshold_roi=-0.5, **self._kwargs()
      )

  def test_roi_target_needs_a_positive_threshold(self):
    """budget_mode='roi_target' rejects opt_threshold_roi=0 and accepts > 0."""
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(
          opt_threshold_roi=0.0,
          saturation_config={
              "saturation": {"family": "tanh"},
              "optimization": {"budget_mode": "roi_target"},
          },
          **self._kwargs(),
      )
    # Omitting opt_threshold_roi uses DEFAULT_THRESHOLD_ROI = 1.0 (> 0), so
    # roi_target works out of the box without extra parameters.
    orch_default = workflow.CausalWorkflowOrchestrator(
        saturation_config={
            "saturation": {"family": "tanh"},
            "optimization": {"budget_mode": "roi_target"},
        },
        **self._kwargs(),
    )
    self.assertEqual(orch_default.budget_mode, "roi_target")
    self.assertEqual(
        orch_default.opt_threshold_roi, workflow.DEFAULT_THRESHOLD_ROI
    )
    self.assertTrue(orch_default.budget_reallocate)

    orch = workflow.CausalWorkflowOrchestrator(
        opt_threshold_roi=1.5,
        saturation_config={
            "saturation": {"family": "tanh"},
            "optimization": {
                "budget_mode": "roi_target",
                "budget_reallocate": False,
            },
        },
        **self._kwargs(),
    )
    self.assertEqual(orch.budget_mode, "roi_target")
    self.assertEqual(orch.opt_threshold_roi, 1.5)
    self.assertFalse(orch.budget_reallocate)

  def test_cap_quantile_and_reallocate_within_settings(self):
    """Defaults (1.0 / "all"), parsing and validation of the two new keys."""
    orch = workflow.CausalWorkflowOrchestrator(
        optimize=True,
        saturation_config={"saturation": {"family": "tanh"}},
        **self._kwargs(),
    )
    self.assertEqual(orch.cap_quantile, 1.0)
    self.assertEqual(orch.reallocate_within, "all")
    orch = workflow.CausalWorkflowOrchestrator(
        optimize=True,
        saturation_config={
            "saturation": {"family": "tanh"},
            "optimization": {"cap_quantile": 0.95,
                             "reallocate_within": "Date"},
        },
        **self._kwargs(),
    )
    self.assertEqual(orch.cap_quantile, 0.95)
    self.assertEqual(orch.reallocate_within, "date")
    # "geo" / "item" group the rows by geo_col / item_col and need it.
    for scope in ("geo", "item"):
      with self.subTest(scope=scope):
        config = {
            "saturation": {"family": "tanh"},
            "optimization": {"reallocate_within": scope.capitalize()},
        }
        orch = workflow.CausalWorkflowOrchestrator(
            optimize=True,
            saturation_config=config,
            **self._kwargs(**{f"{scope}_col": scope}),
        )
        self.assertEqual(orch.reallocate_within, scope)
        with self.assertRaisesRegex(ValueError, f"needs {scope}_col"):
          workflow.CausalWorkflowOrchestrator(
              optimize=True, saturation_config=config, **self._kwargs()
          )
    for bad in ({"cap_quantile": 0.0}, {"cap_quantile": 1.5},
                {"cap_quantile": "0.9"}, {"cap_quantile": True},
                {"reallocate_within": "week"}, {"cap_quantil": 0.9}):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          workflow.CausalWorkflowOrchestrator(
              optimize=True,
              saturation_config={
                  "saturation": {"family": "tanh"},
                  "optimization": bad,
              },
              **self._kwargs(),
          )

  def test_threshold_roi_type_setting(self):
    """Default "average", case-insensitive parsing and validation."""
    # Without a saturation_config the attribute carries the default too.
    orch = workflow.CausalWorkflowOrchestrator(**self._kwargs())
    self.assertEqual(orch.threshold_roi_type, "average")
    for given, want in (
        (None, "average"),
        ("average", "average"),
        ("marginal", "marginal"),
        (" Marginal ", "marginal"),
    ):
      with self.subTest(given=given):
        orch = workflow.CausalWorkflowOrchestrator(
            optimize=True,
            saturation_config={
                "saturation": {"family": "tanh"},
                "optimization": {"threshold_roi_type": given},
            },
            **self._kwargs(),
        )
        self.assertEqual(orch.threshold_roi_type, want)
    for bad in (
        {"threshold_roi_type": "median"},
        {"threshold_roi_type": True},
        {"threshold_roi_typ": "marginal"},
    ):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          workflow.CausalWorkflowOrchestrator(
              optimize=True,
              saturation_config={
                  "saturation": {"family": "tanh"},
                  "optimization": bad,
              },
              **self._kwargs(),
          )

  def test_treatment_lag_warning(self):
    """A <d_col>_l<p> covariate triggers the no-carryover warning."""
    orch = workflow.CausalWorkflowOrchestrator(
        optimize=True,
        saturation_config={"saturation": {"family": "tanh"}},
        **self._kwargs(x_cols_list=[["X1", "T1_l1", "T1_l2", "T1_lag"]]),
    )
    self.assertEqual(
        orch.treatment_lag_covariates(), {"T1": ["T1_l1", "T1_l2"]}
    )
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      orch._warn_treatment_lag_covariates()  # pylint: disable=protected-access
    self.assertEqual(len(caught), 1)
    self.assertIn("no carryover", str(caught[0].message))
    self.assertIn("T1_l1", str(caught[0].message))
    # Lags in covariates_for_cate count too.
    orch_cate = workflow.CausalWorkflowOrchestrator(
        optimize=True,
        saturation_config={"saturation": {"family": "tanh"}},
        covariates_for_cate_list=[["T1_l3"]],
        **self._kwargs(x_cols_list=[["X1", "T1_l3"]]),
    )
    self.assertEqual(orch_cate.treatment_lag_covariates(), {"T1": ["T1_l3"]})
    # No lag, or the linear / simple path: silent.
    orch_plain = workflow.CausalWorkflowOrchestrator(
        optimize=True,
        saturation_config={"saturation": {"family": "tanh"}},
        **self._kwargs(),
    )
    self.assertEqual(orch_plain.treatment_lag_covariates(), {})
    orch_linear = workflow.CausalWorkflowOrchestrator(
        **self._kwargs(x_cols_list=[["X1", "T1_l1"]])
    )
    with warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      orch_plain._warn_treatment_lag_covariates()  # pylint: disable=protected-access
      orch_linear._warn_treatment_lag_covariates()  # pylint: disable=protected-access
    self.assertEqual(len(caught), 0)

  def test_treatment_lag_warning_comes_before_the_price_step(self):
    """The lag of a `price` treatment is found under the name it was given.

    The price step renames the treatment `T1` to `T1_gap`; from then on the
    covariate `T1_l1` no longer reads as a lag of the treatment.  The warning
    is therefore given at the start of the run, before that step.
    """
    orch = workflow.CausalWorkflowOrchestrator(
        optimize=True,
        saturation_config={"saturation": {"family": "tanh"}},
        treatment_types={"T1": "price"},
        sales_col="Y",
        **self._kwargs(x_cols_list=[["X1", "T1_l1"]]),
    )
    df = pd.DataFrame({
        "Y": [10.0, 12.0, 11.0, 13.0],
        "T1": [100.0, 90.0, 95.0, 100.0],
        "T1_l1": [100.0, 100.0, 90.0, 95.0],
        "X1": [1.0, 2.0, 3.0, 4.0],
    })
    scaler = scalers.CausalDataScaler(standardize_cols=["X1"])
    # The run is stopped at the price step: the warning must be out by then.
    with mock.patch.object(
        orch, "_apply_price_treatments", side_effect=_StopAtPriceStepError
    ), warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      with self.assertRaises(_StopAtPriceStepError):
        orch.run_full_pipeline(df=df, scaler=scaler)
    messages = [
        str(w.message) for w in caught if "no carryover" in str(w.message)
    ]
    self.assertEqual(len(messages), 1)
    self.assertIn("T1: ['T1_l1']", messages[0])

  def test_threshold_roi_default_is_one_for_every_path(self):
    """opt_threshold_roi defaults to 1.0 regardless of optimizer mode."""
    # Linear / simple_optimization=True path (no saturation_config).
    orch_linear = workflow.CausalWorkflowOrchestrator(**self._kwargs())
    self.assertTrue(orch_linear.simple_optimization)
    self.assertEqual(orch_linear.opt_threshold_roi, 1.0)
    self.assertTrue(orch_linear.budget_reallocate)

    # Saturation-aware path (family set, simple_optimization derived False).
    orch_sat = workflow.CausalWorkflowOrchestrator(
        optimize=True,
        saturation_config={"saturation": {"family": "tanh"}},
        **self._kwargs(),
    )
    self.assertFalse(orch_sat.simple_optimization)
    self.assertEqual(orch_sat.opt_threshold_roi, 1.0)
    self.assertTrue(orch_sat.budget_reallocate)

    # Explicit simple_optimization=True with a saturation family.
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", UserWarning)
      orch_simple = workflow.CausalWorkflowOrchestrator(
          optimize=True,
          simple_optimization=True,
          saturation_config={"saturation": {"family": "tanh"}},
          **self._kwargs(),
      )
    self.assertTrue(orch_simple.simple_optimization)
    self.assertEqual(orch_simple.opt_threshold_roi, 1.0)

    # An explicit value (including 0.0 for fixed mode) is respected.
    orch_zero = workflow.CausalWorkflowOrchestrator(
        opt_threshold_roi=0.0,
        saturation_config={"saturation": {"family": "tanh"}},
        **self._kwargs(),
    )
    self.assertEqual(orch_zero.opt_threshold_roi, 0.0)

  def test_budget_reallocate_defaults_to_true(self):
    """budget_reallocate defaults to True; False is read from the block."""
    orch = workflow.CausalWorkflowOrchestrator(
        saturation_config={"saturation": {"family": "exp"}},
        **self._kwargs(),
    )
    self.assertTrue(orch.budget_reallocate)

    orch_false = workflow.CausalWorkflowOrchestrator(
        saturation_config={
            "saturation": {"family": "exp"},
            "optimization": {"budget_reallocate": False},
        },
        **self._kwargs(),
    )
    self.assertFalse(orch_false.budget_reallocate)

  def test_bad_optimization_keys_and_values(self):
    """Rejects unknown optimization keys and invalid mode/reallocate values."""
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(
          saturation_config={"optimization": {"budget_mode": "greedy"}},
          **self._kwargs(),
      )
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(
          saturation_config={"optimization": {"budget_reallocate": "yes"}},
          **self._kwargs(),
      )
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(
          saturation_config={"optimization": {"roi_" + "threshold": 1.0}},
          **self._kwargs(),
      )

  def test_opt_geos_and_items(self):
    """Validates opt_geos and opt_items checks and normalization."""
    with self.assertRaises(ValueError):
      workflow.CausalWorkflowOrchestrator(opt_geos=["G0"], **self._kwargs())
    with self.assertRaises(TypeError):
      workflow.CausalWorkflowOrchestrator(
          opt_geos="G0", geo_col="geo", **self._kwargs()
      )
    orch = workflow.CausalWorkflowOrchestrator(
        opt_geos=["G0"],
        opt_items=("I1",),
        geo_col="geo",
        item_col="item",
        **self._kwargs(),
    )
    self.assertEqual(orch.opt_geos, ["G0"])
    self.assertEqual(orch.opt_items, ["I1"])
    none = workflow.CausalWorkflowOrchestrator(geo_col="geo", **self._kwargs())
    self.assertIsNone(none.opt_geos)
    self.assertIsNone(none.opt_items)


class GrossMarginSettingsTest(unittest.TestCase):
  """The threshold and the gross margin, the defaults by type, the cost."""

  # pylint: disable=protected-access

  def _orch(self, ttype="spend", **extra):
    """An orchestrator with one treatment `T1` of type `ttype`."""
    kwargs = dict(
        y_col="Y",
        d_cols=["T1"],
        x_cols_list=[["X1"]],
        ml_models_y=["rf"],
        ml_models_t=["rf"],
        n_folds_list=[2],
        output_dir="/tmp/unused_gross_margin",
        optimize=True,
        saturation_config={"saturation": {"family": "tanh"}},
    )
    if ttype != "spend":
      kwargs.update(
          treatment_types={"T1": ttype},
          treatment_spend_cols={"T1": "C1"},
          sales_col="Y",
      )
    kwargs.update(extra)
    return workflow.CausalWorkflowOrchestrator(**kwargs)

  def _frame(self, n=12):
    rate = np.linspace(0.0, 0.33, n)
    sales = np.linspace(100.0, 210.0, n)
    return pd.DataFrame({
        "Y": sales,
        "T1": rate,
        "C1": sales * rate / (1.0 - rate),
        "X1": np.arange(n, dtype=float),
        "margin": np.where(np.arange(n) % 2 == 0, 0.25, 0.5),
        "roi_floor": np.where(np.arange(n) % 2 == 0, 3.0, 1.0),
        "bench": 100.0,
        "revenue": sales * 2.0,
    })

  def test_defaults_follow_the_treatment_type(self):
    """The defaults of budget_mode and threshold_roi_type follow the type.

    spend / impressions: fixed, average; price / percentage: roi_target,
    marginal.  A value from the caller wins.
    """
    for ttype, mode, roi_type in (
        ("spend", "fixed", "average"),
        ("impressions", "fixed", "average"),
        ("price", "roi_target", "marginal"),
        ("percentage", "roi_target", "marginal"),
    ):
      with self.subTest(treatment_type=ttype):
        orch = self._orch(ttype)
        self.assertFalse(orch.simple_optimization)
        self.assertEqual(orch.budget_mode, mode)
        self.assertEqual(orch.threshold_roi_type, roi_type)
        self.assertFalse(orch.budget_mode_given)
        self.assertFalse(orch.threshold_roi_type_given)
        self.assertEqual(orch.opt_threshold_roi, 1.0)
        self.assertEqual(orch.opt_threshold_roi_source, "default")
        given = self._orch(
            ttype,
            saturation_config={
                "saturation": {"family": "tanh"},
                "optimization": {
                    "budget_mode": "fixed",
                    "threshold_roi_type": "average",
                },
            },
        )
        self.assertEqual(given.budget_mode, "fixed")
        self.assertEqual(given.threshold_roi_type, "average")
        self.assertTrue(given.budget_mode_given)
        self.assertTrue(given.threshold_roi_type_given)
    # A threshold given directly is recorded as such.
    orch = self._orch(opt_threshold_roi=2.0)
    self.assertEqual(orch.opt_threshold_roi_source, "opt_threshold_roi")

  def test_roi_target_default_needs_a_positive_threshold(self):
    """The roi_target default of a discount rejects r = 0 where it runs."""
    with self.assertRaisesRegex(ValueError, "default budget_mode"):
      self._orch("percentage", opt_threshold_roi=0.0)
    # With budget_mode = "fixed", or with the simple optimizer (which has no
    # budget_mode), a threshold of 0 keeps working.
    orch = self._orch(
        "percentage",
        opt_threshold_roi=0.0,
        saturation_config={
            "saturation": {"family": "tanh"},
            "optimization": {"budget_mode": "fixed"},
        },
    )
    self.assertEqual(orch.opt_threshold_roi, 0.0)
    orch = self._orch(
        "percentage", opt_threshold_roi=0.0, saturation_config=None
    )
    self.assertTrue(orch.simple_optimization)
    self.assertEqual(orch.opt_threshold_roi, 0.0)

  def test_gross_margin_gives_the_threshold(self):
    """r = 1 / m outside the sales, (1 - m) / m for a discount."""
    for ttype, threshold, formula in (
        ("spend", 2.5, "1 / m"),
        ("impressions", 2.5, "1 / m"),
        ("price", 1.5, "(1 - m) / m"),
        ("percentage", 1.5, "(1 - m) / m"),
    ):
      with self.subTest(treatment_type=ttype):
        orch = self._orch(ttype, opt_gross_margin=0.4)
        self.assertAlmostEqual(orch.opt_threshold_roi, threshold)
        self.assertEqual(orch.opt_gross_margin, 0.4)
        self.assertIsNone(orch.opt_gross_margin_col)
        self.assertEqual(orch.opt_threshold_roi_source, "opt_gross_margin")
        self.assertEqual(orch.opt_threshold_roi_formula, formula)
        # A margin makes the threshold the break-even point of the last unit
        # of cost: "marginal" unless the caller chose the type.
        self.assertEqual(orch.threshold_roi_type, "marginal")
        self.assertFalse(orch.threshold_roi_type_given)
        average = self._orch(
            ttype,
            opt_gross_margin=0.4,
            saturation_config={
                "saturation": {"family": "tanh"},
                "optimization": {"threshold_roi_type": "average"},
            },
        )
        self.assertEqual(average.threshold_roi_type, "average")
        self.assertAlmostEqual(average.opt_threshold_roi, threshold)
        threshold_roi, margin, record = orch._threshold_roi_for(
            "T1", self._frame()
        )
        self.assertAlmostEqual(threshold_roi, threshold)
        self.assertEqual(margin, 0.4)
        self.assertEqual(
            record,
            {
                "source": "opt_gross_margin",
                "formula": formula,
                "threshold_roi_column": None,
                "gross_margin_column": None,
            },
        )
    # The simple optimizer uses the same threshold.
    simple = self._orch(opt_gross_margin=0.4, saturation_config=None)
    self.assertTrue(simple.simple_optimization)
    self.assertAlmostEqual(simple.opt_threshold_roi, 2.5)
    # Without a margin the threshold is passed on as given.
    threshold_roi, margin, record = self._orch(
        opt_threshold_roi=1.8
    )._threshold_roi_for("T1", self._frame())
    self.assertEqual((threshold_roi, margin), (1.8, None))
    self.assertEqual(record["source"], "opt_threshold_roi")
    self.assertIsNone(record["formula"])

  def test_gross_margin_validation(self):
    """Either the margin or the threshold; the margin with 0 < m < 1."""
    with self.assertRaisesRegex(ValueError, "both given"):
      self._orch(opt_gross_margin=0.4, opt_threshold_roi=2.5)
    # A margin of 0 or less, or of 1 (100%) or more, is not a gross margin of
    # a business; it is rejected for every treatment type and budget_mode.
    for bad in (
        0.0, -0.1, 1, 1.0, 1.5, float("nan"), float("inf"), True, [0.5], ""
    ):
      for ttype in ("spend", "percentage"):
        with self.subTest(opt_gross_margin=bad, treatment_type=ttype):
          with self.assertRaisesRegex(
              ValueError, "greater than 0 and less than 1"
          ):
            self._orch(ttype, opt_gross_margin=bad)
    with self.assertRaisesRegex(ValueError, "greater than 0 and less than 1"):
      self._orch(
          "percentage",
          opt_gross_margin=1.0,
          saturation_config={
              "saturation": {"family": "tanh"},
              "optimization": {"budget_mode": "fixed"},
          },
      )

  def test_gross_margin_gives_one_threshold_per_treatment(self):
    """Each treatment gets the threshold of the formula of its own type."""

    def two_treatments(**extra):
      kwargs = dict(
          y_col="Y",
          d_cols=["T1", "T2"],
          x_cols_list=[["X1"], ["X1"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir="/tmp/unused_gross_margin",
          treatment_types={"T2": "percentage"},
          treatment_spend_cols={"T2": "C1"},
          sales_col="Y",
      )
      kwargs.update(extra)
      return workflow.CausalWorkflowOrchestrator(**kwargs)

    # `T1` is spend (r = 1 / m), `T2` a percentage (r = (1 - m) / m).
    orch = two_treatments(opt_gross_margin=0.4)
    by_treatment = orch.threshold_roi_by_treatment()
    self.assertEqual(list(by_treatment), ["T1", "T2"])
    self.assertAlmostEqual(by_treatment["T1"], 2.5)
    self.assertAlmostEqual(by_treatment["T2"], 1.5)
    # No single number or formula holds for both treatments.
    self.assertIsNone(orch.opt_threshold_roi)
    self.assertIsNone(orch.opt_threshold_roi_formula)
    # Phase 4 uses the same values.
    df = self._frame()
    for d_col in ("T1", "T2"):
      self.assertEqual(
          orch._threshold_roi_for(d_col, df)[0], by_treatment[d_col]
      )
    # Two treatments of one type share the number and the formula.
    same = two_treatments(
        opt_gross_margin=0.4,
        treatment_types={"T1": "percentage", "T2": "percentage"},
        treatment_spend_cols={"T1": "C1", "T2": "C1"},
    )
    self.assertAlmostEqual(same.opt_threshold_roi, 1.5)
    self.assertEqual(same.opt_threshold_roi_formula, "(1 - m) / m")
    # A threshold given directly holds for every treatment.
    given = two_treatments(opt_threshold_roi=1.8)
    self.assertEqual(given.threshold_roi_by_treatment(), {"T1": 1.8, "T2": 1.8})
    self.assertEqual(given.opt_threshold_roi, 1.8)
    self.assertIsNone(given.opt_threshold_roi_formula)
    # A gross margin column: one threshold per row, so no number.
    column = two_treatments(opt_gross_margin="margin")
    self.assertEqual(
        column.threshold_roi_by_treatment(), {"T1": None, "T2": None}
    )
    self.assertIsNone(column.opt_threshold_roi)

  def test_gross_margin_column(self):
    """One margin per row, for every budget_mode; the values are checked."""
    df = self._frame()
    orch = self._orch("percentage", opt_gross_margin="margin")
    self.assertEqual(orch.opt_gross_margin_col, "margin")
    self.assertEqual(orch.opt_gross_margin, "margin")
    self.assertIsNone(orch.opt_threshold_roi_col)
    self.assertIsNone(orch.opt_threshold_roi)
    self.assertEqual(orch.budget_mode, "roi_target")
    self.assertEqual(orch.threshold_roi_type, "marginal")
    orch._validate_columns(df)
    orch._validate_threshold_columns(df)
    threshold_roi, margin, record = orch._threshold_roi_for("T1", df)
    np.testing.assert_allclose(margin, df["margin"])
    np.testing.assert_allclose(threshold_roi, (1 - margin) / margin)
    self.assertEqual(record["gross_margin_column"], "margin")
    self.assertIsNone(record["threshold_roi_column"])
    self.assertEqual(record["formula"], "(1 - m) / m")
    self.assertEqual(
        orch._threshold_text(threshold_roi), "per row (median 2)"
    )
    # A missing column is reported with the parameter name.
    with self.assertRaisesRegex(ValueError, "opt_gross_margin"):
      orch._validate_columns(df.drop(columns=["margin"]))
    # A value of 0 or less, of 1 or more, missing or not numeric.
    for bad in (0.0, -0.2, 1.0, 1.5, np.nan, "x"):
      with self.subTest(value=bad):
        broken = df.copy()
        broken["margin"] = broken["margin"].astype(object)
        broken.loc[3, "margin"] = bad
        with self.assertRaisesRegex(
            ValueError,
            "opt_gross_margin = 'margin': 1 of 12 row.s. hold no gross margin",
        ):
          orch._validate_threshold_columns(broken)
    # A fixed budget (the default of a spend treatment), roi_target and the
    # simple optimizer all accept a column.
    spend = self._orch(opt_gross_margin="margin")
    self.assertEqual(spend.budget_mode, "fixed")
    np.testing.assert_allclose(
        spend._threshold_roi_for("T1", df)[0], 1 / df["margin"]
    )
    target = self._orch(
        opt_gross_margin="margin",
        saturation_config={
            "saturation": {"family": "tanh"},
            "optimization": {"budget_mode": "roi_target"},
        },
    )
    self.assertEqual(target.opt_gross_margin_col, "margin")
    simple = self._orch(opt_gross_margin="margin", saturation_config=None)
    self.assertEqual(simple.opt_gross_margin_col, "margin")

  def test_threshold_column(self):
    """One threshold per row, for every budget_mode; the values are checked."""
    df = self._frame()
    for ttype, mode in (("spend", "fixed"), ("percentage", "roi_target")):
      with self.subTest(treatment_type=ttype):
        orch = self._orch(ttype, opt_threshold_roi="roi_floor")
        self.assertEqual(orch.opt_threshold_roi_col, "roi_floor")
        self.assertEqual(orch.opt_threshold_roi_source, "opt_threshold_roi")
        self.assertEqual(orch.budget_mode, mode)
        # No single number holds for the run or for a treatment.
        self.assertIsNone(orch.opt_threshold_roi)
        self.assertEqual(orch.threshold_roi_by_treatment(), {"T1": None})
        self.assertIsNone(orch.opt_threshold_roi_formula)
        self.assertIsNone(orch.opt_gross_margin)
        orch._validate_columns(df)
        orch._validate_threshold_columns(df)
        threshold_roi, margin, record = orch._threshold_roi_for("T1", df)
        np.testing.assert_array_equal(threshold_roi, df["roi_floor"])
        self.assertIsNone(margin)
        self.assertEqual(
            record,
            {
                "source": "opt_threshold_roi",
                "formula": None,
                "threshold_roi_column": "roi_floor",
                "gross_margin_column": None,
            },
        )
    # `margin` holds the gross margins of these thresholds for a discount (r
    # = (1 - m) / m: 25% <-> 3, 50% <-> 1): both columns give the same
    # thresholds.
    np.testing.assert_allclose(
        self._orch("percentage", opt_gross_margin="margin")._threshold_roi_for(
            "T1", df
        )[0],
        df["roi_floor"],
    )
    orch = self._orch(opt_threshold_roi="roi_floor")
    # A missing column is reported with the parameter name.
    with self.assertRaisesRegex(ValueError, "opt_threshold_roi"):
      orch._validate_columns(df.drop(columns=["roi_floor"]))
    # A value of 0 or less, missing, infinite or not numeric.  A threshold of
    # 0 ("no requirement") is a setting of the whole run: the number 0.
    for bad in (0.0, -0.5, np.nan, np.inf, "x"):
      with self.subTest(value=bad):
        broken = df.copy()
        broken["roi_floor"] = broken["roi_floor"].astype(object)
        broken.loc[3, "roi_floor"] = bad
        with self.assertRaisesRegex(
            ValueError,
            "opt_threshold_roi = 'roi_floor': 1 of 12 row.s. hold no ROI"
            " threshold greater than 0",
        ):
          orch._validate_threshold_columns(broken)
    # The simple optimizer accepts a column as well.
    simple = self._orch(opt_threshold_roi="roi_floor", saturation_config=None)
    self.assertEqual(simple.opt_threshold_roi_col, "roi_floor")
    # A threshold is a number that is 0 or more, or the name of a column.
    for bad in ("", True, [1.0], -0.5, float("nan"), float("inf")):
      with self.subTest(opt_threshold_roi=bad):
        with self.assertRaisesRegex(
            ValueError, "a number that is 0 or more .*, or the name of a column"
        ):
          self._orch(opt_threshold_roi=bad)
    # A threshold column and a gross margin are two sources of one number.
    with self.assertRaisesRegex(ValueError, "both given"):
      self._orch(opt_threshold_roi="roi_floor", opt_gross_margin=0.4)

  def test_run_full_pipeline_checks_the_threshold_column_before_any_work(self):
    """A row without an ROI threshold stops the run before Phase 0."""
    df = self._frame()
    df.loc[3, "roi_floor"] = 0.0
    orch = self._orch(opt_threshold_roi="roi_floor")
    scaler = scalers.CausalDataScaler(standardize_cols=["X1"])
    buffer = io.StringIO()
    with mock.patch.object(
        orch,
        "_run_phase0",
        side_effect=AssertionError("The run went on to Phase 0."),
    ), contextlib.redirect_stdout(buffer):
      with self.assertRaisesRegex(
          ValueError,
          "opt_threshold_roi = 'roi_floor': 1 of 12 row.s. hold no ROI"
          " threshold greater than 0",
      ):
        orch.run_full_pipeline(df=df, scaler=scaler)
    self.assertNotIn("Starting DML Pipeline", buffer.getvalue())

  def test_cost_function_selection(self):
    """The cost function follows the treatment type and the cost column."""
    df = self._frame()

    def cost_for(orch, frame=df):
      return orch._cost_function_for("T1", frame)

    # spend: the treatment is the money.
    info = cost_for(self._orch())
    self.assertEqual(info["cost_function"], "treatment")
    # impressions: always the unit cost of the row.
    info = cost_for(self._orch("impressions"))
    self.assertEqual(info["cost_function"], "fixed_unit_cost")
    self.assertEqual(info["cost_column"], "C1")
    self.assertIsNone(info["n_rows_cost_formula_checked"])
    # percentage: the cost column equals sales * d / (1 - d) on every row.
    info = cost_for(self._orch("percentage"))
    self.assertEqual(info["cost_function"], "sales_coupled")
    self.assertIsNone(info["cost_scale_col"])
    self.assertEqual(info["n_rows_cost_formula_checked"], 12)
    self.assertEqual(info["n_rows_cost_formula_match"], 12)
    self.assertIn("on all 12 rows", info["cost_function_reason"])
    # One row that differs (a coupon, a rounded amount): the unit cost.
    other = df.copy()
    other.loc[5, "C1"] *= 0.5
    info = cost_for(self._orch("percentage"), other)
    self.assertEqual(info["cost_function"], "fixed_unit_cost")
    self.assertEqual(info["n_rows_cost_formula_match"], 11)
    self.assertIn("on 11 of 12 rows", info["cost_function_reason"])
    # The cost follows the sales through the outcome: y_col must be sales_col.
    info = cost_for(self._orch("percentage", sales_col="revenue"))
    self.assertEqual(info["cost_function"], "fixed_unit_cost")
    # Only the row without a discount (and without a cost) matches.
    self.assertEqual(info["n_rows_cost_formula_match"], 1)
    matching = df.copy()
    matching["C1"] = matching["revenue"] * matching["T1"] / (1 - matching["T1"])
    info = cost_for(self._orch("percentage", sales_col="revenue"), matching)
    self.assertEqual(info["cost_function"], "fixed_unit_cost")
    self.assertEqual(info["n_rows_cost_formula_match"], 12)
    self.assertEqual(
        info["cost_function_reason"], "the outcome is not sales_col"
    )
    # A lagged discount (`T1_l1`): its cost was paid in an earlier period, so
    # the unit cost applies although the cost column follows the sales on
    # every row.
    orch = self._orch(
        "percentage",
        d_cols=["T1_l1"],
        treatment_types={"T1_l1": "percentage"},
        treatment_spend_cols={"T1_l1": "C1"},
    )
    info = orch._cost_function_for(
        "T1_l1", df.rename(columns={"T1": "T1_l1"})
    )
    self.assertEqual(info["cost_function"], "fixed_unit_cost")
    self.assertEqual(info["n_rows_cost_formula_match"], 12)
    self.assertEqual(info["cost_function_reason"], "a lagged treatment")
    # price: sales-coupled when the pipeline built the cost itself.
    for record, want, scale_col in (
        ({"cost_source": "auto", "lag": 0, "benchmark_column": "bench"},
         "sales_coupled", "bench"),
        ({"cost_source": "user", "lag": 0, "benchmark_column": "bench"},
         "fixed_unit_cost", None),
        ({"cost_source": "auto", "lag": 1, "benchmark_column": "bench"},
         "fixed_unit_cost", None),
        ({"cost_source": "auto", "lag": 0, "benchmark_column": "missing"},
         "fixed_unit_cost", None),
        ({}, "fixed_unit_cost", None),
    ):
      with self.subTest(record=record):
        orch = self._orch("price")
        orch._price_benchmark_records = {"T1": record}
        info = cost_for(orch)
        self.assertEqual(info["cost_function"], want)
        self.assertEqual(info["cost_scale_col"], scale_col)
    orch = self._orch("price", sales_col="revenue")
    orch._price_benchmark_records = {
        "T1": {"cost_source": "auto", "lag": 0, "benchmark_column": "bench"}
    }
    self.assertEqual(cost_for(orch)["cost_function"], "fixed_unit_cost")


class HparamPolicyArgumentTest(unittest.TestCase):
  """``hparam_policy`` defaults to "global"; invalid values raise."""

  def _kwargs(self, **extra):
    base = dict(
        y_col="Y",
        d_cols=["T"],
        x_cols_list=[["X"]],
        ml_models_y=["rf"],
        ml_models_t=["rf"],
        n_folds_list=[3],
        output_dir="/tmp/unused",
    )
    base.update(extra)
    return base

  def test_default_is_global(self):
    orch = workflow.CausalWorkflowOrchestrator(**self._kwargs())
    self.assertEqual(orch.hparam_policy, "global")

  def test_per_fold_is_accepted(self):
    orch = workflow.CausalWorkflowOrchestrator(
        **self._kwargs(hparam_policy="per_fold")
    )
    self.assertEqual(orch.hparam_policy, "per_fold")

  def test_invalid_value_raises_at_init(self):
    for bad in ("Global", "perfold", "", None, 1):
      with self.subTest(value=bad):
        with self.assertRaises(ValueError):
          workflow.CausalWorkflowOrchestrator(
              **self._kwargs(hparam_policy=bad)
          )


class WorkersThreadsTest(unittest.TestCase):
  """``W = min(N_task, n_cores)``, ``h = n_cores // W``.

  The parallel plan ``(W, h)`` must equal the reference table for
  ``(n_cores, N_task) = (8, 4), (10, 4), (12, 4), (8, 27), (12, 27)``.
  """

  def test_table_of_section_4_2(self):
    expected = {
        (8, 4): (4, 2),
        (10, 4): (4, 2),
        (12, 4): (4, 3),
        (8, 27): (8, 1),
        (12, 27): (12, 1),
    }
    for (n_cores, n_tasks), want in expected.items():
      with self.subTest(n_cores=n_cores, n_tasks=n_tasks):
        self.assertEqual(
            workflow.compute_workers_threads(n_tasks, n_cores), want
        )

  def test_degenerate_inputs(self):
    # No tasks: one worker, all threads.
    self.assertEqual(workflow.compute_workers_threads(0, 8), (1, 8))
    # One core: one worker, one thread whatever the task count.
    self.assertEqual(workflow.compute_workers_threads(27, 1), (1, 1))
    # Tasks == cores: one thread each.
    self.assertEqual(workflow.compute_workers_threads(16, 16), (16, 1))

  def test_resolve_n_cores(self):
    with mock.patch.object(workflow.os, "cpu_count", return_value=10):
      self.assertEqual(workflow.resolve_n_cores(-1), 10)
      self.assertEqual(workflow.resolve_n_cores(None), 10)
      # A positive n_jobs is used in place of n_cores.
      self.assertEqual(workflow.resolve_n_cores(4), 4)
      # joblib's "all but one".
      self.assertEqual(workflow.resolve_n_cores(-2), 9)

  def test_orchestrator_parallel_plan_uses_n_jobs(self):
    """The orchestrator's (workers, threads) plan is derived from n_jobs."""
    orch = workflow.CausalWorkflowOrchestrator(
        y_col="Y",
        d_cols=["T"],
        x_cols_list=[["X"]],
        ml_models_y=["rf"],
        ml_models_t=["rf"],
        n_folds_list=[3],
        output_dir="/tmp/unused",
        n_jobs=8,
    )
    self.assertEqual(orch._parallel_plan(4), (4, 2))  # pylint: disable=protected-access
    self.assertEqual(orch._parallel_plan(27), (8, 1))  # pylint: disable=protected-access


class ParallelSectionTest(unittest.TestCase):
  """The joblib configuration of a parallel section."""

  def test_default_is_loky_with_inner_max_num_threads(self):
    with mock.patch.dict(workflow.os.environ, {}, clear=False):
      workflow.os.environ.pop(workflow.PARALLEL_BACKEND_ENV, None)
      with workflow.parallel_section(4, 2):
        backend, n_jobs = workflow.joblib.parallel.get_active_backend()
        self.assertEqual(backend.__class__.__name__, "LokyBackend")
        self.assertEqual(n_jobs, 4)
        self.assertEqual(backend.inner_max_num_threads, 2)

  def test_env_var_selects_the_fork_backend_and_caps_threads(self):
    """The backend env var selects multiprocessing and caps OMP/MKL threads."""
    env = {workflow.PARALLEL_BACKEND_ENV: "multiprocessing",
           "OMP_NUM_THREADS": "7"}
    with mock.patch.dict(workflow.os.environ, env, clear=False):
      workflow.os.environ.pop("MKL_NUM_THREADS", None)
      with workflow.parallel_section(3, 2):
        backend, n_jobs = workflow.joblib.parallel.get_active_backend()
        self.assertEqual(backend.__class__.__name__, "MultiprocessingBackend")
        self.assertEqual(n_jobs, 3)
        # h is applied through the environment the forked workers inherit.
        self.assertEqual(workflow.os.environ["OMP_NUM_THREADS"], "2")
        self.assertEqual(workflow.os.environ["MKL_NUM_THREADS"], "2")
      # ... and restored afterwards.
      self.assertEqual(workflow.os.environ["OMP_NUM_THREADS"], "7")
      self.assertNotIn("MKL_NUM_THREADS", workflow.os.environ)


# FLAML's documented regression learners; see third_party/py/flaml/automl.
_SAFE_NAMES = ("lgbm", "rf", "xgboost", "catboost")


_UNDERSCORE_NAMES = ("extra_tree", "xgb_limitdepth")


def _metrics_1c(ml_y, ml_t, n_folds, rep_id=1, time_budget=15, n_cate=1,
                n_cluster_vars=2):
  """Mirrors the subset of runner.metrics_1c that the label depends on.

  Note the two distinct fold fields. `n_folds` is what the caller configured
  and is what `model_name` embeds; `number_of_folds` is DoubleML's EFFECTIVE
  count, which for cluster data is `n_folds ** n_cluster_vars`.

  Args:
    ml_y: FLAML learner name for the outcome model.
    ml_t: FLAML learner name for the treatment model.
    n_folds: Fold count as configured by the caller.
    rep_id: Repetition index.
    time_budget: FLAML time budget, in seconds.
    n_cate: Number of CATE variables.
    n_cluster_vars: Number of cluster variables, used to derive the effective
      fold count.

  Returns:
    A `metrics_1c`-shaped dict holding the `model` name string alongside the
    structured fields (`ml_y_name`, `ml_t_name`, `n_folds`,
    `number_of_folds`) that `_model_group_label` reads.
  """
  return {
      "model": (
          f"{ml_y}_{ml_t}_{n_folds}_{rep_id}_{time_budget}_{n_cate}"
      ),
      "ml_y_name": ml_y,
      "ml_t_name": ml_t,
      "n_folds": n_folds,
      "number_of_folds": n_folds**n_cluster_vars,
  }


class ModelGroupLabelTest(unittest.TestCase):
  """Guards `_model_group_label` against separator collisions.

  `evaluation.runner` builds `model_name` by joining six fields with '_':

      f'{ml_y_name}_{ml_t_name}_{n_folds}_{rep_id}_{time_budget}_{n_cate}'

  Two of FLAML's official learner names contain '_' themselves --
  `extra_tree` and `xgb_limitdepth` -- so the encoding is ambiguous and
  cannot be decoded by position. Doing so used to cause two distinct
  failures:

    1. a crash, because `int(name.split("_")[2])` received a learner name;
    2. a SILENT one, because the `<ml_y>_<ml_t>_<n_folds>` group label was
       built as `"_".join(split("_")[:3])`, so `n_folds` fell out of the
       label and runs differing only in fold count were averaged together.

  Both are now avoided by carrying the fields through as structured data on
  `metrics_1c` rather than re-parsing the string. These tests pin that.
  """

  # `_model_group_label` is module-private but is the unit under test; this
  # matches the convention used by TestWorkflow above.
  # pylint: disable=protected-access

  def test_label_is_unchanged_for_underscore_free_names(self):
    """The fix must not alter existing outputs for the common case."""
    for ml_y in _SAFE_NAMES:
      for ml_t in _SAFE_NAMES:
        m_data = _metrics_1c(ml_y, ml_t, 5)
        legacy = "_".join(m_data["model"].split("_")[:3])
        self.assertEqual(workflow._model_group_label(m_data), legacy)

  def test_label_keeps_the_full_learner_name(self):
    """A learner name containing '_' must survive into the label intact."""
    m_data = _metrics_1c("extra_tree", "rf", 5)
    self.assertEqual(workflow._model_group_label(m_data), "extra_tree_rf_5")
    # The legacy implementation truncated to the first three '_'-fields.
    self.assertEqual(
        "_".join(m_data["model"].split("_")[:3]), "extra_tree_rf"
    )

  def test_fold_counts_do_not_collide(self):
    """The silent bug: 5-fold and 10-fold must not share a group label."""
    for ml_y in _UNDERSCORE_NAMES:
      for ml_t in _SAFE_NAMES:
        label_5 = workflow._model_group_label(_metrics_1c(ml_y, ml_t, 5))
        label_10 = workflow._model_group_label(_metrics_1c(ml_y, ml_t, 10))
        self.assertNotEqual(label_5, label_10, f"{ml_y}/{ml_t}")

  def test_label_uses_configured_not_effective_fold_count(self):
    """DoubleML squares n_folds for cluster data; the label must not.

    `double_ml.py` sets `_n_folds = n_folds ** n_cluster_vars`, so a run
    configured with 3 folds and 2-way clustering reports `number_of_folds=9`.
    The label has to mirror `model_name`, which embeds the configured 3.
    """
    m_data = _metrics_1c("rf", "lgbm", 3, n_cluster_vars=2)
    self.assertEqual(m_data["number_of_folds"], 9)
    self.assertEqual(workflow._model_group_label(m_data), "rf_lgbm_3")
    self.assertEqual(
        workflow._model_group_label(m_data),
        "_".join(m_data["model"].split("_")[:3]),
    )

  def test_label_is_unique_per_learner_pair(self):
    """No two (ml_y, ml_t) pairs may share a group label."""
    seen = {}
    for ml_y in _SAFE_NAMES + _UNDERSCORE_NAMES:
      for ml_t in _SAFE_NAMES + _UNDERSCORE_NAMES:
        label = workflow._model_group_label(_metrics_1c(ml_y, ml_t, 5))
        self.assertNotIn(label, seen, f"{(ml_y, ml_t)} collides {seen}")
        seen[label] = (ml_y, ml_t)


class ShortlistFieldTest(unittest.TestCase):
  """Phase 2 reads these fields off the frame; runner must supply them."""

  def test_runner_emits_the_structured_fields(self):
    """The pipeline exposes learner names and fold count as attributes."""
    # Note the constructor keywords are ml_y_model / ml_t_model, but they are
    # stored as self.ml_y_name / self.ml_t_name, which is what metrics_1c and
    # the model_name format string both read.
    pipeline = runner.DoubleMLPipeline(
        y_col="Y",
        d_col="D",
        x_cols=["X1"],
        ml_y_model="extra_tree",
        ml_t_model="xgb_limitdepth",
        n_folds=5,
        time_budget=1,
    )
    # The names must be retrievable without parsing `model_name`.
    self.assertEqual(pipeline.ml_y_name, "extra_tree")
    self.assertEqual(pipeline.ml_t_name, "xgb_limitdepth")
    self.assertEqual(pipeline.n_folds, 5)


def make_orchestrator(out_dir: str, n_seeds: int = 2, k_folds: int = 2,
                      d_cols=("spend",), **extra_selection):
  selection = {"n_seeds": n_seeds, "k_folds": k_folds}
  selection.update(extra_selection)
  return workflow.CausalWorkflowOrchestrator(
      y_col="sales", d_cols=list(d_cols),
      x_cols_list=[["X1", "X2"] for _ in d_cols],
      ml_models_y=["rf"], ml_models_t=["rf"], n_folds_list=[2],
      output_dir=out_dir, covariates_for_cate_list=[["X1"] for _ in d_cols],
      time_budget=1, n_jobs=1, date_col="date", geo_col="geo",
      # This test patches the per-fold FLAML search: keep the previous
      # hyperparameter policy (the default is "global").
      hparam_policy="per_fold",
      item_col="item", run_sensitivity=False, generate_html=False,
      treatment_types={d: "spend" for d in d_cols},
      treatment_spend_cols={d: d for d in d_cols}, sales_col="sales",
      optimize=True,
      saturation_config={
          "saturation": {"family": "tanh"},
          "alpha_selection": selection,
      },
  )


# The Phase 0 display items 1)-8), one regular expression per line kind.
_TAG = r"\[[^\]]+\]"


ITEM_PATTERNS = {
    1: re.compile(
        r"^  ├─ Stage B: Number of ML trainings = (\d+) x 2 nuisance models x"
        r" (\d+) x (\d+)(?: \+ .*)? = (\d+)$"
    ),
    2: re.compile(
        r"^\[Phase 0 Progress\] elapsed \d+:\d\d:\d\d \| \d+/\d+ ML trainings"
        r" completed \| ETA .+$"
    ),
    3: re.compile(
        rf"^  │   {_TAG} Learners: Y-model = \S+, T-model = \S+ \(n_sel = \d+"
        r" (<|>=) small_sample_threshold = \d+\)$"
    ),
    4: re.compile(
        rf"^  │   {_TAG} Grid: mode = (auto|manual), \S+ range = \[.+\]"
        r" \(\d+ points\), T_ref = \S+, extensions applied = \d+,"
        r" grid_edge_hit = (none|upper|lower)$"
    ),
    5: re.compile(
        rf"^  │   {_TAG} Diag1( WARNING)?: J = \d+, eps\(J\) = \S+ (<|>=)"
        r" basis_tol = \S+, cond\(B\) = \S+ (<|>=) \S+, T_max = \S+"
        r" \(q\S+ of T>0; \d+ D_sel rows clipped\)$"
    ),
    6: re.compile(
        rf"^  │   {_TAG} alpha: grid-argmin alpha = \S+( \(.+\))?,"
        r" (Brent-refined alpha_hat|alpha_hat \(no Brent refinement\)) = \S+"
        r"( \(.+\))?, L_bar\(alpha_hat\) = \S+$"
    ),
    "7_diag2": re.compile(
        rf"^  │   {_TAG} Diag2( WARNING| INFO)?: 1-SE flatness"
        r" (fired|not fired), .+ (>|<=) .+ \(A_1SE: \d+ of \d+ grid points\)$"
    ),
    "7_diag3": re.compile(
        rf"^  │   {_TAG} Diag3: r_T = sd\(T~\)/sd\(T/T_ref\) = .+$"
    ),
    "7_diag4": re.compile(
        rf"^  │   {_TAG} Diag4: shape quantiles at alpha_hat: .+$"
    ),
    "7_diag5": re.compile(
        rf"^  │   {_TAG} Diag5: saturation level at T_ref kappa\(alpha_hat\) ="
        r" f\(T_ref; alpha_hat\) = .+$"
    ),
    "7_decision": re.compile(
        rf"^  │   {_TAG} 1-SE decision: decision = (saturation|linear)"
        r" \(decision_reason = (1se_pass|1se_fail|grid_edge_upper"
        r"|basis_ill_conditioned)\),"
        r" d_bar = \S+, se = \S+ \((2-way \S+ x \S+; 1-way \S+ = \S+"
        r"|1-way \S+|iid)\), crit = \S+ \(k = \S+, (normal|t with df = \d+)\)"
        r"( \[1-way se would decide: (saturation|linear)\])?"
        r" -> selected_family = .+$"
    ),
    8: re.compile(r"^  └─ Phase 0 complete\. .+$"),
}


def parse_stage_b(log: str):
  """Returns the Stage B lines (from item 1 onwards) of a Phase 0 log."""
  lines = [ln.rstrip("\n") for ln in log.splitlines() if ln.strip()]
  starts = [i for i, ln in enumerate(lines) if ITEM_PATTERNS[1].match(ln)]
  if len(starts) != 1:
    raise AssertionError(f"item 1) must appear exactly once; log:\n{log}")
  return lines[starts[0]:]


def check_item_order(test, stage_b_lines, n_treatments):
  """Asserts the display order: 1, 2*, (3,4,5,6,7...) x treatments, 8."""
  idx = 0
  m = ITEM_PATTERNS[1].match(stage_b_lines[idx])
  test.assertIsNotNone(m, stage_b_lines[idx])
  idx += 1
  while ITEM_PATTERNS[2].match(stage_b_lines[idx]):
    idx += 1
  for _ in range(n_treatments):
    for item in (3, 4, 5, 6):
      test.assertRegex(stage_b_lines[idx], ITEM_PATTERNS[item])
      idx += 1
    diag2 = stage_b_lines[idx]
    test.assertRegex(diag2, ITEM_PATTERNS["7_diag2"])
    idx += 1
    if "fired," in diag2 and "not fired" not in diag2:
      test.assertRegex(stage_b_lines[idx], ITEM_PATTERNS["7_diag3"])
      idx += 1
      test.assertRegex(stage_b_lines[idx], ITEM_PATTERNS["7_diag4"])
      idx += 1
    if ITEM_PATTERNS["7_diag5"].match(stage_b_lines[idx]):
      idx += 1
    test.assertRegex(stage_b_lines[idx], ITEM_PATTERNS["7_decision"])
    idx += 1
  test.assertRegex(stage_b_lines[idx], ITEM_PATTERNS[8])
  idx += 1
  test.assertEqual(
      idx, len(stage_b_lines),
      "lines after item 8):\n" + "\n".join(stage_b_lines[idx:]),
  )
  return m


class ProgressDisplayTest(unittest.TestCase):
  """The Phase 0 progress display: item order, counts and line formats.

  A Phase 0 run prints, after the (unchanged) Stage A block, exactly the
  eight display items in their order and nothing else; no internal marker
  appears in the console output; the ML-training count equals
  ``treatments x 2 x S x K``.
  """

  def _run_phase0(self, n_seeds, k_folds, d_cols=("spend",)):
    """Runs Phase 0 on a synthetic panel; returns (stdout log, orchestrator)."""
    df = helpers.saturating_panel(n_weeks=60, theta=6.0)
    if len(d_cols) > 1:
      rng = np.random.default_rng(1)
      for extra in d_cols[1:]:
        df[extra] = df["spend"] * rng.uniform(0.5, 1.5, len(df))
    scaler = scalers.CausalDataScaler(standardize_cols=["X1", "X2", "sales"])
    with tempfile.TemporaryDirectory() as out_dir:
      orch = make_orchestrator(out_dir, n_seeds, k_folds, d_cols)
      buffer = io.StringIO()
      with warnings.catch_warnings(), contextlib.redirect_stdout(buffer):
        warnings.simplefilter("ignore")
        orch._run_phase0(df, scaler)  # pylint: disable=protected-access
    return buffer.getvalue(), orch

  def test_items_one_to_eight_in_order_and_nothing_else(self):
    """The Stage B block prints the eight items in order and nothing else."""
    log, orch = self._run_phase0(n_seeds=2, k_folds=2)
    print(log)
    self.assertIn("=== Phase 0: Saturation-Aware Setup (family=tanh) ===", log)
    self.assertIn("  ├─ Stage A: Top-Level Split", log)
    stage_b = parse_stage_b(log)
    m = check_item_order(self, stage_b, n_treatments=1)
    n_treat, s, k, total = (int(v) for v in m.groups())
    self.assertEqual((n_treat, s, k), (1, 2, 2))
    self.assertEqual(total, 1 * 2 * 2 * 2)
    alpha_results = orch._alpha_results  # pylint: disable=protected-access
    self.assertEqual(total, sum(r.n_ml_fits for r in alpha_results.values()))
    # The console output must not carry internal markers (tag-like
    # prefixes or section pointers), nor internal step logs.
    self.assertNotRegex(log, r"\[v4-[A-Z]")
    self.assertNotIn("spec §", log)
    for banned in ("Stage B schedules", "one unit = one ML training",
                   "Alpha is estimated on the normalized treatment",
                   "grid extended x4", "[Phase 0 / Stage B]"):
      self.assertNotIn(banned, log)
    # Item 7 states the linear fallback explicitly when it happens.
    decision_line = next(
        ln for ln in stage_b if ITEM_PATTERNS["7_decision"].match(ln)
    )
    result = orch._alpha_results["spend"]  # pylint: disable=protected-access
    if result.selected_family is None:
      self.assertIn("FALLBACK TO LINEAR DML", decision_line)
    else:
      self.assertIn("selected_family = tanh", decision_line)

  def test_count_tracks_treatments_seeds_and_folds(self):
    log, orch = self._run_phase0(n_seeds=3, k_folds=2, d_cols=("spend", "tv"))
    stage_b = parse_stage_b(log)
    m = check_item_order(self, stage_b, n_treatments=2)
    n_treat, s, k, total = (int(v) for v in m.groups())
    self.assertEqual((n_treat, s, k), (2, 3, 2))
    self.assertEqual(total, 2 * 2 * 3 * 2)
    alpha_results = orch._alpha_results  # pylint: disable=protected-access
    self.assertEqual(total, sum(r.n_ml_fits for r in alpha_results.values()))

  def test_progress_line_format(self):
    """Item 2): elapsed, completed / total, ETA -- one line per interval."""
    orch = make_orchestrator("/tmp/unused_k16")
    with tempfile.TemporaryDirectory() as marker_dir:
      for name in ("a.done", "b.done"):
        with open(os.path.join(marker_dir, name), "w") as fh:
          fh.write("")
      stop = threading.Event()
      buffer = io.StringIO()
      with contextlib.redirect_stdout(buffer):
        thread = threading.Thread(
            target=orch._monitor_phase0_progress,  # pylint: disable=protected-access
            args=(marker_dir, 8, stop, 1),
        )
        thread.start()
        thread.join(timeout=5.0)
        stop.set()
        thread.join()
    lines = [ln for ln in buffer.getvalue().splitlines() if ln.strip()]
    self.assertTrue(lines)
    for line in lines:
      self.assertRegex(line, ITEM_PATTERNS[2])
    self.assertIn("2/8 ML trainings completed", lines[0])


class Diag6Test(unittest.TestCase):
  """Diag6: unit consistency of T_ref at Phase 1.

  Feeding Phase 1 a rescaled treatment column (x100) stops the pipeline with
  an error at the start of Phase 1 (ERROR line, nothing of Phase 1 runs); the
  untouched hand-over passes silently.
  """

  def test_rescaled_treatment_column_stops_the_pipeline(self):
    """A x100 unit mismatch at the Phase 1 hand-over stops the pipeline."""
    df = helpers.saturating_panel(n_weeks=60, theta=6.0)
    scaler = scalers.CausalDataScaler(standardize_cols=["X1", "X2", "sales"])
    with tempfile.TemporaryDirectory() as out_dir:
      # The 1-SE rule is forced so that a family is adopted (Diag6 runs only
      # when selected_family != None).
      orch = make_orchestrator(out_dir, linear_test_k=-1e12)
      original = orch._run_phase0  # pylint: disable=protected-access

      def rescaled_phase0(frame, sc):
        df_fit, df_est = original(frame, sc)
        # A unit mismatch between Phase 0 and Phase 1: the column handed to
        # Phase 1 is in different units (x100) than the one Phase 0 saw.
        df_fit = df_fit.copy()
        df_fit["spend"] = df_fit["spend"] * 100.0
        if orch._score_frame is not None:  # pylint: disable=protected-access
          score = orch._score_frame.copy()  # pylint: disable=protected-access
          score["spend"] = score["spend"] * 100.0
          orch._score_frame = score  # pylint: disable=protected-access
        return df_fit, df_est

      buffer = io.StringIO()
      with mock.patch.object(orch, "_run_phase0", rescaled_phase0), (
          warnings.catch_warnings()
      ), contextlib.redirect_stdout(buffer):
        warnings.simplefilter("ignore")
        with self.assertRaises(workflow.TRefMismatchError) as ctx:
          orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=1)
      log = buffer.getvalue()
      self.assertEqual(orch._selected_family["spend"], "tanh")  # pylint: disable=protected-access
      message = str(ctx.exception)
      self.assertIn("Diag6", message)
      self.assertIn("T_ref^(0) =", message)
      self.assertIn("T_ref^(1) =", message)
      self.assertIn("column 'spend'", message)
      self.assertIn("[ERROR] Diag6", log)
      # The stop happens before anything of Phase 1 runs.
      self.assertNotIn("=== Phase 1", log)

  def test_consistent_handover_is_silent(self):
    """An untouched hand-over passes Diag6 without any output."""
    df = helpers.saturating_panel(n_weeks=60, theta=6.0)
    scaler = scalers.CausalDataScaler(standardize_cols=["X1", "X2", "sales"])
    with tempfile.TemporaryDirectory() as out_dir:
      orch = make_orchestrator(out_dir, linear_test_k=-1e12)
      buffer = io.StringIO()
      with warnings.catch_warnings(), contextlib.redirect_stdout(buffer):
        warnings.simplefilter("ignore")
        df_fit, _ = orch._run_phase0(df, scaler)  # pylint: disable=protected-access
        df_fit = orch._apply_saturation_transform(df_fit)  # pylint: disable=protected-access
      self.assertNotIn("Diag6", buffer.getvalue())
      # The treatment Phases 1-3 receive is fbar in [0, >1), not raw spend.
      self.assertLess(float(df_fit["spend"].max()), 10.0)
      self.assertGreater(float(df["spend"].max()), 10.0)


class _StopAtPriceStepError(Exception):
  """Raised by a patched price step to end a run there."""


class _StopAfterPhase1InputsError(Exception):
  """Raised by the spy that cuts a run short once Phase 1 has its inputs."""


class Phase1ScalerTest(unittest.TestCase):
  """Regression tests preventing double-scaling of saturated treatments."""

  # pylint: disable=protected-access

  def test_scaler_for_phase1_strips_only_saturated_treatments(self):
    """Omits saturated treatments from Phase 1-3 scaling, keeping linear ones."""
    with tempfile.TemporaryDirectory() as out_dir:
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=["spend_sat", "spend_lin"],
          x_cols_list=[["X1", "X2"], ["X1", "X2"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir=out_dir,
          covariates_for_cate_list=[["X1"], ["X1"]],
          saturation_config={"saturation": {"family": "tanh"}},
      )
      dummy_grid = np.array([1.0])
      dummy_seed_loss = np.array([[1.0]])
      orch._alpha_results = {
          "spend_sat": alpha_selection.AlphaSelectionResult(
              alpha_hat=1.0,
              alpha_grid=dummy_grid,
              mean_loss=dummy_grid,
              per_seed_loss=dummy_seed_loss,
              per_seed_alpha=dummy_grid,
              grid_alpha_hat=1.0,
              family="tanh",
              selected_family="tanh",
              decision="saturation",
              t_ref=1.0,
              t_max=2.0,
          ),
          "spend_lin": alpha_selection.AlphaSelectionResult(
              alpha_hat=1.0,
              alpha_grid=dummy_grid,
              mean_loss=dummy_grid,
              per_seed_loss=dummy_seed_loss,
              per_seed_alpha=dummy_grid,
              grid_alpha_hat=1.0,
              family="tanh",
              selected_family=None,
              decision="linear",
              t_ref=1.0,
              t_max=2.0,
          ),
      }
      scaler = scalers.CausalDataScaler(
          population_median_normalize_cols=["spend_sat", "spend_lin", "sales"],
          standardize_cols=["X1"],
          population_col="population",
      )
      phase1_scaler = orch._scaler_for_phase1(scaler)

      # Only the saturated treatment is stripped from scaling lists.
      self.assertEqual(
          phase1_scaler.population_median_normalize_cols,
          ["spend_lin", "sales"],
      )
      self.assertEqual(phase1_scaler.standardize_cols, ["X1"])
      # Caller's original scaler lists remain untouched.
      self.assertEqual(
          scaler.population_median_normalize_cols,
          ["spend_sat", "spend_lin", "sales"],
      )

      # The other divisive list a saturated treatment may be in is filtered
      # the same way.
      median_scaler = scalers.CausalDataScaler(
          median_normalize_cols=["spend_sat", "spend_lin"]
      )
      self.assertEqual(
          orch._scaler_for_phase1(median_scaler).median_normalize_cols,
          ["spend_lin"],
      )
      self.assertEqual(
          median_scaler.median_normalize_cols, ["spend_sat", "spend_lin"]
      )

  def test_run_full_pipeline_keeps_fbar_unscaled_when_population_normalized(
      self,
  ):
    """Phases 1-3 receive fbar once without re-dividing by population/median.

    Each run is cut short as soon as ``prepare_run_inputs`` has produced the
    Phase 1 inputs: the assertions read nothing that comes later, and the full
    runs live in test_workflow_e2e.py.
    """
    rng = np.random.default_rng(7)
    n_weeks = 30
    pops = [100.0, 150.0, 200.0, 500.0, 1000.0, 2000.0]
    dates = pd.date_range("2022-01-03", periods=n_weeks, freq="7D")
    rows = []
    for g, pop in enumerate(pops):
      for d in dates:
        x1 = float(rng.normal())
        x2 = float(rng.normal())
        spend_per_pop = float(max(0.1, rng.gamma(2.0, 1.5)))
        rows.append({
            "date": d,
            "geo": f"G{g}",
            "item": f"I{g % 2}",
            "spend": pop * spend_per_pop,
            "X1": x1,
            "X2": x2,
            "sales": pop * (20.0 + 3.0 * np.sqrt(spend_per_pop) + 2.0 * x1),
            "population": pop,
        })
    df = pd.DataFrame(rows)

    def _run_and_capture(linear_test_k: float, fallback_half: float = None):
      captured = []
      orig_prepare = runner.prepare_run_inputs

      def spy_prepare(df_orig, sc, df_score, cate_cols, cate_structure):
        res = orig_prepare(df_orig, sc, df_score, cate_cols, cate_structure)
        captured.append((df_orig.copy(), df_score, res))
        raise _StopAfterPhase1InputsError()

      alpha_sel_cfg = {
          "n_seeds": 1,
          "k_folds": 2,
          "refine": "none",
          "linear_test_k": linear_test_k,
      }
      if fallback_half is not None:
        alpha_sel_cfg["fallback_half_saturation_T"] = fallback_half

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
            n_folds_list=[2],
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
            optimize=False,
            saturation_config={
                "saturation": {
                    "family": "power",
                    "grid": {
                        "min": 0.3,
                        "max": 0.7,
                        "num": 3,
                        "scale": "linear",
                    },
                    "basis_dim_T": 4,
                },
                "alpha_selection": alpha_sel_cfg,
            },
        )
        with mock.patch.object(
            workflow.runner, "prepare_run_inputs", side_effect=spy_prepare
        ), warnings.catch_warnings(), contextlib.redirect_stdout(
            io.StringIO()
        ):
          warnings.simplefilter("ignore")
          with self.assertRaises(_StopAfterPhase1InputsError):
            orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=1)
        return orch, captured[0]

    # 1. Saturation adopted: df_norm['spend'] MUST equal fbar directly (no 2nd
    #    division by population or median).
    orch_sat, (df_orig_sat, df_score_sat, prep_sat) = _run_and_capture(
        linear_test_k=-1e12, fallback_half=0.5
    )
    self.assertEqual(orch_sat._selected_family["spend"], "power")
    np.testing.assert_allclose(
        prep_sat.df_norm["spend"].to_numpy(),
        df_orig_sat["spend"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )
    self.assertIsNotNone(prep_sat.df_norm_score)
    np.testing.assert_allclose(
        prep_sat.df_norm_score["spend"].to_numpy(),
        df_score_sat["spend"].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. Linear fallback: df_norm['spend'] MUST still be population-normalized
    #    once (NOT equal to raw spend).
    orch_lin, (df_orig_lin, _, prep_lin) = _run_and_capture(linear_test_k=1e9)
    self.assertIsNone(orch_lin._selected_family["spend"])
    ratio_per_pop = df_orig_lin["spend"] / (
        df_orig_lin["population"] * prep_lin.df_norm["spend"]
    )
    self.assertLess(float(ratio_per_pop.std()), 1e-10)


class NonSpendLagPhase4Test(unittest.TestCase):
  """Phase 4 skips redundant lag ROI chart sets and counts base spend once."""

  def _make_panel(self, seed: int = 11) -> pd.DataFrame:
    """Builds a synthetic two-geo weekly panel with 1- and 2-period lags."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-07", periods=12, freq="7D")
    rows = []
    for geo in ("East", "West"):
      for d in dates:
        x1 = float(rng.normal())
        imp = float(rng.uniform(50.0, 200.0))
        spend = imp * 0.5
        tv_spend = float(rng.uniform(40.0, 120.0))
        discount = float(rng.uniform(0.05, 0.25))
        price = float(rng.uniform(80.0, 100.0))
        sales = (
            500.0
            + 2.0 * imp
            + 1.5 * tv_spend
            + 10.0 * x1
            + float(rng.normal(0, 5.0))
        )
        discount_cost = sales * discount / (1.0 - discount)
        rows.append({
            "date": d,
            "geo": geo,
            "X1": x1,
            "imp": imp,
            "spend": spend,
            "tv_spend": tv_spend,
            "discount": discount,
            "discount_cost": discount_cost,
            "price": price,
            "sales": sales,
        })
    return features.create_lagged_features(
        pd.DataFrame(rows),
        columns=[
            "imp",
            "spend",
            "tv_spend",
            "discount",
            "discount_cost",
            "price",
        ],
        periods=[1, 2],
        date_col="date",
        unit_col="geo",
        na_fill=True,
    ).reset_index(drop=True)

  def _run_with_mocked_plots(
      self, orch: workflow.CausalWorkflowOrchestrator, df: pd.DataFrame
  ):
    """Runs the pipeline with deterministic OLS fits and mocked plot calls."""
    scaler = scalers.CausalDataScaler(standardize_cols=["X1"])
    with mock.patch.object(
        flaml_dml.FlamlRegressorDoubleML, "fit", helpers.deterministic_fit
    ), mock.patch.object(
        workflow.plots, "generate_roi_charts", autospec=True
    ) as mock_roi_charts, mock.patch.object(
        workflow.plots, "plot_incremental_kpi_line", autospec=True
    ), mock.patch.object(
        workflow.plots, "plot_incremental_kpi_bar_stacked", autospec=True
    ), mock.patch.object(
        workflow.plots, "plot_roi_timeseries_bar", autospec=True
    ), mock.patch.object(
        workflow.plots, "plot_entity_roi_comparison", autospec=True
    ), mock.patch.object(
        workflow.plots,
        "plot_cate_scatter_matrix",
        autospec=True,
        return_value={"legend_fontsize": 12},
    ), mock.patch.object(
        workflow.plots, "plot_cate_response_curves", autospec=True
    ), mock.patch.object(
        workflow.plots, "plot_prior_distributions", autospec=True
    ), warnings.catch_warnings(record=True) as caught:
      warnings.simplefilter("always")
      with contextlib.redirect_stdout(io.StringIO()):
        orch.run_full_pipeline(df=df, scaler=scaler, top_n=1, n_reps=1)
    return mock_roi_charts, caught

  def test_phase4_skips_roi_charts_and_updated_prior_for_secondary_lags(self):
    """Non-spend lags skip roi_output folders while keeping base & CSV ROI."""
    df = self._make_panel(seed=11)
    d_cols = ["imp", "imp_l1", "imp_l2"]
    spend_cols = {"imp": "spend", "imp_l1": "spend_l1", "imp_l2": "spend_l2"}

    with tempfile.TemporaryDirectory() as out_dir:
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=d_cols,
          x_cols_list=[
              ["X1", "imp_l1", "imp_l2"],
              ["X1", "imp", "imp_l2"],
              ["X1", "imp", "imp_l1"],
          ],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir=out_dir,
          covariates_for_cate_list=[[], [], []],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          run_sensitivity=False,
          generate_html=True,
          treatment_types=dict.fromkeys(d_cols, "impressions"),
          treatment_spend_cols=spend_cols,
          sales_col="sales",
          optimize=False,
      )
      mock_roi_charts, _ = self._run_with_mocked_plots(orch, df)

      # Only the base treatment generates ROI charts and roi_output folders.
      self.assertEqual(mock_roi_charts.call_count, 1)
      called_args = mock_roi_charts.call_args.args
      self.assertEqual(called_args[4], "spend")
      self.assertEqual(called_args[5], "estimated_incremental_KPI_imp")
      self.assertTrue(
          called_args[6].endswith(os.path.join("roi_output", "imp"))
      )

      roi_root = os.path.join(
          out_dir, "step4_consolidated_results", "roi_output"
      )
      self.assertTrue(
          os.path.exists(
              os.path.join(
                  roi_root, "imp", "006_updated_prior", "prior_parameters.csv"
              )
          )
      )
      self.assertFalse(os.path.exists(os.path.join(roi_root, "imp_l1")))
      self.assertFalse(os.path.exists(os.path.join(roi_root, "imp_l2")))

      # Row-level amount-based ROI stays populated for all treatments in CSV.
      full_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_1a_full_df.csv",
          )
      )
      for col in d_cols:
        self.assertIn(f"roi_amount_based_{col}", full_df.columns)
      np.testing.assert_allclose(
          full_df["total_input_aggregate"].to_numpy(),
          df["imp"].to_numpy(),
          rtol=1e-6,
          atol=1e-6,
      )
      geo_summary = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_3b_summary_geo.csv",
          )
      )
      for geo in ("East", "West"):
        geo_total = geo_summary[
            (geo_summary["geo"] == geo) & (geo_summary["Channel"] == "Total")
        ].iloc[0]
        self.assertAlmostEqual(
            float(geo_total["total_input"]),
            float(df.loc[df["geo"] == geo, "imp"].sum()),
            places=5,
        )

      # Generated HTML report counts base spend once and omits lag ROI tabs.
      report_path = os.path.join(out_dir, "imp-imp_l1-imp_l2_sales.html")
      with open(report_path, encoding="utf-8") as fh:
        html = fh.read()
      metrics = json.loads(
          re.search(r"const summaryMetrics = (.*);\n", html).group(1)
      )
      expected_total_spend = int(round(float(df["spend"].sum())))
      expected_east_spend = int(
          round(float(df.loc[df["geo"] == "East", "spend"].sum()))
      )
      self.assertEqual(metrics["total"]["input_spend"], expected_total_spend)
      self.assertEqual(metrics["geo:East"]["input_spend"], expected_east_spend)
      self.assertIn("roi_output_001_time_series_charts (imp)", html)
      self.assertNotIn("roi_output_001_time_series_charts (imp_l1)", html)
      self.assertNotIn("roi_output_001_time_series_charts (imp_l2)", html)
      self.assertIn("roi_output_001..007 (imp_l1)", html)
      self.assertIn("roi_output_001..007 (imp_l2)", html)

  def test_phase4_non_spend_lags_without_sales_col_warns_once_and_skips(self):
    """Missing sales_col skips all lags symmetrically and warns once for base."""
    df = self._make_panel(seed=13)
    d_cols = ["imp", "imp_l1"]
    spend_cols = {"imp": "spend", "imp_l1": "spend_l1"}

    with tempfile.TemporaryDirectory() as out_dir:
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=d_cols,
          x_cols_list=[["X1", "imp_l1"], ["X1", "imp"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir=out_dir,
          covariates_for_cate_list=[[], []],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          run_sensitivity=False,
          generate_html=True,
          treatment_types=dict.fromkeys(d_cols, "impressions"),
          treatment_spend_cols=spend_cols,
          sales_col=None,
          optimize=False,
      )
      mock_roi_charts, caught = self._run_with_mocked_plots(orch, df)
      self.assertEqual(mock_roi_charts.call_count, 0)
      skip_warnings = [
          str(w.message)
          for w in caught
          if "Skipping ROI output and optimization" in str(w.message)
      ]
      self.assertEqual(len(skip_warnings), 1)
      self.assertIn("'imp'", skip_warnings[0])
      full_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_1a_full_df.csv",
          )
      )
      self.assertNotIn("roi_amount_based_imp", full_df.columns)
      self.assertNotIn("roi_amount_based_imp_l1", full_df.columns)

  def test_phase4_percentage_lags_deduplicate_spend_and_roi_charts(self):
    """Percentage lags count base discount cost once and skip lag ROI folders."""
    df = self._make_panel(seed=15)
    d_cols = ["discount", "discount_l1"]
    spend_cols = {
        "discount": "discount_cost",
        "discount_l1": "discount_cost_l1",
    }

    with tempfile.TemporaryDirectory() as out_dir:
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=d_cols,
          x_cols_list=[["X1", "discount_l1"], ["X1", "discount"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir=out_dir,
          covariates_for_cate_list=[[], []],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          run_sensitivity=False,
          generate_html=True,
          treatment_types=dict.fromkeys(d_cols, "percentage"),
          treatment_spend_cols=spend_cols,
          sales_col="sales",
          optimize=False,
      )
      mock_roi_charts, _ = self._run_with_mocked_plots(orch, df)
      self.assertEqual(mock_roi_charts.call_count, 1)
      self.assertEqual(mock_roi_charts.call_args.args[4], "discount_cost")
      roi_root = os.path.join(
          out_dir, "step4_consolidated_results", "roi_output"
      )
      self.assertTrue(os.path.exists(os.path.join(roi_root, "discount")))
      self.assertFalse(os.path.exists(os.path.join(roi_root, "discount_l1")))
      report_path = os.path.join(out_dir, "discount-discount_l1_sales.html")
      with open(report_path, encoding="utf-8") as fh:
        html = fh.read()
      metrics = json.loads(
          re.search(r"const summaryMetrics = (.*);\n", html).group(1)
      )
      self.assertEqual(
          metrics["total"]["input_spend"],
          int(round(float(df["discount_cost"].sum()))),
      )

  def test_phase4_price_benchmark_lags_deduplicate_investment_and_roi_charts(
      self,
  ):
    """Price lags auto-generate investment cols but emit ROI charts for base only."""
    df = self._make_panel(seed=17)
    d_cols = ["price", "price_l1", "price_l2"]

    with tempfile.TemporaryDirectory() as out_dir:
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=d_cols,
          x_cols_list=[["X1"], ["X1"], ["X1"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir=out_dir,
          covariates_for_cate_list=[[], [], []],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          run_sensitivity=False,
          generate_html=True,
          treatment_types={
              "price": {"type": "price", "benchmark": "q_95"},
              "price_l1": "price",
              "price_l2": "price",
          },
          sales_col="sales",
          optimize=False,
      )
      mock_roi_charts, _ = self._run_with_mocked_plots(orch, df)

      self.assertEqual(mock_roi_charts.call_count, 1)
      called_args = mock_roi_charts.call_args.args
      self.assertEqual(called_args[4], "price_investment")
      self.assertEqual(called_args[5], "estimated_incremental_KPI_price_gap")
      self.assertTrue(
          called_args[6].endswith(os.path.join("roi_output", "price_gap"))
      )

      roi_root = os.path.join(
          out_dir, "step4_consolidated_results", "roi_output"
      )
      self.assertTrue(
          os.path.exists(
              os.path.join(
                  roi_root,
                  "price_gap",
                  "006_updated_prior",
                  "prior_parameters.csv",
              )
          )
      )
      self.assertFalse(os.path.exists(os.path.join(roi_root, "price_gap_l1")))
      self.assertFalse(os.path.exists(os.path.join(roi_root, "price_gap_l2")))

      full_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_1a_full_df.csv",
          )
      )
      for col in ("price_gap", "price_gap_l1", "price_gap_l2"):
        self.assertIn(f"roi_amount_based_{col}", full_df.columns)

      report_path = os.path.join(
          out_dir, "price_gap-price_gap_l1-price_gap_l2_sales.html"
      )
      with open(report_path, encoding="utf-8") as fh:
        html = fh.read()
      metrics = json.loads(
          re.search(r"const summaryMetrics = (.*);\n", html).group(1)
      )
      expected_inv = int(round(float(full_df["price_investment"].sum())))
      self.assertEqual(metrics["total"]["input_spend"], expected_inv)
      self.assertIn("roi_output_001_time_series_charts (price_gap)", html)
      self.assertNotIn("roi_output_001_time_series_charts (price_gap_l1)", html)

  def test_phase4_mixed_spend_and_non_spend_lags_deduplicate_totals_and_charts(
      self,
  ):
    """Mixed spend + non-spend lags count each base once and skip lag ROI charts."""
    df = self._make_panel(seed=19)
    d_cols = ["tv_spend", "tv_spend_l1", "imp", "imp_l1"]

    with tempfile.TemporaryDirectory() as out_dir:
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=d_cols,
          x_cols_list=[["X1"]] * 4,
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir=out_dir,
          covariates_for_cate_list=[[]] * 4,
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          run_sensitivity=False,
          generate_html=True,
          treatment_types={
              "tv_spend": "spend",
              "tv_spend_l1": "spend",
              "imp": "impressions",
              "imp_l1": "impressions",
          },
          treatment_spend_cols={"imp": "spend", "imp_l1": "spend_l1"},
          sales_col="sales",
          optimize=False,
      )
      mock_roi_charts, _ = self._run_with_mocked_plots(orch, df)

      self.assertEqual(mock_roi_charts.call_count, 1)
      self.assertEqual(mock_roi_charts.call_args.args[4], "spend")
      roi_root = os.path.join(
          out_dir, "step4_consolidated_results", "roi_output"
      )
      self.assertTrue(os.path.exists(os.path.join(roi_root, "imp")))
      self.assertFalse(os.path.exists(os.path.join(roi_root, "imp_l1")))

      summary_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_3b_summary.csv",
          )
      )
      total_row = summary_df[summary_df["Channel"] == "Total"].iloc[0]
      self.assertAlmostEqual(
          float(total_row["total_input"]),
          float(df["tv_spend"].sum() + df["imp"].sum()),
          places=5,
      )

  def test_phase4_solo_lag_keeps_total_input_priors_and_roi_outputs(self):
    """A solo lag without its base keeps non-zero totals, priors, and ROI charts."""
    df = self._make_panel(seed=23).drop(columns=["discount", "discount_cost"])
    d_cols = ["discount_l1"]

    with tempfile.TemporaryDirectory() as out_dir:
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=d_cols,
          x_cols_list=[["X1"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir=out_dir,
          covariates_for_cate_list=[[]],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          run_sensitivity=False,
          generate_html=True,
          treatment_types={"discount_l1": "percentage"},
          treatment_spend_cols={"discount_l1": "discount_cost_l1"},
          sales_col="sales",
          optimize=False,
      )
      mock_roi_charts, _ = self._run_with_mocked_plots(orch, df)

      self.assertEqual(mock_roi_charts.call_count, 1)
      self.assertEqual(mock_roi_charts.call_args.args[4], "discount_cost_l1")
      summary_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_3b_summary.csv",
          )
      )
      total_row = summary_df[summary_df["Channel"] == "Total"].iloc[0]
      self.assertAlmostEqual(
          float(total_row["total_input"]),
          float(df["discount_l1"].sum()),
          places=5,
      )
      prior_csv = os.path.join(
          out_dir,
          "step4_consolidated_results",
          "graph",
          "005_prior",
          "prior_parameters.csv",
      )
      self.assertTrue(os.path.exists(prior_csv))
      full_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_1a_full_df.csv",
          )
      )
      self.assertIn("mu", orch.extract_priors(full_df, "discount"))

  def test_phase4_lag_only_priors_ignore_unmodeled_base_column_in_df(self):
    """Lag-only priors divide by the modeled lag even when base stays in df."""
    df = self._make_panel(seed=29)
    # Keep unmodeled lag-0 `imp` in df, zeroed whenever modeled `imp_l1 > 0`.
    df.loc[df["imp_l1"] > 0, "imp"] = 0.0

    with tempfile.TemporaryDirectory() as out_dir:
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=["imp_l1"],
          x_cols_list=[["X1"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir=out_dir,
          covariates_for_cate_list=[[]],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          run_sensitivity=False,
          generate_html=False,
          treatment_types={"imp_l1": "impressions"},
          treatment_spend_cols={"imp_l1": "spend_l1"},
          sales_col="sales",
          optimize=False,
      )
      self._run_with_mocked_plots(orch, df)

      full_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_1a_full_df.csv",
          )
      )
      self.assertIn("imp", full_df.columns)
      ts_df = full_df.groupby("date", observed=False).sum(numeric_only=True)
      mask = ts_df["imp_l1"] > 0
      expected_mu = float(
          (
              ts_df.loc[mask, "estimated_incremental_KPI_imp_l1"]
              / ts_df.loc[mask, "imp_l1"]
          ).mean()
      )

      prior_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "graph",
              "005_prior",
              "prior_parameters.csv",
          )
      )
      roi_row = prior_df[
          (prior_df["treatment"] == "imp")
          & (prior_df["type"] == "roi")
          & (prior_df["distribution"] == "Normal")
      ]
      self.assertEqual(len(roi_row), 1)
      self.assertAlmostEqual(
          float(roi_row["mu"].iloc[0]), expected_mu, places=6
      )
      extracted = orch.extract_priors(full_df, "imp", prior_type="roi")
      self.assertIn("mu", extracted)
      self.assertAlmostEqual(float(extracted["mu"]), expected_mu, places=6)

    # Benchmarked lag-only `price_l1` also writes unmodeled `price_gap` into df.
    df_price = self._make_panel(seed=31)
    with tempfile.TemporaryDirectory() as out_dir:
      orch_price = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=["price_l1"],
          x_cols_list=[["X1"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir=out_dir,
          covariates_for_cate_list=[[]],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          run_sensitivity=False,
          generate_html=False,
          treatment_types={"price_l1": {"type": "price", "benchmark": "q_95"}},
          sales_col="sales",
          optimize=False,
      )
      self._run_with_mocked_plots(orch_price, df_price)

      full_price = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_1a_full_df.csv",
          )
      )
      self.assertIn("price_gap", full_price.columns)
      ts_p = full_price.groupby("date", observed=False).sum(numeric_only=True)
      mask_p = ts_p["price_gap_l1"] > 0
      expected_p_mu = float(
          (
              ts_p.loc[mask_p, "estimated_incremental_KPI_price_gap_l1"]
              / ts_p.loc[mask_p, "price_gap_l1"]
          ).mean()
      )
      unmodeled_mask = ts_p["price_gap"] > 0
      unmodeled_p_mu = float(
          (
              ts_p.loc[unmodeled_mask, "estimated_incremental_KPI_price_gap_l1"]
              / ts_p.loc[unmodeled_mask, "price_gap"]
          ).mean()
      )
      self.assertNotAlmostEqual(expected_p_mu, unmodeled_p_mu, places=4)

      prior_price = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "graph",
              "005_prior",
              "prior_parameters.csv",
          )
      )
      roi_row_p = prior_price[
          (prior_price["treatment"] == "price_gap")
          & (prior_price["type"] == "roi")
          & (prior_price["distribution"] == "Normal")
      ]
      self.assertEqual(len(roi_row_p), 1)
      self.assertAlmostEqual(
          float(roi_row_p["mu"].iloc[0]), expected_p_mu, places=6
      )
      extracted_p = orch_price.extract_priors(
          full_price, "price_gap", prior_type="roi"
      )
      self.assertAlmostEqual(float(extracted_p["mu"]), expected_p_mu, places=6)

  def test_phase4_multi_lag_only_excludes_secondary_lag_from_totals_and_roi(
      self,
  ):
    """Multi-lag lag-only run excludes imp_l2 from totals, geo, and roi_output."""
    df = self._make_panel(seed=37)
    d_cols = ["imp_l1", "imp_l2"]
    spend_cols = {"imp_l1": "spend_l1", "imp_l2": "spend_l2"}

    with tempfile.TemporaryDirectory() as out_dir:
      orch = workflow.CausalWorkflowOrchestrator(
          y_col="sales",
          d_cols=d_cols,
          x_cols_list=[["X1", "imp_l2"], ["X1", "imp_l1"]],
          ml_models_y=["rf"],
          ml_models_t=["rf"],
          n_folds_list=[2],
          output_dir=out_dir,
          covariates_for_cate_list=[[], []],
          time_budget=1,
          n_jobs=1,
          hparam_policy="per_fold",
          date_col="date",
          geo_col="geo",
          run_sensitivity=False,
          generate_html=True,
          treatment_types=dict.fromkeys(d_cols, "impressions"),
          treatment_spend_cols=spend_cols,
          sales_col="sales",
          optimize=False,
      )
      mock_roi_charts, _ = self._run_with_mocked_plots(orch, df)

      self.assertEqual(mock_roi_charts.call_count, 1)
      called_args = mock_roi_charts.call_args.args
      self.assertEqual(called_args[4], "spend_l1")
      self.assertEqual(called_args[5], "estimated_incremental_KPI_imp_l1")
      self.assertTrue(
          called_args[6].endswith(os.path.join("roi_output", "imp_l1"))
      )

      roi_root = os.path.join(
          out_dir, "step4_consolidated_results", "roi_output"
      )
      self.assertTrue(
          os.path.exists(
              os.path.join(
                  roi_root,
                  "imp_l1",
                  "006_updated_prior",
                  "prior_parameters.csv",
              )
          )
      )
      self.assertFalse(os.path.exists(os.path.join(roi_root, "imp_l2")))

      summary_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_3b_summary.csv",
          )
      )
      total_row = summary_df[summary_df["Channel"] == "Total"].iloc[0]
      self.assertAlmostEqual(
          float(total_row["total_input"]), float(df["imp_l1"].sum()), places=5
      )

      geo_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_3b_summary_geo.csv",
          )
      )
      for geo in ("East", "West"):
        geo_total = geo_df[
            (geo_df["geo"] == geo) & (geo_df["Channel"] == "Total")
        ].iloc[0]
        self.assertAlmostEqual(
            float(geo_total["total_input"]),
            float(df.loc[df["geo"] == geo, "imp_l1"].sum()),
            places=5,
        )

      full_df = pd.read_csv(
          os.path.join(
              out_dir,
              "step4_consolidated_results",
              "consolidated_1a_full_df.csv",
          )
      )
      np.testing.assert_allclose(
          full_df["total_input_aggregate"].to_numpy(),
          df["imp_l1"].to_numpy(),
          rtol=1e-6,
          atol=1e-6,
      )
      ts_df = full_df.groupby("date", observed=False).sum(numeric_only=True)
      mask = ts_df["imp_l1"] > 0
      total_kpi = (
          ts_df["estimated_incremental_KPI_imp_l1"]
          + ts_df["estimated_incremental_KPI_imp_l2"]
      )
      expected_mu = float(
          (total_kpi.loc[mask] / ts_df.loc[mask, "imp_l1"]).mean()
      )
      extracted = orch.extract_priors(full_df, "imp", prior_type="roi")
      self.assertAlmostEqual(float(extracted["mu"]), expected_mu, places=6)


if __name__ == "__main__":
  unittest.main()
