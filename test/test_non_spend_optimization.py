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

"""Tests for the optimization of non-spend treatments and of the gross margin.

* The cost functions of the saturation-aware optimizer.
  ``optimization.COST_FIXED_UNIT`` (``C_t(T) = c_t T``):
  :func:`saturation.solve_budget_allocation` and
  :func:`optimization.allocate_saturation_budget` with ``unit_cost`` count
  money; the problem equals the spend problem written in money units.
  ``optimization.COST_SALES_COUPLED`` (``C_t(T) = S_t(T) d / (1 - d)``):
  the ROI and the marginal ROI fall as the treatment grows, and
  :func:`optimization.allocate_sales_coupled_budget` puts every unit where the
  threshold or the budget says.
* A threshold per unit (a threshold column or a gross margin column).
* The gross margin: :func:`optimization.threshold_from_margin`, its inverse
  :func:`optimization.margin_from_threshold`,
  :func:`optimization.incremental_gross_profit`,
  :func:`optimization.threshold_columns`; the check of a ``percentage`` cost
  column, :func:`optimization.discount_cost_matches_sales`.
* The frame level (:func:`optimization.optimize_saturation` and the simple
  :func:`optimization.optimize`): a row without treatment stays without, the
  money columns, the new columns of ``optimization_metrics.csv`` and of the
  yearly summary, and the charts of a non-spend treatment.

The selection of the cost function and the validation of ``opt_threshold_roi``
and ``opt_gross_margin`` by the orchestrator are covered by test_workflow.py.
"""

import os
import tempfile
import unittest
from unittest import mock

from doubleml_pipeline import optimization
from doubleml_pipeline.models import saturation
import numpy as np
import pandas as pd

# Families with their alpha for a treatment of order 1 ...
_FAMILIES = (("tanh", 0.7), ("exp", 0.5), ("log", 2.0), ("power", 0.6))
_T_REF = 3.0
# ... and for a discount rate in [0, 0.6].
_RATE_FAMILIES = (("tanh", 6.0), ("exp", 5.0), ("log", 0.1), ("power", 0.6))
_RATE_T_REF = 0.3


def _problem(rng, n=40):
  """Random units ``(theta, t_actual, t_bar, unit_cost)``, some negative."""
  theta = rng.normal(2.0, 1.5, size=n)
  theta[: n // 8] = -np.abs(theta[: n // 8])
  t_actual = np.abs(rng.normal(2.0, 1.0, size=n)) + 0.05
  t_bar = t_actual * rng.uniform(1.0, 2.5, size=n)
  unit_cost = rng.uniform(0.2, 5.0, size=n)
  return theta, t_actual, t_bar, unit_cost


def _fbar(family, alpha, t, t_ref=_T_REF):
  return saturation.normalized_saturation(t, family, alpha, t_ref)


class UnitCostAllocationTest(unittest.TestCase):
  """The cost function ``fixed_unit_cost``: ``C_t(T) = c_t T``."""

  def test_solver_spends_the_budget_in_money(self):
    """``sum_t c_t T_t = K`` and ``theta_t fbar'(T_t) / c_t = mu``."""
    theta = np.array([4.0, 2.0, 1.0])
    cost = np.array([1.0, 2.0, 0.5])
    budget = 3.0
    for family, alpha in _FAMILIES:
      with self.subTest(family=family):
        sol = saturation.solve_budget_allocation(
            family, alpha, theta, budget, 10.0, t_ref=_T_REF, unit_cost=cost
        )
        self.assertAlmostEqual(sol.spent, float((cost * sol.allocation).sum()))
        self.assertLessEqual(abs(sol.spent - budget), 1e-8 * budget)
        funded = sol.allocation > 1e-9
        self.assertTrue(funded.any())
        mroi = (
            theta
            * saturation.normalized_derivative(
                sol.allocation, family, alpha, _T_REF
            )
            / cost
        )
        np.testing.assert_allclose(mroi[funded], sol.mu, rtol=1e-6)
        # A unit left without treatment earns less than mu even at T = 0.
        at_zero = (
            theta
            * saturation.marginal_effect_at_zero(family, alpha, _T_REF)
            / cost
        )
        self.assertTrue(np.all(at_zero[~funded] <= sol.mu * (1 + 1e-9)))

  def test_unit_cost_of_one_is_the_spend_problem(self):
    """``c_t = 1`` reproduces the allocation without a cost, bit for bit."""
    rng = np.random.default_rng(10)
    for family, alpha in _FAMILIES:
      for mode in optimization.BUDGET_MODES:
        for roi_type in optimization.THRESHOLD_ROI_TYPES:
          with self.subTest(family=family, mode=mode, roi_type=roi_type):
            theta, t_actual, t_bar, _ = _problem(rng)
            kwargs = dict(
                threshold_roi=0.4,
                t_ref=_T_REF,
                budget_mode=mode,
                threshold_roi_type=roi_type,
            )
            plain = optimization.allocate_saturation_budget(
                family, alpha, theta, t_actual, t_bar, **kwargs
            )
            unit = optimization.allocate_saturation_budget(
                family, alpha, theta, t_actual, t_bar, unit_cost=1.0, **kwargs
            )
            np.testing.assert_array_equal(unit.allocation, plain.allocation)
            # Without a cost function the treatment is the money.
            self.assertIsNone(plain.cost)
            np.testing.assert_array_equal(unit.cost, unit.allocation)

  def test_equals_the_spend_problem_in_money_units(self):
    """With ``M = c_t T`` as the variable the problem is a spend problem."""
    rng = np.random.default_rng(11)
    for family, alpha in _FAMILIES:
      for mode in optimization.BUDGET_MODES:
        for roi_type in optimization.THRESHOLD_ROI_TYPES:
          with self.subTest(family=family, mode=mode, roi_type=roi_type):
            theta, t_actual, t_bar, cost = _problem(rng)
            kwargs = dict(
                threshold_roi=0.4,
                budget_mode=mode,
                budget_increment=-0.2,
                threshold_roi_type=roi_type,
            )
            with_cost = optimization.allocate_saturation_budget(
                family, alpha, theta, t_actual, t_bar, t_ref=_T_REF,
                unit_cost=cost, **kwargs,
            )
            # fbar(M / c; alpha, T_ref) = fbar(M; alpha_c, c T_ref).
            alpha_money, _ = saturation.rescale_alpha_to_raw(
                family, alpha, cost
            )
            in_money = optimization.allocate_saturation_budget(
                family, alpha_money, theta, cost * t_actual, cost * t_bar,
                t_ref=cost * _T_REF, **kwargs,
            )
            np.testing.assert_allclose(
                with_cost.cost, in_money.allocation, rtol=1e-6, atol=1e-7
            )
            np.testing.assert_allclose(
                with_cost.allocation, in_money.allocation / cost, rtol=1e-6,
                atol=1e-7,
            )
            np.testing.assert_array_equal(
                with_cost.capped_by_roi, in_money.capped_by_roi
            )
            if mode == "fixed":
              self.assertAlmostEqual(with_cost.budget_k, in_money.budget_k)
              self.assertAlmostEqual(
                  with_cost.marginal_roi_at_optimum,
                  in_money.marginal_roi_at_optimum,
                  places=6,
              )

  def test_fixed_budget_counts_money(self):
    """Budget, caps, the ROI in money and the KKT condition per money unit."""
    rng = np.random.default_rng(12)
    binding = set()
    for family, alpha in _FAMILIES:
      for r in (0.0, 0.3):
        with self.subTest(family=family, r=r):
          theta, t_actual, t_bar, cost = _problem(rng)
          res = optimization.allocate_saturation_budget(
              family, alpha, theta, t_actual, t_bar, threshold_roi=r,
              t_ref=_T_REF, budget_mode="fixed", budget_increment=0.1,
              unit_cost=cost,
          )
          k = 1.1 * float((cost * t_actual).sum())
          self.assertAlmostEqual(res.budget_k, k)
          np.testing.assert_allclose(res.cost, cost * res.allocation)
          self.assertAlmostEqual(res.allocated_cost, float(res.cost.sum()))
          self.assertLessEqual(res.allocated_cost, k * (1 + 1e-10))
          self.assertAlmostEqual(res.unspent_budget, k - res.allocated_cost)
          t_star = res.allocation
          self.assertTrue(np.all(t_star[theta <= 0] == 0.0))
          self.assertTrue(np.all(t_star <= res.t_bar_eff * (1 + 1e-10) + 1e-12))
          # The ROI of every funded unit, in money.
          funded = t_star > 1e-9
          roi = (
              theta[funded]
              * _fbar(family, alpha, t_star[funded])
              / res.cost[funded]
          )
          self.assertTrue(np.all(roi >= r - 1e-7), (family, r, roi.min()))
          # The marginal ROI at the optimum is the smallest marginal ROI, per
          # unit of money, among the funded units.
          mroi = (
              theta
              * saturation.normalized_derivative(t_star, family, alpha, _T_REF)
              / cost
          )
          mu = res.marginal_roi_at_optimum
          self.assertAlmostEqual(
              mu, float(mroi[(theta > 0) & (t_star > 0.0)].min()), places=12
          )
          self.assertGreater(mu, 0.0)
          interior = (
              (theta > 0)
              & (t_star > 1e-7)
              & (t_star < res.t_bar_eff - 1e-7 * np.maximum(res.t_bar_eff, 1))
          )
          if float((cost * res.t_bar_eff)[theta > 0].sum()) > k:
            # The budget binds: the units below their caps share it (KKT).
            binding.add(True)
            self.assertLessEqual(abs(res.allocated_cost - k), 1e-8 * k)
            self.assertTrue(interior.any())
            self.assertLess(
                float(np.max(np.abs(mroi[interior] - mu) / mu)), 1e-6
            )
          else:
            # The caps absorb the budget: every funded unit sits at its cap.
            binding.add(False)
            self.assertFalse(interior.any())
    self.assertEqual(binding, {True, False})

  def test_threshold_per_unit(self):
    """Every unit is capped by its own threshold ``r_t``."""
    rng = np.random.default_rng(13)
    for family, alpha in _FAMILIES:
      for roi_type in optimization.THRESHOLD_ROI_TYPES:
        with self.subTest(family=family, roi_type=roi_type):
          theta, t_actual, t_bar, cost = _problem(rng, n=12)
          r_rows = rng.uniform(0.1, 1.5, size=theta.size)
          res = optimization.allocate_saturation_budget(
              family, alpha, theta, t_actual, t_bar, threshold_roi=r_rows,
              t_ref=_T_REF, budget_mode="roi_target",
              threshold_roi_type=roi_type, unit_cost=cost,
          )
          for i in range(theta.size):
            one = optimization.allocate_saturation_budget(
                family, alpha, theta[i : i + 1], t_actual[i : i + 1],
                t_bar[i : i + 1], threshold_roi=float(r_rows[i]),
                t_ref=_T_REF, budget_mode="roi_target",
                threshold_roi_type=roi_type, unit_cost=cost[i : i + 1],
            )
            np.testing.assert_allclose(
                res.allocation[i], one.allocation[0], rtol=1e-9, atol=1e-12
            )
    # A threshold of 0 does not bind its unit (fixed mode accepts it).
    res = optimization.allocate_saturation_budget(
        "exp", 1.0, np.array([5.0, 5.0]), np.array([1.0, 1.0]), 10.0,
        threshold_roi=np.array([0.0, 4.0]), budget_mode="fixed",
    )
    self.assertTrue(np.isinf(res.t_roi_cap[0]))
    self.assertTrue(np.isfinite(res.t_roi_cap[1]))
    with self.assertRaises(ValueError):
      optimization.allocate_saturation_budget(
          "exp", 1.0, np.array([5.0, 5.0]), np.array([1.0, 1.0]), 10.0,
          threshold_roi=np.array([0.0, 4.0]), budget_mode="roi_target",
      )
    with self.assertRaises(ValueError):
      optimization.allocate_saturation_budget(
          "exp", 1.0, np.array([5.0, 5.0]), np.array([1.0, 1.0]), 10.0,
          threshold_roi=np.array([-0.1, 4.0]),
      )

  def test_invalid_unit_cost(self):
    """A unit cost that is not finite and positive is an error, not a skip."""
    for bad in (0.0, -1.0, np.nan, np.inf, np.array([1.0, 0.0, 2.0])):
      with self.subTest(unit_cost=bad):
        with self.assertRaisesRegex(ValueError, "unit_cost must be finite"):
          optimization.allocate_saturation_budget(
              "exp", 0.5, np.ones(3), np.ones(3), 2.0, unit_cost=bad
          )
        # The solver itself gives the same answer when it is called directly.
        with self.assertRaisesRegex(ValueError, "unit_cost must be finite"):
          saturation.solve_budget_allocation(
              "exp", 0.5, np.ones(3), 2.0, 2.0, unit_cost=bad
          )


def _coupled_problem(rng, n=30, price=False):
  """Random units of a discount: ``(theta, t_bar, base_sales, scale, cost)``.

  ``cost`` is the actual cost of every unit, the sales-coupled cost at a
  random actual treatment below ``t_bar``.

  Args:
    rng: The random generator.
    n: Number of units; the first ``n // 6`` have ``theta < 0``.
    price: Whether the treatment is a price gap (a benchmark price as the
      scale) instead of a rate (scale 1).

  Returns:
    The five arrays.
  """
  theta = rng.uniform(5.0, 200.0, size=n)
  theta[: n // 6] = -theta[: n // 6]
  scale = rng.uniform(50.0, 150.0, size=n) if price else np.ones(n)
  share_actual = rng.uniform(0.02, 0.3, size=n)
  t_bar = scale * np.minimum(share_actual * rng.uniform(1.0, 2.0, size=n), 0.6)
  base_sales = rng.uniform(50.0, 300.0, size=n)
  # A unit whose sales all come from the treatment.
  base_sales[n // 6] = 0.0
  return theta, t_bar, base_sales, scale, share_actual * scale


def _coupled(family, alpha, theta, base_sales, scale, t_ref=None):
  """``(response, cost)`` of the sales-coupled cost as plain formulas."""
  t_ref = _RATE_T_REF * scale if t_ref is None else t_ref
  # Per-unit alpha in the units of the treatment (a rate times the scale).
  alpha_t, _ = saturation.rescale_alpha_to_raw(family, alpha, scale)

  def response(t):
    return theta * saturation.normalized_saturation(t, family, alpha_t, t_ref)

  def cost(t):
    share = t / scale
    return (base_sales + response(t)) * share / (1.0 - share)

  return alpha_t, t_ref, response, cost


class SalesCoupledCostTest(unittest.TestCase):
  """The cost function ``sales_coupled``: ``C_t(T) = S_t(T) d / (1 - d)``."""

  def _model(self, family, alpha_t, theta, t_ref, base_sales, scale):
    return optimization._SalesCoupledCost(  # pylint: disable=protected-access
        family=family,
        alpha=np.asarray(alpha_t, dtype=float),
        theta=theta,
        t_ref=np.asarray(t_ref, dtype=float),
        base_sales=base_sales,
        scale=scale,
    )

  def test_cost_roi_and_marginal_roi(self):
    """The cost formula, and the marginal ROI as d response / d cost."""
    rng = np.random.default_rng(20)
    for price in (False, True):
      for family, alpha in _RATE_FAMILIES:
        with self.subTest(family=family, price=price):
          theta, _, base, scale, _ = _coupled_problem(rng, price=price)
          theta = np.abs(theta)
          alpha_t, t_ref, response, cost = _coupled(
              family, alpha, theta, base, scale
          )
          model = self._model(family, alpha_t, theta, t_ref, base, scale)
          t = rng.uniform(0.01, 0.5, size=theta.size) * scale
          np.testing.assert_allclose(model.response(t), response(t))
          np.testing.assert_allclose(model.cost(t), cost(t))
          np.testing.assert_allclose(model.roi(t), response(t) / cost(t))
          step = 1e-6 * scale
          slope = (response(t + step) - response(t - step)) / (
              cost(t + step) - cost(t - step)
          )
          np.testing.assert_allclose(model.marginal_roi(t), slope, rtol=1e-5)
          # Without treatment there is no cost: the ROI is not defined there
          # and reported as inf (the unit qualifies for any threshold).
          self.assertTrue(np.all(np.isinf(model.roi(np.zeros_like(t)))))

  def test_returns_fall_as_the_treatment_grows(self):
    """ROI and marginal ROI decrease in T, also with base sales of 0."""
    rng = np.random.default_rng(21)
    shares = np.linspace(0.001, 0.9, 300)
    for price in (False, True):
      for family, alpha in _RATE_FAMILIES:
        with self.subTest(family=family, price=price):
          theta, _, base, scale, _ = _coupled_problem(rng, price=price)
          theta = np.abs(theta)
          alpha_t, t_ref, _, _ = _coupled(family, alpha, theta, base, scale)
          model = self._model(family, alpha_t, theta, t_ref, base, scale)
          roi = np.stack([model.roi(s * scale) for s in shares])
          mroi = np.stack([model.marginal_roi(s * scale) for s in shares])
          self.assertTrue(np.all(np.isfinite(roi)) and np.all(roi > 0.0))
          self.assertTrue(np.all(np.isfinite(mroi)) and np.all(mroi > 0.0))
          self.assertTrue(np.all(np.diff(roi, axis=0) < 0.0))
          self.assertTrue(np.all(np.diff(mroi, axis=0) < 0.0))
          # The last unit of cost earns less than the average one.
          self.assertTrue(np.all(mroi < roi))

  def test_roi_target_average(self):
    """Every unit sits at its cap, or where its ROI falls to ``r``."""
    rng = np.random.default_rng(22)
    r = 0.4
    seen_capped = seen_support = False
    for price in (False, True):
      for family, alpha in _RATE_FAMILIES:
        with self.subTest(family=family, price=price):
          theta, t_bar, base, scale, t_act = _coupled_problem(rng, price=price)
          alpha_t, t_ref, response, cost = _coupled(
              family, alpha, theta, base, scale
          )
          res = optimization.allocate_sales_coupled_budget(
              family, alpha_t, theta, t_bar, base, scale, cost(t_act), t_ref,
              threshold_roi=r, budget_mode="roi_target",
          )
          t_star = res.allocation
          positive = theta > 0
          self.assertTrue(np.all(t_star[~positive] == 0.0))
          self.assertTrue(np.all(t_star <= t_bar))
          self.assertTrue(np.isnan(res.budget_k))
          self.assertTrue(np.isnan(res.marginal_roi_at_optimum))
          np.testing.assert_allclose(
              res.cost, np.where(positive, cost(t_star), 0.0)
          )
          self.assertAlmostEqual(res.allocated_cost, float(res.cost.sum()))
          funded = positive & (t_star > 0.0)
          with np.errstate(divide="ignore", invalid="ignore"):
            roi_star = response(t_star) / cost(t_star)
          self.assertTrue(np.all(roi_star[funded] >= r * (1 - 1e-9)))
          # Below its support cap a unit sits on its ROI cap: where its ROI
          # falls to r, or at 0 when its ROI is below r from the start.
          below_support = positive & (t_star < t_bar * (1 - 1e-9))
          np.testing.assert_array_equal(res.capped_by_roi, below_support)
          np.testing.assert_array_equal(
              res.capped_by_support, positive & ~below_support
          )
          np.testing.assert_allclose(
              roi_star[below_support & funded], r, rtol=1e-6
          )
          unfunded = positive & (t_star == 0.0)
          tiny = 1e-9 * scale
          self.assertTrue(np.all((response(tiny) / cost(tiny))[unfunded] < r))
          seen_capped |= bool((below_support & funded).any())
          seen_support |= bool((positive & ~below_support).any())
    self.assertTrue(seen_capped and seen_support)

  def test_roi_target_marginal_maximizes_the_incremental_profit(self):
    """No treatment in ``[0, T_bar]`` earns more ``theta fbar(T) - r C(T)``."""
    rng = np.random.default_rng(23)
    r = 0.4
    steps = np.linspace(0.0, 1.0, 2001)[:, None]
    for price in (False, True):
      for family, alpha in _RATE_FAMILIES:
        with self.subTest(family=family, price=price):
          theta, t_bar, base, scale, t_act = _coupled_problem(rng, price=price)
          alpha_t, t_ref, response, cost = _coupled(
              family, alpha, theta, base, scale
          )
          args = (family, alpha_t, theta, t_bar, base, scale, cost(t_act),
                  t_ref)
          res = optimization.allocate_sales_coupled_budget(
              *args, threshold_roi=r, budget_mode="roi_target",
              threshold_roi_type="marginal",
          )
          self.assertEqual(res.threshold_roi_type, "marginal")
          t_star = res.allocation
          positive = theta > 0
          profit = response(t_star) - r * cost(t_star)
          grid = steps * t_bar
          on_grid = response(grid) - r * cost(grid)
          self.assertTrue(
              np.all(profit[positive] >= on_grid.max(axis=0)[positive] - 1e-7)
          )
          # The "average" allocation gives every unit at least as much
          # treatment, for a smaller profit.
          average = optimization.allocate_sales_coupled_budget(
              *args, threshold_roi=r, budget_mode="roi_target",
          )
          self.assertTrue(np.all(t_star <= average.allocation + 1e-12))
          self.assertLess(res.allocated_cost, average.allocated_cost)
          profit_average = (
              response(average.allocation) - r * cost(average.allocation)
          )
          self.assertGreater(
              float(profit[positive].sum()),
              float(profit_average[positive].sum()),
          )

  def test_fixed_budget(self):
    """The budget counts the cost; the marginal ROI is equal across units."""
    rng = np.random.default_rng(24)
    regimes = set()
    for family, alpha in _RATE_FAMILIES:
      for roi_type in optimization.THRESHOLD_ROI_TYPES:
        for increment in (-0.3, 20.0):
          with self.subTest(family=family, roi_type=roi_type, b=increment):
            theta, t_bar, base, scale, t_act = _coupled_problem(rng)
            alpha_t, t_ref, _, cost = _coupled(
                family, alpha, theta, base, scale
            )
            cost_actual = cost(t_act)
            cost_actual[theta <= 0] = 5.0
            args = (family, alpha_t, theta, t_bar, base, scale, cost_actual,
                    t_ref)
            res = optimization.allocate_sales_coupled_budget(
                *args, threshold_roi=0.05, budget_mode="fixed",
                budget_increment=increment, threshold_roi_type=roi_type,
            )
            positive = theta > 0
            k = (1.0 + increment) * float(cost_actual.sum())
            self.assertAlmostEqual(res.budget_k, k)
            self.assertAlmostEqual(res.budget_k_prime, k)
            t_star = res.allocation
            self.assertTrue(np.all(t_star[~positive] == 0.0))
            # The marginal ROI at the optimum is the smallest marginal ROI
            # among the funded units.
            model = self._model(family, alpha_t, np.abs(theta), t_ref, base,
                                scale)
            mroi = model.marginal_roi(t_star)
            mu = res.marginal_roi_at_optimum
            self.assertAlmostEqual(
                mu, float(mroi[positive & (t_star > 0.0)].min()), places=12
            )
            np.testing.assert_allclose(
                res.cost, np.where(positive, cost(t_star), 0.0)
            )
            self.assertAlmostEqual(res.allocated_cost, float(res.cost.sum()))
            self.assertLessEqual(res.allocated_cost, k * (1 + 1e-12))
            self.assertAlmostEqual(res.unspent_budget, k - res.allocated_cost)
            no_budget = optimization.allocate_sales_coupled_budget(
                *args, threshold_roi=0.05, budget_mode="roi_target",
                threshold_roi_type=roi_type,
            )
            if no_budget.allocated_cost <= k:
              # The budget does not bind: the allocation of roi_target.
              regimes.add("threshold")
              np.testing.assert_allclose(t_star, no_budget.allocation)
              if roi_type == "marginal":
                # A unit on its ROI cap earns the threshold on its last unit
                # of cost; no funded unit earns less.
                on_roi_cap = res.capped_by_roi & (t_star > 0.0)
                np.testing.assert_allclose(mroi[on_roi_cap], 0.05, rtol=1e-6)
                self.assertGreaterEqual(mu, 0.05 * (1 - 1e-6))
            else:
              regimes.add("budget")
              self.assertLessEqual(k - res.allocated_cost, 1e-8 * k)
              self.assertGreater(mu, 0.0)
              interior = (
                  positive
                  & (t_star > 1e-9)
                  & (t_star < res.t_bar_eff * (1 - 1e-7))
              )
              self.assertTrue(interior.any())
              np.testing.assert_allclose(mroi[interior], mu, rtol=1e-6)
              # A unit at its cap earns at least mu on its last unit of cost.
              at_cap = (
                  positive
                  & (t_star > 0.0)
                  & (t_star >= res.t_bar_eff * (1 - 1e-12))
              )
              self.assertTrue(np.all(mroi[at_cap] >= mu * (1 - 1e-9)))
    self.assertEqual(regimes, {"threshold", "budget"})

  def test_fixed_budget_beats_every_feasible_grid_point(self):
    """Two units: no feasible point of a dense grid has a larger outcome."""
    theta = np.array([40.0, 15.0])
    base = np.array([100.0, 80.0])
    scale = np.ones(2)
    t_bar = np.array([0.5, 0.4])
    cost_actual = np.array([6.0, 4.0])  # K = 10
    steps = np.linspace(0.0, 1.0, 801)
    grid_1, grid_2 = np.meshgrid(
        steps * t_bar[0], steps * t_bar[1], indexing="ij"
    )
    for family, alpha in _RATE_FAMILIES:
      with self.subTest(family=family):
        alpha_t, t_ref, response, cost = _coupled(
            family, alpha, theta, base, scale
        )

        def _unit(i, t, family=family, alpha=alpha):
          _, _, resp_i, cost_i = _coupled(
              family, alpha, theta[i], base[i], 1.0
          )
          return resp_i(t), cost_i(t)

        kpi_1, cost_1 = _unit(0, grid_1)
        kpi_2, cost_2 = _unit(1, grid_2)
        feasible = cost_1 + cost_2 <= 10.0
        res = optimization.allocate_sales_coupled_budget(
            family, alpha_t, theta, t_bar, base, scale, cost_actual, t_ref,
            threshold_roi=0.0, budget_mode="fixed",
        )
        self.assertLessEqual(res.allocated_cost, 10.0 + 1e-9)
        self.assertAlmostEqual(
            res.allocated_cost, float(cost(res.allocation).sum())
        )
        kpi = float(response(res.allocation).sum())
        self.assertGreaterEqual(
            kpi, float((kpi_1 + kpi_2)[feasible].max()) - 1e-6
        )

  def test_fixed_budget_without_reallocation(self):
    """``K' = K_+``; the cut by the ROI cap is not redistributed."""
    rng = np.random.default_rng(25)
    r = 0.4
    for family, alpha in _RATE_FAMILIES:
      with self.subTest(family=family):
        theta, t_bar, base, scale, t_act = _coupled_problem(rng)
        alpha_t, t_ref, response, cost = _coupled(
            family, alpha, theta, base, scale
        )
        cost_actual = cost(t_act)
        cost_actual[theta <= 0] = 5.0
        args = (family, alpha_t, theta, t_bar, base, scale, cost_actual, t_ref)
        res = optimization.allocate_sales_coupled_budget(
            *args, threshold_roi=r, budget_mode="fixed",
            budget_reallocate=False,
        )
        positive = theta > 0
        self.assertAlmostEqual(res.budget_k, float(cost_actual.sum()))
        self.assertAlmostEqual(
            res.budget_k_prime, float(cost_actual[positive].sum())
        )
        # The KKT allocation within K_+ and the support caps, then the cut.
        first = optimization.allocate_sales_coupled_budget(
            family, alpha_t, np.where(positive, theta, 0.0), t_bar, base,
            scale, np.where(positive, cost_actual, 0.0), t_ref,
            threshold_roi=0.0, budget_mode="fixed",
        )
        np.testing.assert_allclose(
            res.allocation, np.minimum(first.allocation, res.t_roi_cap),
            rtol=1e-6, atol=1e-9,
        )
        funded = positive & (res.allocation > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
          roi = response(res.allocation) / cost(res.allocation)
        self.assertTrue(np.all(roi[funded] >= r * (1 - 1e-9)))
        self.assertGreaterEqual(res.unspent_budget, -1e-9)

  def test_a_treatment_next_to_zero_becomes_zero(self):
    """A treatment at or below one billionth of the support cap is set to 0.

    Two units of a discount rate under a budget of a tenth of the actual
    cost.  The ``power`` family gives the second unit, whose effect is 9,000
    times smaller, a positive treatment: 1.4e-10, which is 2.8e-10 of its
    support cap.  That is no treatment.
    """
    theta = np.array([900.0, 0.1])
    t_bar = np.array([0.5, 0.5])
    base_sales = np.array([100.0, 100.0])
    for roi_type in ("average", "marginal"):
      with self.subTest(threshold_roi_type=roi_type):
        res = optimization.allocate_sales_coupled_budget(
            "power", 0.6, theta, t_bar, base_sales, np.ones(2),
            np.array([40.0, 40.0]), _RATE_T_REF, threshold_roi=0.5,
            budget_mode="fixed", budget_increment=-0.9,
            threshold_roi_type=roi_type,
        )
        self.assertEqual(res.allocation[1], 0.0)
        self.assertEqual(res.cost[1], 0.0)
        self.assertAlmostEqual(res.allocation[0], 0.025539, places=6)
        self.assertAlmostEqual(res.marginal_roi_at_optimum, 10.7676, places=4)
        self.assertLessEqual(res.allocated_cost, res.budget_k)

  def test_fixed_marginal_with_a_threshold_per_unit(self):
    """Thresholds per unit under a budget: the KKT point of the gross profit."""
    rng = np.random.default_rng(27)
    binding = set()
    for family, alpha in _RATE_FAMILIES:
      for increment, reallocate in ((-0.3, True), (-0.6, False)):
        with self.subTest(family=family, b=increment):
          theta, t_bar, base, scale, t_act = _coupled_problem(rng)
          alpha_t, t_ref, response, cost = _coupled(
              family, alpha, theta, base, scale
          )
          cost_actual = cost(t_act)
          cost_actual[theta <= 0] = 5.0
          margin = rng.uniform(0.5, 0.8, size=theta.size)
          r = optimization.threshold_from_margin(margin, "percentage")
          args = (family, alpha_t, theta, t_bar, base, scale, cost_actual,
                  t_ref)
          res = optimization.allocate_sales_coupled_budget(
              *args, threshold_roi=r, budget_mode="fixed",
              budget_increment=increment, budget_reallocate=reallocate,
              threshold_roi_type="marginal",
          )
          t_star = res.allocation
          positive = theta > 0
          # K with budget_reallocate, K_+ (the units of a positive effect
          # only) without it.
          budget = (1.0 + increment) * float(
              (cost_actual if reallocate else cost_actual[positive]).sum()
          )
          self.assertAlmostEqual(res.budget_k_prime, budget)
          self.assertLessEqual(res.allocated_cost, budget * (1 + 1e-9))
          self.assertTrue(np.all(t_star[~positive] == 0.0))
          # Every funded unit keeps a marginal ROI of r_t or more.
          model = self._model(family, alpha_t, np.abs(theta), t_ref, base,
                              scale)
          mroi = model.marginal_roi(t_star)
          funded = positive & (t_star > 0.0)
          self.assertTrue(np.all(mroi[funded] >= r[funded] * (1 - 1e-6)))
          self.assertAlmostEqual(
              res.marginal_roi_at_optimum, float(mroi[funded].min()), places=12
          )
          # KKT: m_t (marginal ROI_t - r_t) is one nu >= 0 on the funded
          # units below their support cap, and at least nu at the cap.
          nu_t = margin * (mroi - r)
          below_cap = funded & (t_star < res.t_bar * (1 - 1e-7))
          self.assertTrue(below_cap.any())
          nu = float(np.median(nu_t[below_cap]))
          tol = 1e-5 * max(nu, 1.0)
          self.assertGreaterEqual(nu, -tol)
          np.testing.assert_allclose(nu_t[below_cap], nu, atol=tol)
          self.assertTrue(np.all(nu_t[funded & ~below_cap] >= nu - tol))
          binding.add(nu > tol)

          def _profit(allocation, r=r, margin=margin, positive=positive,
                      response=response, cost=cost):
            unit_profit = margin * (response(allocation) - r * cost(allocation))
            return float(unit_profit[positive].sum())

          # One common marginal ROI within the same budget (no threshold) is
          # a feasible point: it earns no more gross profit.
          common = optimization.allocate_sales_coupled_budget(
              *args, threshold_roi=0.0, budget_mode="fixed",
              budget_increment=increment, budget_reallocate=reallocate,
          )
          self.assertGreaterEqual(
              _profit(t_star), _profit(common.allocation) - 1e-7
          )
    self.assertIn(True, binding)

  def test_fixed_marginal_threshold_per_unit_beats_every_grid_point(self):
    """Two units, margins of 70% / 50%: no split of the budget earns more."""
    theta = np.array([900.0, 900.0])
    base = np.array([700.0, 700.0])
    scale = np.ones(2)
    t_bar = np.array([0.45, 0.45])
    margin = np.array([0.7, 0.5])
    r = optimization.threshold_from_margin(margin, "percentage")
    grid = np.linspace(0.0, 0.45, 1801)
    for family, alpha in _RATE_FAMILIES:
      with self.subTest(family=family):
        alpha_t, t_ref, response, cost = _coupled(
            family, alpha, theta, base, scale
        )
        # The budget is 70% of the cost of a discount of 15% on both units.
        cost_actual = cost(np.array([0.15, 0.15]))
        budget = 0.7 * float(cost_actual.sum())
        res = optimization.allocate_sales_coupled_budget(
            family, alpha_t, theta, t_bar, base, scale, cost_actual, t_ref,
            threshold_roi=r, budget_mode="fixed", budget_increment=-0.3,
            threshold_roi_type="marginal",
        )
        self.assertLessEqual(res.allocated_cost, budget * (1 + 1e-9))
        self.assertGreaterEqual(res.allocated_cost, budget * (1 - 1e-6))

        def _unit(i, family=family, alpha=alpha):
          _, _, resp_i, cost_i = _coupled(
              family, alpha, theta[i], base[i], 1.0
          )
          cost_grid = cost_i(grid)
          return margin[i] * (resp_i(grid) - r[i] * cost_grid), cost_grid

        profit_1, cost_1 = _unit(0)
        profit_2, cost_2 = _unit(1)
        feasible = cost_1[:, None] + cost_2[None, :] <= budget
        on_grid = (profit_1[:, None] + profit_2[None, :])[feasible].max()
        profit = float(
            np.sum(
                margin * (response(res.allocation) - r * cost(res.allocation))
            )
        )
        self.assertGreaterEqual(profit, float(on_grid) - 1e-6 * abs(on_grid))
        # The unit with the larger margin gets the larger discount.
        self.assertGreater(res.allocation[0], res.allocation[1])

  def test_threshold_per_unit(self):
    """Every unit is capped by its own threshold ``r_t``."""
    rng = np.random.default_rng(26)
    for family, alpha in _RATE_FAMILIES:
      for roi_type in optimization.THRESHOLD_ROI_TYPES:
        with self.subTest(family=family, roi_type=roi_type):
          theta, t_bar, base, scale, t_act = _coupled_problem(rng, n=12)
          alpha_t, t_ref, _, cost = _coupled(family, alpha, theta, base, scale)
          cost_actual = cost(t_act)
          r_rows = rng.uniform(0.1, 1.5, size=theta.size)
          res = optimization.allocate_sales_coupled_budget(
              family, alpha_t, theta, t_bar, base, scale, cost_actual, t_ref,
              threshold_roi=r_rows, budget_mode="roi_target",
              threshold_roi_type=roi_type,
          )
          for i in range(theta.size):
            one = optimization.allocate_sales_coupled_budget(
                family, alpha_t[i : i + 1], theta[i : i + 1],
                t_bar[i : i + 1], base[i : i + 1], scale[i : i + 1],
                cost_actual[i : i + 1], t_ref[i : i + 1],
                threshold_roi=float(r_rows[i]), budget_mode="roi_target",
                threshold_roi_type=roi_type,
            )
            # A search over several units runs until its last unit is done,
            # so the two calls agree to the tolerance of the search.
            np.testing.assert_allclose(
                res.allocation[i], one.allocation[0], rtol=1e-9,
                atol=saturation.BISECTION_TOL,
            )

  def test_support_cap_stays_below_the_pole(self):
    """``d / (1 - d)`` has a pole at 1: the cap stays at 0.999 of the scale."""
    res = optimization.allocate_sales_coupled_budget(
        "exp", 5.0, np.array([1e6, 1e6]), np.array([2.0, 500.0]),
        np.array([10.0, 10.0]), np.array([1.0, 100.0]), np.array([1.0, 1.0]),
        np.array([0.3, 30.0]), threshold_roi=1e-9, budget_mode="roi_target",
    )
    np.testing.assert_allclose(res.t_bar, [0.999, 99.9])
    self.assertTrue(np.all(res.allocation <= res.t_bar))
    self.assertTrue(np.all(np.isfinite(res.cost)))

  def test_invalid_settings(self):
    """Unknown settings and values that cannot occur raise ``ValueError``."""
    args = ("exp", 5.0, np.ones(3), 0.3, np.ones(3), 1.0, np.ones(3), 0.3)
    with self.assertRaises(ValueError):
      optimization.allocate_sales_coupled_budget(
          *args, threshold_roi=0.0, budget_mode="roi_target"
      )
    with self.assertRaises(ValueError):
      optimization.allocate_sales_coupled_budget(*args, budget_mode="greedy")
    with self.assertRaises(ValueError):
      optimization.allocate_sales_coupled_budget(
          *args, threshold_roi_type="median"
      )
    with self.assertRaises(ValueError):
      optimization.allocate_sales_coupled_budget(*args, threshold_roi=-1.0)
    # The cost divides by the reference price (`scale`, argument 6) and the
    # curve by its value at `t_ref` (argument 8): each must be finite and
    # positive for every unit.
    for name, position in (("scale", 5), ("t_ref", 7)):
      for bad in (0.0, -1.0, np.nan, np.inf, np.array([1.0, 0.0, 1.0])):
        with self.subTest(argument=name, value=bad):
          broken = list(args)
          broken[position] = bad
          with self.assertRaisesRegex(ValueError, f"{name} must be finite"):
            optimization.allocate_sales_coupled_budget(*broken)


class GrossMarginTest(unittest.TestCase):
  """The gross margin, its threshold and the incremental gross profit."""

  def test_threshold_from_margin(self):
    """``1 / m`` for a cost paid on top, ``(1 - m) / m`` for a discount."""
    for ttype in ("spend", "impressions"):
      self.assertAlmostEqual(
          float(optimization.threshold_from_margin(0.4, ttype)), 2.5
      )
      self.assertEqual(float(optimization.threshold_from_margin(1, ttype)), 1.0)
      self.assertEqual(optimization.threshold_formula(ttype), "1 / m")
    for ttype in optimization.DISCOUNT_TREATMENT_TYPES:
      self.assertAlmostEqual(
          float(optimization.threshold_from_margin(0.4, ttype)), 1.5
      )
      self.assertEqual(float(optimization.threshold_from_margin(1, ttype)), 0.0)
      self.assertEqual(optimization.threshold_formula(ttype), "(1 - m) / m")
    np.testing.assert_allclose(
        optimization.threshold_from_margin(np.array([0.5, 0.25]), "price"),
        [1.0, 3.0],
    )
    np.testing.assert_allclose(
        optimization.threshold_from_margin(np.array([0.5, 0.25]), "spend"),
        [2.0, 4.0],
    )

  def test_margin_from_threshold(self):
    """The inverse of ``threshold_from_margin``, for every treatment type."""
    margin = np.array([0.2, 0.5, 0.9])
    for ttype in ("spend", "impressions", "price", "percentage"):
      with self.subTest(treatment_type=ttype):
        r = optimization.threshold_from_margin(margin, ttype)
        np.testing.assert_allclose(
            optimization.margin_from_threshold(r, ttype), margin
        )
    self.assertAlmostEqual(
        float(optimization.margin_from_threshold(2.5, "spend")), 0.4
    )
    self.assertAlmostEqual(
        float(optimization.margin_from_threshold(1.5, "percentage")), 0.4
    )
    # A threshold of 0: a discount breaks even at a margin of 100%; a cost
    # paid on top of the sales breaks even at no margin.
    self.assertEqual(
        float(optimization.margin_from_threshold(0.0, "price")), 1.0
    )
    self.assertTrue(np.isinf(optimization.margin_from_threshold(0.0, "spend")))

  def test_incremental_gross_profit(self):
    """``m KPI - cost`` outside the sales, ``m KPI - (1 - m) cost`` inside."""
    self.assertAlmostEqual(
        float(optimization.incremental_gross_profit(100.0, 30.0, 0.4, "spend")),
        10.0,
    )
    self.assertAlmostEqual(
        float(
            optimization.incremental_gross_profit(
                100.0, 30.0, 0.4, "percentage"
            )
        ),
        22.0,
    )
    # The threshold of a margin is its break-even point: a unit whose ROI
    # equals it earns no gross profit.
    margin = np.array([0.2, 0.5, 0.9])
    cost = np.array([10.0, 20.0, 30.0])
    for ttype in ("spend", "impressions", "price", "percentage"):
      with self.subTest(treatment_type=ttype):
        r = optimization.threshold_from_margin(margin, ttype)
        np.testing.assert_allclose(
            optimization.incremental_gross_profit(
                r * cost, cost, margin, ttype
            ),
            0.0,
            atol=1e-12,
        )

  def test_discount_cost_matches_sales(self):
    """A cost column equal to ``sales * d / (1 - d)``, row by row."""
    sales = np.array([100.0, 200.0, 50.0, 80.0, 100.0, 100.0, 100.0, 100.0])
    rate = np.array([0.2, 0.0, 0.1, np.nan, 0.2, 0.2, 1.0, 1.5])
    cost = np.array([
        25.0, 0.0, 5.0, 1.0, 25.0 * (1 + 5e-7), 25.0 * (1 + 1e-5), 0.0,
        # A rate of 150% is not a discount, even where the formula holds
        # (100 * 1.5 / (1 - 1.5) = -300).
        -300.0,
    ])
    np.testing.assert_array_equal(
        optimization.discount_cost_matches_sales(sales, rate, cost),
        # 5.0 is sales * d (a coupon amount), not sales * d / (1 - d) = 5.56.
        [True, True, False, False, True, False, False, False],
    )
    # What `create_amount_from_pct` computes matches by construction; a
    # missing cost does not.
    series = pd.Series(sales[:3])
    rates = pd.Series(rate[:3])
    self.assertTrue(
        optimization.discount_cost_matches_sales(
            series, rates, series * rates / (1 - rates)
        ).all()
    )
    self.assertFalse(
        optimization.discount_cost_matches_sales(
            series, rates, pd.Series([25.0, None, 5.0])
        )[1]
    )

  def test_threshold_columns(self):
    """Threshold, source, margin and implied margin of a metrics row."""
    cols = optimization.threshold_columns(2.0, None, "spend")
    self.assertEqual(cols["threshold_roi"], 2.0)
    self.assertEqual(cols["threshold_roi_min"], 2.0)
    self.assertEqual(cols["threshold_roi_max"], 2.0)
    self.assertEqual(cols["threshold_roi_source"], "opt_threshold_roi")
    self.assertIsNone(cols["threshold_roi_column"])
    self.assertIsNone(cols["gross_margin"])
    self.assertAlmostEqual(cols["implied_gross_margin"], 0.5)
    # A threshold column: its name and the range of its values; the implied
    # margin is that of the median threshold.
    cols = optimization.threshold_columns(
        np.array([2.0, 4.0, 4.0]),
        None,
        "spend",
        {"source": "opt_threshold_roi", "threshold_roi_column": "roi_floor"},
    )
    self.assertEqual(cols["threshold_roi"], 4.0)
    self.assertEqual(cols["threshold_roi_min"], 2.0)
    self.assertEqual(cols["threshold_roi_max"], 4.0)
    self.assertEqual(cols["threshold_roi_column"], "roi_floor")
    self.assertIsNone(cols["gross_margin_column"])
    self.assertAlmostEqual(cols["implied_gross_margin"], 0.25)
    # A discount breaks even at r = (1 - m) / m, i.e. m = 1 / (1 + r).
    cols = optimization.threshold_columns(
        np.full(4, 1.5), None, "percentage", {"source": "default"}
    )
    self.assertAlmostEqual(cols["implied_gross_margin"], 0.4)
    self.assertEqual(cols["threshold_roi_source"], "default")
    # No margin in (0, 1] breaks even at an ROI below 1 outside the sales.
    cols = optimization.threshold_columns(0.5, None, "impressions")
    self.assertIsNone(cols["implied_gross_margin"])
    # With a margin: its median, minimum and maximum; no implied margin.
    margin = np.array([0.25, 0.5, 0.5])
    cols = optimization.threshold_columns(
        optimization.threshold_from_margin(margin, "price"),
        margin,
        "price",
        {
            "source": "opt_gross_margin",
            "formula": "(1 - m) / m",
            "gross_margin_column": "margin",
        },
    )
    self.assertEqual(cols["threshold_roi"], 1.0)
    self.assertEqual(cols["threshold_roi_min"], 1.0)
    self.assertEqual(cols["threshold_roi_max"], 3.0)
    self.assertEqual(cols["gross_margin"], 0.5)
    self.assertEqual(cols["gross_margin_min"], 0.25)
    self.assertEqual(cols["gross_margin_max"], 0.5)
    self.assertEqual(cols["gross_margin_column"], "margin")
    self.assertEqual(cols["threshold_roi_formula"], "(1 - m) / m")
    self.assertIsNone(cols["implied_gross_margin"])

  def test_treatment_aggregation(self):
    """Impressions add up; a rate or a price gap is averaged by sales."""
    self.assertIsNone(optimization.treatment_aggregation("spend"))
    self.assertEqual(optimization.treatment_aggregation("impressions"), "sum")
    for ttype in ("price", "percentage"):
      self.assertEqual(
          optimization.treatment_aggregation(ttype), "sales_weighted_mean"
      )
    aggregate = optimization._aggregate_treatment  # pylint: disable=protected-access
    self.assertEqual(aggregate([1.0, 2.0, 3.0], None, "sum"), 6.0)
    self.assertAlmostEqual(
        aggregate([0.1, 0.3], [100.0, 300.0], "sales_weighted_mean"), 0.25
    )
    # Without positive sales: the plain mean; without rows: 0.
    self.assertAlmostEqual(
        aggregate([0.1, 0.3], [0.0, 0.0], "sales_weighted_mean"), 0.2
    )
    self.assertAlmostEqual(
        aggregate([0.1, 0.3], None, "sales_weighted_mean"), 0.2
    )
    self.assertEqual(aggregate([], [], "sales_weighted_mean"), 0.0)


def _total_row(metrics):
  return metrics[
      (metrics["target_geo"] == "all") & (metrics["target_item"] == "all")
  ].iloc[0]


def _read(out_dir, name):
  return pd.read_csv(os.path.join(out_dir, "007_optimization", name))


_IMP_KPI = "estimated_incremental_KPI_impressions"


def _impressions_frame(seed=0):
  """Geo x item x week frame of an ``impressions`` treatment and its theta.

  Eight rows have no impressions, and four rows have impressions without a
  cost (the data do not say what they cost).  Rows 1-3 are allocation units
  with ``theta < 0``.

  Args:
    seed: Seed of the random generator.

  Returns:
    ``(frame, theta)``.
  """
  rng = np.random.default_rng(seed)
  dates = pd.date_range("2022-01-03", periods=12, freq="7D")
  rows = []
  for g in range(3):
    for i in range(2):
      for d in dates:
        impressions = float(rng.gamma(2.0, 5000.0)) + 500.0
        cpm = float(rng.uniform(2.0, 8.0))
        rows.append({
            "date": d,
            "geo": f"G{g}",
            "item": f"I{i}",
            "impressions": impressions,
            "media_cost": impressions * cpm / 1000.0,
            "sales": 5000.0 + float(rng.normal()),
        })
  df = pd.DataFrame(rows)
  df.loc[df.index[::9], ["impressions", "media_cost"]] = 0.0
  df.loc[df.index[4::17], "media_cost"] = 0.0
  theta = rng.uniform(100.0, 400.0, len(df))
  theta[:5] = -1.0
  df[_IMP_KPI] = theta * saturation.normalized_saturation(
      df["impressions"].to_numpy(), "exp", 1e-4, 20000.0
  )
  return df, theta


class ImpressionsFrameTest(unittest.TestCase):
  """``optimize_saturation`` with the unit cost of every row."""

  def _run(self, df, theta, out_dir, plot=False, **kwargs):
    """Runs ``optimize_saturation`` on an impressions frame (charts mocked)."""
    kwargs.setdefault("threshold_roi", 2.0)
    call = dict(
        df_1a_consolidated=df,
        treatment="impressions",
        treatment_amt="media_cost",
        periods=(df["date"].iloc[0], df["date"].iloc[-1]),
        family="exp",
        alpha=1e-4,
        theta=theta,
        t_ref=20000.0,
        outcome_col="sales",
        treatment_type="impressions",
        cost_function=optimization.COST_FIXED_UNIT,
        date_col="date",
        geo_col="geo",
        item_col="item",
        sales_col="sales",
        out_dir=out_dir,
        **kwargs,
    )
    if plot:
      return optimization.optimize_saturation(**call)
    with mock.patch.object(optimization, "_plot_saturation_optimization"):
      return optimization.optimize_saturation(**call)

  def test_units_money_and_statistics(self):
    """Rows without treatment or cost keep theirs; the budget counts money."""
    df, theta = _impressions_frame()
    with tempfile.TemporaryDirectory() as out_dir:
      out = self._run(df, theta, out_dir)
      metrics = _read(out_dir, "optimization_metrics.csv")
    zero = (df["impressions"] == 0).to_numpy()
    no_cost = ((df["impressions"] > 0) & (df["media_cost"] == 0)).to_numpy()
    unit = ~zero & ~no_cost
    self.assertEqual(int(zero.sum()), 8)
    self.assertEqual(int(no_cost.sum()), 4)
    t_opt = out["optimized_impressions"].to_numpy()
    cost_opt = out["optimized_impressions_spend"].to_numpy()
    kpi_opt = out["optimized_incremental_KPI_impressions"].to_numpy()
    # A row without impressions stays without; a row whose cost the data do
    # not give keeps its impressions.  Neither changes its cost or its KPI.
    np.testing.assert_array_equal(t_opt[zero], 0.0)
    np.testing.assert_array_equal(t_opt[no_cost], df["impressions"][no_cost])
    np.testing.assert_array_equal(cost_opt[~unit], df["media_cost"][~unit])
    np.testing.assert_array_equal(kpi_opt[~unit], df[_IMP_KPI][~unit])
    # The cost of a unit is its unit cost times its treatment.
    unit_cost = (df["media_cost"] / df["impressions"]).to_numpy()[unit]
    np.testing.assert_allclose(cost_opt[unit], unit_cost * t_opt[unit])
    np.testing.assert_allclose(
        kpi_opt[unit],
        theta[unit]
        * saturation.normalized_saturation(t_opt[unit], "exp", 1e-4, 20000.0),
    )
    # Units with theta <= 0 get nothing; every funded unit has ROI >= r.
    self.assertTrue(np.all(t_opt[unit & (theta <= 0)] == 0.0))
    funded = unit & (t_opt > 1e-6)
    self.assertGreater(int(funded.sum()), 20)
    self.assertTrue(np.all(kpi_opt[funded] / cost_opt[funded] >= 2.0 - 1e-7))
    np.testing.assert_allclose(
        out["optimized_roi_impressions"].to_numpy()[funded],
        kpi_opt[funded] / cost_opt[funded],
    )
    # The cap is the maximum actual treatment of the geo x item cell.
    cell_max = df.groupby(["geo", "item"])["impressions"].transform("max")
    self.assertTrue(np.all(t_opt <= cell_max.to_numpy() * (1 + 1e-12)))
    # The budget is the actual cost of the allocation units.
    total = _total_row(metrics)
    self.assertEqual(total["treatment_type"], "impressions")
    self.assertEqual(total["cost_function"], "fixed_unit_cost")
    self.assertEqual(total["budget_mode"], "fixed")
    self.assertAlmostEqual(total["budget"], df["media_cost"][unit].sum())
    self.assertAlmostEqual(total["allocated_cost"], cost_opt[unit].sum())
    self.assertLessEqual(total["allocated_cost"], total["budget"] * (1 + 1e-9))
    self.assertAlmostEqual(
        total["unspent_budget"], total["budget"] - total["allocated_cost"]
    )
    self.assertEqual(int(total["n_units"]), int(unit.sum()))
    self.assertEqual(int(total["n_units_excluded_negative_roi"]), 3)
    self.assertEqual(int(total["n_rows_fixed_zero_treatment"]), 8)
    self.assertEqual(int(total["n_rows_fixed_no_cost"]), 4)
    self.assertAlmostEqual(
        total["total_cost_of_treatment_in_periods"], df["media_cost"].sum()
    )
    self.assertAlmostEqual(
        total["optimized_total_cost_of_treatment_in_periods"], cost_opt.sum()
    )
    # The threshold was given directly: the margin it would break even at.
    self.assertEqual(total["threshold_roi"], 2.0)
    self.assertEqual(total["threshold_roi_source"], "opt_threshold_roi")
    self.assertTrue(pd.isna(total["gross_margin"]))
    self.assertAlmostEqual(total["implied_gross_margin"], 0.5)
    self.assertNotIn("incremental_gross_profit_impressions", out.columns)
    # The per-geo rows add up to the total.
    by_geo = metrics[
        (metrics["target_geo"] != "all") & (metrics["target_item"] == "all")
    ]
    self.assertAlmostEqual(by_geo["budget"].sum(), total["budget"])
    self.assertEqual(int(by_geo["n_rows_fixed_zero_treatment"].sum()), 8)

  def test_treatment_chart_is_labelled_as_the_sum_of_the_impressions(self):
    """Impressions add up over the rows of a date: the y axis says so."""
    df, theta = _impressions_frame()
    y_labels = {}

    def record(figure, path, **unused_kwargs):
      y_labels[os.path.basename(path)] = figure.axes[0].get_ylabel()

    with tempfile.TemporaryDirectory() as out_dir:
      with mock.patch(
          "matplotlib.figure.Figure.savefig", autospec=True, side_effect=record
      ):
        self._run(df, theta, out_dir, plot=True)
    for prefix in ("total", "geo_G0", "item_I1"):
      self.assertEqual(
          y_labels[f"{prefix}_original_vs_optimal_treatment.png"],
          "impressions (sum)",
      )

  def test_spend_is_unchanged_by_the_cost_function(self):
    """``cost_function="treatment"`` keeps every row an allocation unit."""
    df, theta = _impressions_frame()
    # The same numbers as a spend treatment: the treatment is the money.
    spend = df.rename(columns={
        "impressions": "spend",
        _IMP_KPI: "estimated_incremental_KPI_spend",
    }).drop(columns=["media_cost"])
    with tempfile.TemporaryDirectory() as out_dir:
      with mock.patch.object(optimization, "_plot_saturation_optimization"):
        out = optimization.optimize_saturation(
            df_1a_consolidated=spend, treatment="spend", treatment_amt="spend",
            periods=(df["date"].iloc[0], df["date"].iloc[-1]), family="exp",
            alpha=1e-4, theta=theta, t_ref=20000.0, threshold_roi=0.005,
            budget_mode="roi_target", date_col="date", geo_col="geo",
            item_col="item", sales_col="sales", out_dir=out_dir,
        )
      total = _total_row(_read(out_dir, "optimization_metrics.csv"))
    self.assertEqual(total["treatment_type"], "spend")
    self.assertEqual(total["cost_function"], "treatment")
    self.assertEqual(int(total["n_units"]), len(df))
    self.assertEqual(int(total["n_rows_fixed_zero_treatment"]), 0)
    self.assertEqual(int(total["n_rows_fixed_no_cost"]), 0)
    # A row without spend may get some: Phases 1-3 estimated its response.
    zero = (spend["spend"] == 0).to_numpy()
    self.assertTrue(np.any(out["optimized_spend"].to_numpy()[zero] > 0.0))
    np.testing.assert_array_equal(
        out["optimized_spend_spend"], out["optimized_spend"]
    )

  def test_gross_margin_and_marginal_threshold(self):
    """With a margin: the profit columns; "marginal" maximizes the profit."""
    df, theta = _impressions_frame()
    record = {
        "source": "opt_gross_margin",
        "formula": "1 / m",
        "gross_margin_column": None,
    }
    profit = {}
    for roi_type in ("average", "marginal"):
      with tempfile.TemporaryDirectory() as out_dir:
        out = self._run(
            df, theta, out_dir, budget_mode="roi_target", gross_margin=0.5,
            threshold_record=record, threshold_roi_type=roi_type,
        )
        total = _total_row(_read(out_dir, "optimization_metrics.csv"))
      before = out["incremental_gross_profit_impressions"]
      after = out["optimized_incremental_gross_profit_impressions"]
      np.testing.assert_allclose(before, 0.5 * df[_IMP_KPI] - df["media_cost"])
      np.testing.assert_allclose(
          after,
          0.5 * out["optimized_incremental_KPI_impressions"]
          - out["optimized_impressions_spend"],
      )
      self.assertEqual(total["threshold_roi"], 2.0)
      self.assertEqual(total["threshold_roi_type"], roi_type)
      self.assertEqual(total["threshold_roi_source"], "opt_gross_margin")
      self.assertEqual(total["threshold_roi_formula"], "1 / m")
      self.assertEqual(total["gross_margin"], 0.5)
      self.assertTrue(pd.isna(total["implied_gross_margin"]))
      self.assertTrue(pd.isna(total["budget"]))
      self.assertAlmostEqual(
          total["incremental_gross_profit_impressions"], before.sum()
      )
      self.assertAlmostEqual(
          total["optimized_incremental_gross_profit_impressions"], after.sum()
      )
      profit[roi_type] = float(after.sum())
      if roi_type == "average":
        # Every funded unit breaks even or better (ROI >= 1 / m) ...
        units = (df["impressions"] > 0) & (df["media_cost"] > 0)
        self.assertTrue(np.all(after[units] >= -1e-7))
      else:
        # ... and "marginal" maximizes the profit of every unit: the actual
        # plan is one of the candidates, so the profit cannot fall.
        self.assertGreaterEqual(float(after.sum()), float(before.sum()))
    self.assertGreater(profit["marginal"], profit["average"])

  def test_threshold_per_row(self):
    """A gross margin per row: every row is judged by its own threshold."""
    df, theta = _impressions_frame()
    margin = np.where(df["item"] == "I0", 0.25, 0.5)
    threshold = optimization.threshold_from_margin(margin, "impressions")
    record = {
        "source": "opt_gross_margin",
        "formula": "1 / m",
        "gross_margin_column": "margin",
    }
    with tempfile.TemporaryDirectory() as out_dir:
      out = self._run(
          df, theta, out_dir, budget_mode="roi_target",
          threshold_roi=threshold, gross_margin=margin,
          threshold_record=record, threshold_roi_type="marginal",
      )
      metrics = _read(out_dir, "optimization_metrics.csv")
    total = _total_row(metrics)
    self.assertEqual(total["threshold_roi_min"], 2.0)
    self.assertEqual(total["threshold_roi_max"], 4.0)
    self.assertEqual(total["gross_margin_min"], 0.25)
    self.assertEqual(total["gross_margin_max"], 0.5)
    self.assertEqual(total["gross_margin_column"], "margin")
    by_item = metrics[
        (metrics["target_geo"] == "all") & (metrics["target_item"] != "all")
    ].set_index("target_item")
    self.assertEqual(by_item.loc["I0", "threshold_roi"], 4.0)
    self.assertEqual(by_item.loc["I1", "threshold_roi"], 2.0)
    # The rows of an item are allocated as with that item's threshold alone.
    for item, r in (("I0", 4.0), ("I1", 2.0)):
      with tempfile.TemporaryDirectory() as out_dir:
        alone = self._run(
            df, theta, out_dir, budget_mode="roi_target", threshold_roi=r,
            threshold_roi_type="marginal", opt_items=[item],
        )
      rows = (df["item"] == item).to_numpy()
      np.testing.assert_allclose(
          out["optimized_impressions"].to_numpy()[rows],
          alone["optimized_impressions"].to_numpy()[rows],
          rtol=1e-9,
      )
    np.testing.assert_allclose(
        out["optimized_incremental_gross_profit_impressions"],
        margin * out["optimized_incremental_KPI_impressions"]
        - out["optimized_impressions_spend"],
    )

  def _marginal_roi(self, df, theta, out):
    """``(marginal ROI, funded)`` of every row of an optimized frame."""
    unit = ((df["impressions"] > 0) & (df["media_cost"] > 0)).to_numpy()
    t_opt = out["optimized_impressions"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
      unit_cost = (df["media_cost"] / df["impressions"]).to_numpy()
      mroi = (
          theta
          * saturation.normalized_derivative(t_opt, "exp", 1e-4, 20000.0)
          / unit_cost
      )
    return mroi, unit & (theta > 0) & (t_opt > 0.0)

  def test_threshold_column_under_a_fixed_budget(self):
    """``fixed`` x ``"marginal"`` with a threshold per row."""
    df, theta = _impressions_frame()
    margin = np.where(df["item"] == "I0", 0.25, 0.5)
    threshold = optimization.threshold_from_margin(margin, "impressions")
    kwargs = dict(
        budget_mode="fixed",
        budget_increment=-0.5,
        threshold_roi=threshold,
        threshold_roi_type="marginal",
    )
    with tempfile.TemporaryDirectory() as out_dir:
      out = self._run(
          df, theta, out_dir,
          threshold_record={
              "source": "opt_threshold_roi",
              "threshold_roi_column": "roi_floor",
          },
          **kwargs,
      )
      total = _total_row(_read(out_dir, "optimization_metrics.csv"))
    self.assertEqual(total["threshold_roi_source"], "opt_threshold_roi")
    self.assertEqual(total["threshold_roi_column"], "roi_floor")
    self.assertEqual(total["threshold_roi_min"], 2.0)
    self.assertEqual(total["threshold_roi_max"], 4.0)
    # Without a gross margin there is no profit output.
    self.assertTrue(pd.isna(total["gross_margin"]))
    self.assertNotIn("incremental_gross_profit_impressions", out.columns)
    # The budget binds; every funded row keeps a marginal ROI above its own
    # threshold, and the smallest one is reported.
    self.assertGreaterEqual(
        total["allocated_cost"], total["budget"] * (1 - 1e-7)
    )
    self.assertLessEqual(total["allocated_cost"], total["budget"] * (1 + 1e-9))
    mroi, funded = self._marginal_roi(df, theta, out)
    self.assertTrue(np.all(mroi[funded] > threshold[funded]))
    self.assertAlmostEqual(
        total["marginal_roi_at_optimum"], float(mroi[funded].min()), places=9
    )
    # KKT: m_t (marginal ROI_t - r_t) is one value on the funded rows below
    # their support cap.
    cell_max = (
        df.groupby(["geo", "item"])["impressions"].transform("max").to_numpy()
    )
    t_opt = out["optimized_impressions"].to_numpy()
    below_cap = funded & (t_opt < cell_max * (1 - 1e-7))
    self.assertGreater(int(below_cap.sum()), 10)
    nu = (margin * (mroi - threshold))[below_cap]
    np.testing.assert_allclose(nu, np.median(nu), rtol=1e-5)
    # The gross margin column of these thresholds gives the same allocation,
    # with the profit output ...
    with tempfile.TemporaryDirectory() as out_dir:
      by_margin = self._run(
          df, theta, out_dir, gross_margin=margin,
          threshold_record={
              "source": "opt_gross_margin",
              "formula": "1 / m",
              "gross_margin_column": "margin",
          },
          **kwargs,
      )
    np.testing.assert_array_equal(
        by_margin["optimized_impressions"], out["optimized_impressions"]
    )
    profit_col = "optimized_incremental_gross_profit_impressions"
    # ... and earns more gross profit than "average" within the same budget.
    with tempfile.TemporaryDirectory() as out_dir:
      average = self._run(
          df, theta, out_dir, gross_margin=margin,
          **{**kwargs, "threshold_roi_type": "average"},
      )
    self.assertGreater(
        float(by_margin[profit_col].sum()), float(average[profit_col].sum())
    )

  def test_reallocate_within_date_keeps_the_cost_of_every_date(self):
    """``reallocate_within="date"``: the per-date budget is in money."""
    df, theta = _impressions_frame()
    unit = ((df["impressions"] > 0) & (df["media_cost"] > 0)).to_numpy()
    actual = df["media_cost"].where(unit, 0.0).groupby(df["date"]).sum()
    threshold = np.where(df["item"] == "I0", 4.0, 2.0)
    for name, kwargs in (
        ("no threshold", dict(threshold_roi=0.0)),
        (
            "threshold per row",
            dict(threshold_roi=threshold, threshold_roi_type="marginal"),
        ),
    ):
      with self.subTest(name):
        with tempfile.TemporaryDirectory() as out_dir:
          out = self._run(
              df, theta, out_dir, reallocate_within="date", **kwargs
          )
          total = _total_row(_read(out_dir, "optimization_metrics.csv"))
        spent = (
            out["optimized_impressions_spend"].where(unit, 0.0)
            .groupby(df["date"]).sum()
        )
        self.assertTrue(
            np.all(spent.to_numpy() <= actual.to_numpy() * (1 + 1e-9))
        )
        # One solve per date: the smallest marginal ROI among the funded
        # rows of every date, reported as the median with its range.
        mroi, funded = self._marginal_roi(df, theta, out)
        per_date = pd.Series(mroi[funded]).groupby(
            df["date"].to_numpy()[funded]
        ).min()
        self.assertAlmostEqual(
            total["marginal_roi_at_optimum"], per_date.median(), places=9
        )
        self.assertAlmostEqual(
            total["marginal_roi_at_optimum_min"], per_date.min(), places=9
        )
        self.assertAlmostEqual(
            total["marginal_roi_at_optimum_max"], per_date.max(), places=9
        )

  def test_reallocate_within_geo_and_item_keep_the_cost_of_every_group(self):
    """``"geo"`` / ``"item"``: the budget of a geo / an item is in money."""
    df, theta = _impressions_frame()
    unit = ((df["impressions"] > 0) & (df["media_cost"] > 0)).to_numpy()
    for scope, other in (("geo", "item"), ("item", "geo")):
      with self.subTest(scope):
        actual = df["media_cost"].where(unit, 0.0).groupby(df[scope]).sum()
        with tempfile.TemporaryDirectory() as out_dir:
          out = self._run(
              df, theta, out_dir, reallocate_within=scope, threshold_roi=0.0
          )
          metrics = _read(out_dir, "optimization_metrics.csv")
        spent = (
            out["optimized_impressions_spend"].where(unit, 0.0)
            .groupby(df[scope]).sum()
        )
        self.assertTrue(
            np.all(spent.to_numpy() <= actual.to_numpy() * (1 + 1e-9))
        )
        # One solve per geo / item.  Its row reports the smallest marginal
        # ROI among its own funded rows; the row of all units reports the
        # median of these values with their range.
        mroi, funded = self._marginal_roi(df, theta, out)
        per_group = pd.Series(mroi[funded]).groupby(
            df[scope].to_numpy()[funded]
        ).min()
        for value, expected in per_group.items():
          row = metrics[
              (metrics[f"target_{scope}"] == value)
              & (metrics[f"target_{other}"] == "all")
          ].iloc[0]
          self.assertAlmostEqual(row["budget"], actual[value])
          self.assertAlmostEqual(
              row["marginal_roi_at_optimum"], expected, places=9
          )
        total = _total_row(metrics)
        self.assertAlmostEqual(
            total["marginal_roi_at_optimum"], per_group.median(), places=9
        )
        self.assertAlmostEqual(
            total["marginal_roi_at_optimum_min"], per_group.min(), places=9
        )
        self.assertAlmostEqual(
            total["marginal_roi_at_optimum_max"], per_group.max(), places=9
        )


_DISC_KPI = "estimated_incremental_KPI_discount"


def _discount_frame(seed=0):
  """Frame of a ``percentage`` treatment whose cost is a discount on all sales.

  ``discount_cost = sales * d / (1 - d)``.  Every seventh row has no discount;
  rows 1-3 are allocation units with ``theta < 0``.

  Args:
    seed: Seed of the random generator.

  Returns:
    ``(frame, theta)``.
  """
  rng = np.random.default_rng(seed)
  dates = pd.date_range("2022-01-03", periods=12, freq="7D")
  rows = []
  for g in range(3):
    for i in range(2):
      for d in dates:
        rows.append({
            "date": d,
            "geo": f"G{g}",
            "item": f"I{i}",
            "discount": float(rng.uniform(0.02, 0.35)),
            "sales": float(rng.uniform(200.0, 400.0)),
        })
  df = pd.DataFrame(rows)
  df.loc[df.index[::7], "discount"] = 0.0
  theta = rng.uniform(20.0, 120.0, len(df))
  theta[:4] = -5.0
  df[_DISC_KPI] = theta * saturation.normalized_saturation(
      df["discount"].to_numpy(), "exp", 5.0, 0.3
  )
  df["discount_cost"] = df["sales"] * df["discount"] / (1.0 - df["discount"])
  return df, theta


class DiscountFrameTest(unittest.TestCase):
  """``optimize_saturation`` with the sales-coupled cost."""

  def _run(self, df, theta, out_dir, plot=False, **kwargs):
    """Runs ``optimize_saturation`` on a discount frame (charts mocked)."""
    kwargs.setdefault("threshold_roi", 1.5)
    kwargs.setdefault("budget_mode", "roi_target")
    kwargs.setdefault("threshold_roi_type", "marginal")
    kwargs.setdefault("treatment", "discount")
    kwargs.setdefault("treatment_amt", "discount_cost")
    kwargs.setdefault("treatment_type", "percentage")
    kwargs.setdefault("alpha", 5.0)
    kwargs.setdefault("t_ref", 0.3)
    kwargs.setdefault("sales_col", "sales")
    kwargs.setdefault("cost_function", optimization.COST_SALES_COUPLED)
    call = dict(
        df_1a_consolidated=df,
        periods=(df["date"].iloc[0], df["date"].iloc[-1]),
        family="exp",
        theta=theta,
        outcome_col="sales",
        date_col="date",
        geo_col="geo",
        item_col="item",
        out_dir=out_dir,
        **kwargs,
    )
    if plot:
      return optimization.optimize_saturation(**call)
    with mock.patch.object(optimization, "_plot_saturation_optimization"):
      return optimization.optimize_saturation(**call)

  def test_cost_follows_the_sales(self):
    """The cost of the optimized discount is charged on the optimized sales."""
    df, theta = _discount_frame()
    record = {
        "source": "opt_gross_margin",
        "formula": "(1 - m) / m",
        "gross_margin_column": None,
    }
    with tempfile.TemporaryDirectory() as out_dir:
      out = self._run(
          df, theta, out_dir, gross_margin=0.4, threshold_record=record,
          cost_record={
              "cost_column": "discount_cost",
              "n_rows_cost_formula_checked": len(df),
              "n_rows_cost_formula_match": len(df),
          },
      )
      total = _total_row(_read(out_dir, "optimization_metrics.csv"))
    unit = (df["discount"] > 0).to_numpy()
    d_opt = out["optimized_discount"].to_numpy()
    cost_opt = out["optimized_discount_spend"].to_numpy()
    kpi_opt = out["optimized_incremental_KPI_discount"].to_numpy()
    kpi = df[_DISC_KPI].to_numpy()
    # A row without discount stays without.
    np.testing.assert_array_equal(d_opt[~unit], 0.0)
    np.testing.assert_array_equal(cost_opt[~unit], 0.0)
    self.assertTrue(np.all(d_opt[unit & (theta <= 0)] == 0.0))
    # Optimized sales = sales + change of the incremental KPI; the discount
    # d / (1 - d) is charged on them.
    opt_sales = df["sales"].to_numpy() + (kpi_opt - kpi)
    np.testing.assert_allclose(out["optimized_sales"], opt_sales)
    np.testing.assert_allclose(
        cost_opt[unit], (opt_sales * d_opt / (1.0 - d_opt))[unit], rtol=1e-9
    )
    # The marginal ROI of an interior row is the threshold (central
    # differences of KPI and cost in the discount).
    base = df["sales"].to_numpy() - kpi

    def _kpi_at(d):
      return theta * saturation.normalized_saturation(d, "exp", 5.0, 0.3)

    def _cost_at(d):
      return (base + _kpi_at(d)) * d / (1.0 - d)

    cell_max = (
        df.groupby(["geo", "item"])["discount"].transform("max").to_numpy()
    )
    interior = (
        unit & (theta > 0) & (d_opt > 1e-6) & (d_opt < cell_max * (1 - 1e-9))
    )
    self.assertGreater(int(interior.sum()), 10)
    step = 1e-6
    mroi = (_kpi_at(d_opt + step) - _kpi_at(d_opt - step)) / (
        _cost_at(d_opt + step) - _cost_at(d_opt - step)
    )
    np.testing.assert_allclose(mroi[interior], 1.5, rtol=1e-5)
    # Gross profit of a discount: m KPI - (1 - m) cost.  The optimum cannot
    # earn less than the actual plan, which is one of the candidates.
    before = out["incremental_gross_profit_discount"]
    after = out["optimized_incremental_gross_profit_discount"]
    np.testing.assert_allclose(before, 0.4 * kpi - 0.6 * df["discount_cost"])
    np.testing.assert_allclose(after, 0.4 * kpi_opt - 0.6 * cost_opt)
    self.assertGreater(float(after.sum()), float(before.sum()))
    self.assertTrue(np.all(after[unit] >= before[unit] - 1e-7))
    self.assertEqual(total["treatment_type"], "percentage")
    self.assertEqual(total["cost_function"], "sales_coupled")
    self.assertEqual(total["cost_column"], "discount_cost")
    self.assertEqual(int(total["n_rows_cost_formula_checked"]), len(df))
    self.assertEqual(int(total["n_rows_cost_formula_match"]), len(df))
    self.assertEqual(total["threshold_roi"], 1.5)
    self.assertEqual(total["threshold_roi_type"], "marginal")
    self.assertEqual(total["gross_margin"], 0.4)
    self.assertTrue(pd.isna(total["budget"]))
    self.assertAlmostEqual(total["allocated_cost"], cost_opt[unit].sum())
    self.assertEqual(int(total["n_units"]), int(unit.sum()))
    self.assertEqual(
        int(total["n_rows_fixed_zero_treatment"]), int((~unit).sum())
    )
    self.assertEqual(int(total["n_units_excluded_negative_roi"]), 3)

  def test_fixed_budget_is_the_actual_discount_cost(self):
    """``fixed``: the cost of the optimized discounts stays within ``K``."""
    df, theta = _discount_frame()
    with tempfile.TemporaryDirectory() as out_dir:
      out = self._run(
          df, theta, out_dir, budget_mode="fixed", threshold_roi=0.0,
          threshold_roi_type="average",
      )
      total = _total_row(_read(out_dir, "optimization_metrics.csv"))
    unit = (df["discount"] > 0).to_numpy()
    cost_opt = out["optimized_discount_spend"].to_numpy()
    self.assertAlmostEqual(total["budget"], df["discount_cost"][unit].sum())
    self.assertAlmostEqual(total["allocated_cost"], cost_opt[unit].sum())
    # The budget binds here and is spent.
    self.assertLessEqual(total["allocated_cost"], total["budget"] * (1 + 1e-9))
    self.assertGreaterEqual(
        total["allocated_cost"], total["budget"] * (1 - 1e-7)
    )
    self.assertGreater(total["marginal_roi_at_optimum"], 0.0)
    # The same money buys a larger incremental outcome.
    self.assertGreater(
        out["optimized_incremental_KPI_discount"].sum(), df[_DISC_KPI].sum()
    )

  def test_price_gap_with_a_benchmark_price(self):
    """A price gap with benchmark 100 is the rate times 100."""
    df, theta = _discount_frame()
    gap = df.rename(columns={
        "discount": "gap",
        _DISC_KPI: "estimated_incremental_KPI_gap",
        "discount_cost": "gap_cost",
    })
    gap["gap"] = 100.0 * gap["gap"]
    gap["benchmark"] = 100.0
    with tempfile.TemporaryDirectory() as out_dir:
      rate_out = self._run(df, theta, out_dir)
    with tempfile.TemporaryDirectory() as out_dir:
      gap_out = self._run(
          gap, theta, out_dir, treatment="gap", treatment_amt="gap_cost",
          treatment_type="price", alpha=0.05, t_ref=30.0,
          cost_scale_col="benchmark",
      )
      total = _total_row(_read(out_dir, "optimization_metrics.csv"))
    np.testing.assert_allclose(
        gap_out["optimized_gap"], 100.0 * rate_out["optimized_discount"],
        rtol=1e-9, atol=1e-9,
    )
    np.testing.assert_allclose(
        gap_out["optimized_gap_spend"], rate_out["optimized_discount_spend"],
        rtol=1e-9, atol=1e-9,
    )
    self.assertEqual(total["treatment_type"], "price")
    self.assertEqual(total["cost_function"], "sales_coupled")

  def test_rows_the_cost_function_cannot_price_keep_their_treatment(self):
    """A discount of 99.9 % or more, or a missing benchmark: not a unit."""
    df, theta = _discount_frame()
    gap = df.rename(columns={
        "discount": "gap",
        _DISC_KPI: "estimated_incremental_KPI_gap",
        "discount_cost": "gap_cost",
    })
    gap["gap"] = 100.0 * gap["gap"]
    gap["benchmark"] = 100.0
    gap.loc[gap.index[1], "benchmark"] = np.nan
    gap.loc[gap.index[2], "benchmark"] = 0.0
    # The price is above the benchmark: a negative gap.
    gap.loc[gap.index[5], "gap"] = -3.0
    with tempfile.TemporaryDirectory() as out_dir:
      out = self._run(
          gap, theta, out_dir, treatment="gap", treatment_amt="gap_cost",
          treatment_type="price", alpha=0.05, t_ref=30.0,
          cost_scale_col="benchmark",
      )
      total = _total_row(_read(out_dir, "optimization_metrics.csv"))
    for row in (1, 2, 5):
      self.assertEqual(out["optimized_gap"].iloc[row], gap["gap"].iloc[row])
      self.assertEqual(
          out["optimized_gap_spend"].iloc[row], gap["gap_cost"].iloc[row]
      )
    self.assertEqual(int(total["n_rows_fixed_no_cost"]), 2)
    zero = int((gap["gap"] <= 0).sum())
    self.assertEqual(int(total["n_rows_fixed_zero_treatment"]), zero)

  def test_sales_coupled_needs_the_sales_and_the_reference_point(self):
    """Without ``t_ref``, the sales or a valid setting: ``ValueError``."""
    df, theta = _discount_frame()
    for bad in (
        {"t_ref": None},
        {"sales_col": None},
        {"sales_col": "missing"},
        {"cost_scale_col": "missing"},
        {"cost_function": "linear"},
    ):
      with self.subTest(bad=bad):
        with tempfile.TemporaryDirectory() as out_dir:
          with self.assertRaises(ValueError):
            self._run(df, theta, out_dir, **bad)

  def test_cost_function_needs_the_cost_column(self):
    """Without the cost column a treatment that is not money has no cost."""
    df, theta = _discount_frame()
    for cost_function in (
        optimization.COST_FIXED_UNIT,
        optimization.COST_SALES_COUPLED,
    ):
      with self.subTest(cost_function=cost_function):
        with tempfile.TemporaryDirectory() as out_dir:
          with self.assertRaisesRegex(
              ValueError, "treatment_amt 'no_such_column' is not a column"
          ):
            self._run(
                df, theta, out_dir, cost_function=cost_function,
                treatment_amt="no_such_column",
            )

  def test_unit_cost_of_a_coupon(self):
    """A cost column that is not a discount on all sales: its unit cost."""
    df, theta = _discount_frame()
    # A coupon that a third of the sales redeems.
    df["discount_cost"] = df["sales"] * df["discount"] / 3.0
    with tempfile.TemporaryDirectory() as out_dir:
      out = self._run(
          df, theta, out_dir, cost_function=optimization.COST_FIXED_UNIT,
          threshold_roi=3.0,
      )
      total = _total_row(_read(out_dir, "optimization_metrics.csv"))
    unit = (df["discount"] > 0).to_numpy()
    d_opt = out["optimized_discount"].to_numpy()
    np.testing.assert_array_equal(d_opt[~unit], 0.0)
    unit_cost = (df["discount_cost"] / df["discount"]).to_numpy()[unit]
    np.testing.assert_allclose(
        out["optimized_discount_spend"].to_numpy()[unit],
        unit_cost * d_opt[unit],
    )
    # theta fbar'(T) / c_t = r on interior rows.
    cell_max = (
        df.groupby(["geo", "item"])["discount"].transform("max").to_numpy()
    )
    interior = (
        unit & (theta > 0) & (d_opt > 1e-9) & (d_opt < cell_max * (1 - 1e-9))
    )
    self.assertGreater(int(interior.sum()), 10)
    mroi = (
        theta[interior]
        * saturation.normalized_derivative(d_opt[interior], "exp", 5.0, 0.3)
        / (df["discount_cost"] / df["discount"]).to_numpy()[interior]
    )
    np.testing.assert_allclose(mroi, 3.0, rtol=1e-9)
    self.assertEqual(total["cost_function"], "fixed_unit_cost")

  def test_charts_and_yearly_summary(self):
    """The charts of the spend tab plus the treatment and the profit."""
    df, theta = _discount_frame()
    with tempfile.TemporaryDirectory() as out_dir:
      with mock.patch("matplotlib.figure.Figure.savefig") as savefig:
        out = self._run(df, theta, out_dir, plot=True, gross_margin=0.4)
      yearly = _read(out_dir, optimization.YEARLY_SUMMARY_CSV)
    saved = {os.path.basename(c.args[0]) for c in savefig.call_args_list}
    for prefix in ("total", "geo_G0", "item_I1"):
      for name in (
          "original_vs_optimal_treatment.png",
          "sales.png",
          "timeseries_spend_before_after.png",
          "timeseries_incremental_effect_before_after.png",
          "timeseries_roi_before_after.png",
          "timeseries_incremental_gross_profit_before_after.png",
      ):
        self.assertIn(f"{prefix}_{name}", saved)
    # The spend-vs-estimate chart belongs to the simple optimizer.
    self.assertFalse([name for name in saved if "spend_vs_est" in name])
    self.assertEqual(
        list(yearly.columns), list(optimization.YEARLY_SUMMARY_COLUMNS)
    )
    total = yearly[
        (yearly["dimension"] == "total") & (yearly["year"] == "Total")
    ].iloc[0]
    sales = df["sales"]
    self.assertEqual(total["treatment_aggregation"], "sales_weighted_mean")
    self.assertAlmostEqual(
        total["treatment_before"], (sales * df["discount"]).sum() / sales.sum()
    )
    self.assertAlmostEqual(
        total["treatment_after"],
        (sales * out["optimized_discount"]).sum() / sales.sum(),
    )
    self.assertAlmostEqual(total["spend_before"], df["discount_cost"].sum())
    self.assertAlmostEqual(
        total["spend_after"], out["optimized_discount_spend"].sum()
    )
    self.assertAlmostEqual(
        total["incremental_gross_profit_before"],
        out["incremental_gross_profit_discount"].sum(),
    )
    self.assertAlmostEqual(
        total["incremental_gross_profit_after"],
        out["optimized_incremental_gross_profit_discount"].sum(),
    )

  def test_spend_yearly_summary_has_no_treatment_rows(self):
    """A spend treatment reports its treatment as the spend only."""
    df, theta = _discount_frame()
    spend = df.rename(columns={
        "discount": "spend",
        _DISC_KPI: "estimated_incremental_KPI_spend",
    })
    with tempfile.TemporaryDirectory() as out_dir:
      with mock.patch("matplotlib.figure.Figure.savefig") as savefig:
        self._run(
            spend, theta, out_dir, plot=True, treatment="spend",
            treatment_amt="spend", treatment_type="spend",
            cost_function=optimization.COST_TREATMENT, threshold_roi=1.0,
        )
      yearly = _read(out_dir, optimization.YEARLY_SUMMARY_CSV)
    self.assertTrue(yearly["treatment_aggregation"].isna().all())
    self.assertTrue(yearly["treatment_before"].isna().all())
    self.assertTrue(yearly["incremental_gross_profit_before"].isna().all())
    saved = {os.path.basename(c.args[0]) for c in savefig.call_args_list}
    self.assertIn("total_original_vs_optimal_treatment.png", saved)
    self.assertFalse([name for name in saved if "gross_profit" in name])


class WeightedMeanChartTest(unittest.TestCase):
  """The per-date mean of a rate with the actual sales as weights."""

  def test_with_weighted_means(self):
    """Rows of one date are averaged with their sales as weights."""
    dates = pd.to_datetime(["2022-01-03", "2022-01-03", "2022-01-10",
                            "2022-01-10"])
    subset = pd.DataFrame({
        "date": dates,
        "sales": [100.0, 300.0, 0.0, 0.0],
        "t": [0.1, 0.3, 0.2, 0.4],
        "t_opt": [0.2, 0.2, 0.0, 0.1],
    })
    df_ts = subset.groupby("date", as_index=False).sum()
    out = optimization._with_weighted_means(  # pylint: disable=protected-access
        df_ts, subset, "date", ["t", "t_opt"], "sales"
    )
    # 2022-01-03: weights 100 and 300; 2022-01-10: no sales, the plain mean.
    np.testing.assert_allclose(out["t"], [0.25, 0.3])
    np.testing.assert_allclose(out["t_opt"], [0.2, 0.05])
    # The other columns keep their sums.
    np.testing.assert_allclose(out["sales"], [400.0, 0.0])
    # Without a weight column: the plain mean of every date.
    plain = optimization._with_weighted_means(  # pylint: disable=protected-access
        df_ts, subset, "date", ["t"], None
    )
    np.testing.assert_allclose(plain["t"], [0.2, 0.3])

  def test_roi_chart_names_what_the_threshold_bounds(self):
    """The threshold line is labelled with the type of the threshold."""
    df_ts = pd.DataFrame({
        "date": pd.to_datetime(["2022-01-03", "2022-01-10"]),
        "cost": [10.0, 20.0],
        "opt_cost": [5.0, 10.0],
        "kpi": [30.0, 20.0],
        "opt_kpi": [20.0, 15.0],
    })
    cases = (
        (
            1.5,
            "marginal",
            (
                "ROI threshold = 1.5 (marginal: bounds the marginal ROI of"
                " every unit)"
            ),
        ),
        (1.5, "average",
         "ROI threshold = 1.5 (average: bounds the ROI of every unit)"),
        # The simple optimizer has one kind of threshold.
        (1.5, None, "ROI threshold = 1.5"),
    )
    for threshold, roi_type, label in cases:
      with self.subTest(roi_type=roi_type):
        with mock.patch.object(
            optimization, "_plot_before_after_panels"
        ) as panels:
          optimization.plot_roi_before_after(
              df_ts, "date", "cost", "opt_cost", "kpi", "opt_kpi", "x.png",
              "Total", threshold_roi=threshold, threshold_roi_type=roi_type,
          )
        self.assertEqual(panels.call_args.kwargs["reference"], (1.5, label))
    # A threshold per row has no single line; the title says so.
    with mock.patch.object(optimization, "_plot_before_after_panels") as panels:
      optimization.plot_roi_before_after(
          df_ts, "date", "cost", "opt_cost", "kpi", "opt_kpi", "x.png",
          "Total", threshold_roi=np.array([1.0, 2.0]),
          threshold_roi_type="marginal",
      )
    self.assertIsNone(panels.call_args.kwargs["reference"])
    self.assertIn("(Threshold=per row)", panels.call_args.kwargs["titles"][1])

  def test_roi_chart_writes_one_threshold_value_as_a_number(self):
    """An integer keeps its text; a column with one value is that value."""
    df_ts = pd.DataFrame({
        "date": pd.to_datetime(["2022-01-03", "2022-01-10"]),
        "cost": [10.0, 20.0],
        "opt_cost": [5.0, 10.0],
        "kpi": [30.0, 20.0],
        "opt_kpi": [20.0, 15.0],
    })
    cases = (
        # `opt_threshold_roi = 2` is written "2", not "2.0".
        (2, 2.0, "2"),
        # A threshold column that holds 1.5 in every row: one line at 1.5.
        (np.array([1.5, 1.5]), 1.5, "1.5"),
    )
    for threshold, value, text in cases:
      with self.subTest(threshold=threshold):
        with mock.patch.object(
            optimization, "_plot_before_after_panels"
        ) as panels:
          optimization.plot_roi_before_after(
              df_ts, "date", "cost", "opt_cost", "kpi", "opt_kpi", "x.png",
              "Total", threshold_roi=threshold,
          )
        kwargs = panels.call_args.kwargs
        self.assertEqual(
            kwargs["reference"], (value, f"ROI threshold = {text}")
        )
        self.assertEqual(
            kwargs["titles"][1],
            f"Total ROI after optimization (Threshold={text})",
        )

  def test_gross_profit_chart_uses_the_result_colours(self):
    """Red before, blue after: the colours of the incremental effect chart."""
    df_ts = pd.DataFrame({
        "date": pd.to_datetime(["2022-01-03", "2022-01-10"]),
        "profit": [3.0, -2.0],
        "opt_profit": [4.0, 0.0],
    })
    with mock.patch.object(optimization, "_plot_before_after_panels") as panels:
      optimization.plot_gross_profit_before_after(
          df_ts, "date", "profit", "opt_profit", "x.png", "Total",
          threshold_roi=1.5,
      )
    kwargs = panels.call_args.kwargs
    self.assertEqual(kwargs["colors"], ("red", "blue"))
    self.assertEqual(kwargs["y_label"], "Incremental gross profit")
    with mock.patch.object(optimization, "_plot_before_after_panels") as panels:
      optimization.plot_incremental_effect_before_after(
          df_ts, "date", "profit", "opt_profit", "x.png", "Total"
      )
    self.assertEqual(panels.call_args.kwargs["colors"], kwargs["colors"])
    self.assertEqual(panels.call_args.kwargs["fills"], kwargs["fills"])


class SimpleOptimizerNonSpendTest(unittest.TestCase):
  """The simple optimizer with a non-spend treatment and a gross margin."""

  def _run(self, df, out_dir, **kwargs):
    """Runs ``optimize`` and returns the names of the charts it saved."""
    with mock.patch("matplotlib.figure.Figure.savefig") as savefig:
      optimization.optimize(
          df_1a_consolidated=df,
          treatment="discount",
          treatment_amt="discount_cost",
          periods=(df["date"].iloc[0], df["date"].iloc[-1]),
          outcome_col="sales",
          treatment_type="percentage",
          date_col="date",
          geo_col="geo",
          item_col="item",
          sales_col="sales",
          out_dir=out_dir,
          **kwargs,
      )
    return {os.path.basename(c.args[0]) for c in savefig.call_args_list}

  def test_margin_treatment_rows_and_profit(self):
    """With a margin: the threshold of the type, kept rows, gross profit."""
    df, _ = _discount_frame()
    record = {
        "source": "opt_gross_margin",
        "formula": "(1 - m) / m",
        "gross_margin_column": None,
    }
    with tempfile.TemporaryDirectory() as out_dir:
      saved = self._run(
          df, out_dir, threshold_roi=1.5, gross_margin=0.4,
          threshold_record=record,
      )
      total = _total_row(_read(out_dir, "optimization_metrics.csv"))
      yearly = _read(out_dir, optimization.YEARLY_SUMMARY_CSV)
    kpi, cost = df[_DISC_KPI], df["discount_cost"]
    roi = (kpi / cost).where(cost != 0, 0.0)
    kept = roi >= 1.5
    self.assertTrue(kept.any() and (~kept).any())
    profit = 0.4 * kpi - 0.6 * cost
    self.assertEqual(total["treatment_type"], "percentage")
    self.assertEqual(total["threshold_roi"], 1.5)
    self.assertEqual(total["threshold_roi_source"], "opt_gross_margin")
    self.assertEqual(total["threshold_roi_formula"], "(1 - m) / m")
    self.assertEqual(total["gross_margin"], 0.4)
    self.assertAlmostEqual(
        total["optimized_total_cost_of_treatment_in_periods"], cost[kept].sum()
    )
    self.assertAlmostEqual(
        total["incremental_gross_profit_discount"], profit.sum()
    )
    self.assertAlmostEqual(
        total["optimized_incremental_gross_profit_discount"], profit[kept].sum()
    )
    # Every cut row loses money at this margin, so the profit rises.
    self.assertGreater(profit[kept].sum(), profit.sum())
    row = yearly[
        (yearly["dimension"] == "total") & (yearly["year"] == "Total")
    ].iloc[0]
    sales = df["sales"]
    self.assertEqual(row["treatment_aggregation"], "sales_weighted_mean")
    self.assertAlmostEqual(
        row["treatment_before"], (sales * df["discount"]).sum() / sales.sum()
    )
    # A cut row has no discount any more.
    self.assertAlmostEqual(
        row["treatment_after"],
        (sales * df["discount"].where(kept, 0.0)).sum() / sales.sum(),
    )
    self.assertAlmostEqual(row["incremental_gross_profit_before"], profit.sum())
    self.assertAlmostEqual(
        row["incremental_gross_profit_after"], profit[kept].sum()
    )
    self.assertIn(
        "total_timeseries_incremental_gross_profit_before_after.png", saved
    )
    self.assertIn("total_timeseries_spend_vs_est.png", saved)

  def test_without_a_margin_there_is_no_profit_output(self):
    df, _ = _discount_frame()
    with tempfile.TemporaryDirectory() as out_dir:
      saved = self._run(df, out_dir, threshold_roi=1.5)
      total = _total_row(_read(out_dir, "optimization_metrics.csv"))
      yearly = _read(out_dir, optimization.YEARLY_SUMMARY_CSV)
    self.assertTrue(pd.isna(total["gross_margin"]))
    self.assertAlmostEqual(total["implied_gross_margin"], 0.4)
    self.assertNotIn("incremental_gross_profit_discount", total.index)
    self.assertTrue(yearly["incremental_gross_profit_before"].isna().all())
    self.assertFalse(yearly["treatment_before"].isna().any())
    self.assertFalse([name for name in saved if "gross_profit" in name])

  def test_threshold_per_row(self):
    """A gross margin per row cuts every row by its own threshold."""
    df, _ = _discount_frame()
    margin = np.where(df["item"] == "I0", 0.25, 0.5)
    threshold = optimization.threshold_from_margin(margin, "percentage")
    with tempfile.TemporaryDirectory() as out_dir:
      self._run(df, out_dir, threshold_roi=threshold, gross_margin=margin)
      metrics = _read(out_dir, "optimization_metrics.csv")
    kpi, cost = df[_DISC_KPI], df["discount_cost"]
    roi = (kpi / cost).where(cost != 0, 0.0)
    kept = roi >= threshold
    total = _total_row(metrics)
    self.assertAlmostEqual(
        total["optimized_total_cost_of_treatment_in_periods"], cost[kept].sum()
    )
    self.assertEqual(total["threshold_roi_min"], 1.0)
    self.assertEqual(total["threshold_roi_max"], 3.0)
    with self.assertRaises(ValueError):
      with tempfile.TemporaryDirectory() as out_dir:
        self._run(df, out_dir, threshold_roi=threshold[:5])


if __name__ == "__main__":
  unittest.main()
