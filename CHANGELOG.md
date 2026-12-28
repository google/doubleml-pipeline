# Changelog

<!--
This changelog uses one `## [X.Y.Z] - YYYY-MM-DD` heading per release so
.github/workflows/release.yml can copy that section directly into the GitHub
Release notes when pyproject.toml is bumped.

To cut a new release (for example, `0.2.8` -> `0.2.9`):
* Add a new `## [0.2.9] - YYYY-MM-DD` heading above the previous release and
  list the user-visible changes since that release beneath it.
* Add the release reference link at the bottom of this file:
  `[0.2.9]: https://github.com/google/doubleml-pipeline/releases/tag/v0.2.9`
-->

All notable changes to `doubleml-pipeline` are documented in this file. Entries
begin with version `0.2.8`; for earlier releases, see the commit history.

## [0.2.8] - 2026-12-27

*   **Breaking change:** Remove implicit Phase 0 features from `RidgeCVLearner`
    during small-sample saturation parameter selection
    (`n_sel < small_sample_threshold`, default `2000`, with
    `small_sample_model = "ridge_cv"`). `RidgeCVLearner` now receives the exact
    same numeric `x_cols` matrix as every other Stage B learner instead of
    silently appending one-hot `item_col` and `geo_col` dummies plus six annual
    Fourier terms from `date_col`, while fitting cubic B-splines
    (`SPLINE_DF = 5`, `SPLINE_DEGREE = 3`) per training fold on columns with
    more than `6` distinct values. On small-sample panels (`n_sel < 2000`), add
    item, geo, or seasonality covariates to `x_cols_list` (or `x_cols`)
    explicitly if they explain outcome or treatment variance.
    *   Removed `FOURIER_ORDER` and `build_small_sample_features` from
        `doubleml_pipeline.models.saturation`.
    *   Removed the `spline_cols` and `n_features` constructor arguments from
        `RidgeCVLearner()`; passing them now raises `TypeError`.
    *   Removed `uses_small_sample_features` from `StageBLearners` and the
        optional `small_sample_spline_cols` and `small_sample_n_features`
        parameters from `resolve_stage_b_learners`; passing them now raises
        `TypeError`.
    *   Removed the optional `item_col`, `geo_col`, and `date_col` parameters
        from `doubleml_pipeline.evaluation.alpha_selection.select_alpha`;
        passing them now raises `TypeError`. `CausalWorkflowOrchestrator` keeps
        its own constructor signature and defaults unchanged.
    *   Updated `RidgeCVLearner.describe()` (recorded under
        `learners.y_model.params.features` and
        `learners.t_model.params.features` in `summary_alpha_selection.json`) to
        `"numeric covariates (x_cols) + per-fold cubic B-splines (5 df when nunique > 6)"`.
*   Fix non-`spend` (`percentage`, `impressions`, `price`) lagged-treatment
    spend double-counting and redundant ROI chart generation in Phase 4 and HTML
    reports. Add
    `doubleml_pipeline.preprocessing.features.primary_treatments(columns)` to
    pick one representative treatment per base channel (smallest lag order via
    `split_lag`), counting monetary spend once per base channel in HTML `Total`
    spend and ROI (overall, per-geo, and per-item), Phase 4 `total_input`
    totals, CATE total charts, and `005_prior` / `extract_priors` (using the
    lowest-order modeled lag for lag-only runs). Secondary lags no longer write
    duplicate `step4_consolidated_results/roi_output/<lag>/` chart sets,
    `006_updated_prior` outputs, duplicate missing-spend warnings, or empty
    `roi_output_001..007` HTML tabs (omitted tabs are listed in the note), while
    row-level `roi_amount_based_<d_col>` columns remain in
    `step4_consolidated_results/consolidated_1a_full_df.csv`.
*   Align HTML report tabs and Phase 4 PNG and directory creation with
    configured dimensions (`date_col`, `geo_col`, `item_col`, `run_sensitivity`,
    `optimize`, `treatment_spend_cols`, and `sales_col`). `generate_html_report`
    now emits tab buttons and panels from one registration list with a null
    guard in `openTab()` (fixing JavaScript `TypeError` on missing tabs), lists
    omitted tabs grouped by reason above the tab bar, omits `001_total`
    time-series controls when `date_col` is `None`, renders one `005_prior`
    chart per base treatment, and skips creating empty Phase 4 graph or ROI
    subdirectories and unused `"All"` fallback charts in `004_roi_by_geo/`.
    `metadata.json` (in `output_dir`) adds `sales_col` and `run_sensitivity`
    while staying compatible with older metadata files.
*   Update stale spend-only notes in `docs/saturation.md` so the opening tip and
    Phase 4 outputs section state that saturation DML and the saturation-aware
    optimizer (including `<prefix>_original_vs_optimal_treatment.png`) support
    all four `treatment_types` (`"spend"`, `"impressions"`, `"price"`, and
    `"percentage"`).
*   Add automated GitHub Release creation to `.github/workflows/release.yml`
    when `pyproject.toml` is updated on `main`, copying release notes directly
    from the matching version section of `CHANGELOG.md` and using the
    commit-title list only if that version is not yet listed.

[0.2.8]: https://github.com/google/doubleml-pipeline/releases/tag/v0.2.8
