"""Regression tests for native-grid PCA selection and frozen-model inference."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from turbopdz import TurboPDZ
from turbopdz.calibration import Calibration
from turbopdz.config import semantic_fingerprint, validate_config
from turbopdz.evaluation.diagnostics import pc_loading_table
from turbopdz.preprocessing import Preprocessor
from turbopdz.synthetic import make_synthetic_dataset


def test_pca_mask_uses_only_fit_rows_and_preserves_native_grid(tmp_path):
    t = np.linspace(0.1, 0.8, 8)
    pdf = np.column_stack([t, np.ones(8), t**2, np.arange(8) == 0, t * 1e-12, np.zeros(8)])
    original = pdf.copy()
    features = pd.DataFrame({"mag": 20 + t})
    pp = Preprocessor.fit(pdf, features, variance=2)
    np.testing.assert_array_equal(pdf, original)
    np.testing.assert_array_equal(pp.pca_mask, [True, False, True, False, False, False])
    assert pp.pca.n_features_in_ == 2
    assert pp.guarded_bins == (1, 3, 4, 5)

    pp.save(tmp_path / "pp.npz")
    loaded = Preprocessor.load(tmp_path / "pp.npz")
    np.testing.assert_array_equal(loaded.pca_mask, pp.pca_mask)
    assert loaded.pca.n_samples_ == len(pdf)
    future = pdf.copy()
    future[:, ~pp.pca_mask] = 0.7
    # Previously unseen probability in an excluded bin cannot change PCA.
    np.testing.assert_array_equal(loaded.transform(future, features), pp.transform(pdf, features))
    table = pc_loading_table(loaded, np.arange(pdf.shape[1]), [0])
    np.testing.assert_array_equal(table.z, np.arange(pdf.shape[1]))
    assert (table.loc[~pp.pca_mask, ["standardized_loading", "pdz_loading"]] == 0).all().all()
    np.testing.assert_array_equal(table.standardized_loading[pp.pca_mask], pp.pca.components_[0])


def test_mask_settings_are_explicit_and_affect_study_compatibility():
    config = validate_config({})
    changed = validate_config({"features": {"pca_min_nonzero": 4}})
    assert semantic_fingerprint(changed, "sample", "split") != semantic_fingerprint(config, "sample", "split")
    for key, value in (("pca_min_nonzero", 0), ("pca_min_nonzero", True),
                       ("pca_min_relative_std", -1), ("pca_min_relative_std", np.nan)):
        with pytest.raises(ValueError, match=key):
            validate_config({"features": {"sigmaml": {key: value}}})
    pdf = np.ones((8, 3))
    features = pd.DataFrame({"mag": np.arange(8)})
    with pytest.raises(ValueError, match="No supported"):
        Preprocessor.fit(pdf, features)
    disabled = Preprocessor.fit(pdf, features, use_pca=False)
    assert not np.any(disabled.pca_flags(pdf))
    assert disabled.transform(pdf, features).shape == (8, 1)


def test_extreme_is_advisory_for_ordinary_bins():
    pdf = np.column_stack([np.linspace(0.1, 0.2, 10), np.linspace(0.9, 0.8, 10)])
    pp = Preprocessor.fit(pdf, pd.DataFrame(index=range(len(pdf))))
    future = np.array([[0.15, 0.85], [0.9, 0.1]])
    extreme, invalid = pp.pca_flags(future)
    np.testing.assert_array_equal(extreme, [False, True])
    assert not invalid.any()
    assert np.isfinite(pp.transform(future, pd.DataFrame(index=range(2)))).all()
    # Ordinary bins are still unsafe when float32 loses unit resolution.
    assert pp.pca_flags(np.array([[1e7, 0.]]))[1].item()


def _legacy_preprocessor(tmp_path):
    data = make_synthetic_dataset(32, 8)
    features = data.observables[["i_cmodel_mag"]]
    values = data.pdz.copy()
    values[:, -1] = 0
    values[0, -1] = 1
    pp = Preprocessor.fit(values, features, pca_min_nonzero=1)
    assert pp.pca_mask.all()
    pp.save(tmp_path / "full.npz")
    # Recreate the old layout with a single tiny positive training value.
    # Rescaling a column rescales its moments, leaving standardized PCA unchanged.
    with np.load(tmp_path / "full.npz", allow_pickle=False) as saved:
        legacy = {k: saved[k] for k in saved.files if k not in {"pca_mask", "pca_n_samples"}}
    for name in ("pdf_mean_", "pdf_scale_"):
        legacy[name][-1] *= 1e-42
    legacy["pdf_var_"][-1] *= 1e-84
    legacy["guarded_bins"] = np.array([0])
    np.savez(tmp_path / "old.npz", **legacy)
    return Preprocessor.load(tmp_path / "old.npz")


@pytest.mark.parametrize("unsafe_track", ["zml", "sigmaml", "zml_only"])
def test_unsafe_rows_are_isolated_before_either_network(tmp_path, unsafe_track):
    data = make_synthetic_dataset(32, 8)
    pp = _legacy_preprocessor(tmp_path)
    assert pp.pca_mask is None and pp.pca.n_samples_ == 32
    assert pp.pca.n_features_in_ == 8  # Legacy guarded_bins were never removed.
    obs = data.observables[["i_cmodel_mag"]]
    ordinary = Preprocessor.fit(data.pdz, obs, use_pca=False)
    pipeline = TurboPDZ()
    pipeline.z_grid = data.z_grid
    pipeline.z_max = data.z_grid[-1]
    pipeline.zml_info = pipeline.sigma_info = {
        "features": {"descriptor_groups": [], "extra_columns": ["i_cmodel_mag"]},
        "representation": "mass",
    }
    pipeline.zml_pp = ordinary if unsafe_track == "sigmaml" else pp
    pipeline.sigma_pp = pp if unsafe_track == "sigmaml" else ordinary
    pipeline.zml_model = lambda x, training: x[:, 0]
    pipeline.sigma_model = None if unsafe_track == "zml_only" else lambda x, training: np.full(len(x), -3.)
    pipeline.calibration = Calibration(np.array([0.1]), np.ones(1), np.array([0.1, 0.2]), 1e-5)
    pdf = data.pdz[:6].copy()
    pdf[:, -1] = [0, 1e-12, 1e-5, 1e-12, 0, 0]
    bad = pdf[:, -1] > 0
    ids = np.arange(6)[::-1]
    reference = pipeline.predict(pdf[~bad], data.z_grid, obs.iloc[:6][~bad], object_id=ids[~bad])
    with pytest.raises(ValueError, match="Unsafe PDZ"):
        pp.transform(pdf, obs.iloc[:6])
    with np.errstate(over="raise", divide="raise"), pytest.warns(RuntimeWarning, match="3 of 6") as caught:
        result = pipeline.predict(pdf, data.z_grid, obs.iloc[:6], object_id=ids, batch_size=2,
                                  include_pca_flags=True, include_sigma_flag=True)
    assert len(caught) == 1
    np.testing.assert_array_equal(result.object_id, ids)
    np.testing.assert_array_equal(result.pdz_pca_invalid, bad)
    assert result.pdz_pca_extreme[bad].all()
    assert result.loc[bad, reference.columns[1:]].isna().all().all()
    pd.testing.assert_frame_equal(result.loc[~bad, reference.columns].reset_index(drop=True), reference,
                                  check_exact=True)
    with pytest.warns(RuntimeWarning, match="3 of 6"):
        default = pipeline.predict(pdf, data.z_grid, obs.iloc[:6], object_id=ids)
    pd.testing.assert_frame_equal(default, result[reference.columns], check_exact=True)
    if pipeline.sigma_model is not None:
        assert not result.sigma_ml_out_of_range.any()
    empty = pipeline.predict(pdf[:0], data.z_grid, include_pca_flags=True, include_sigma_flag=True)
    assert empty.columns.tolist() == result.columns.tolist()


def test_published_mizuki_extrema_and_overflow_guard():
    root = Path(__file__).resolve().parents[1] / "artifacts/hsc-pdr3/mizuki-dud"
    if not root.exists():
        pytest.skip("Model binaries are separate from Python distributions")
    for track in ("zml", "sigmaml"):
        pp = Preprocessor.load(root / track / "preprocessor.npz")
        assert pp.pca.n_samples_ == 117877
        pdf = np.zeros((4, 701))
        # Includes the largest observed training mass at z=6.10 and both failure regimes.
        pdf[:, 610] = [0., 1.1308478607101274e-42, 1e-12, 1e-5]
        pdf[:, 50] = 1.0 - pdf[:, 610]
        with np.errstate(over="raise", divide="raise"):
            _, invalid = pp.pca_flags(pdf)
        np.testing.assert_array_equal(invalid, [False, False, True, True])
