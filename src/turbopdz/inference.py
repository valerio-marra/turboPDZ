"""Chunked inference from hash-verified zML/sigmaML bundles."""

from __future__ import annotations
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .artifacts import load_manifest, file_sha256
from .data import PDZDataset
from .features import feature_table
from .preprocessing import Preprocessor
from .calibration import Calibration, bound_log_scale, log_to_scale


class TurboPDZ:
    """Loaded pipeline; no Optuna database or training catalogs are required."""

    @classmethod
    def load(cls, directory: str | Path, *, verify: bool = True) -> "TurboPDZ":
        """Load a combined bundle containing ``zml/`` and optional ``sigmaml/``."""
        from .training.common import tensorflow
        root = Path(directory)
        result = cls()
        if (root / "zml").is_dir() and (root / "manifest.json").is_file():
            load_manifest(root, verify=verify)
        zroot = root / "zml" if (root / "zml").is_dir() else root
        result.zml_info = load_manifest(zroot, verify=verify)
        result.zml_model = tensorflow().keras.models.load_model(zroot / "model.keras", compile=False)
        result.zml_pp = Preprocessor.load(zroot / "preprocessor.npz")
        with np.load(zroot / "grid.npz", allow_pickle=False) as arrays:
            result.z_grid = arrays["z_grid"].copy()
        result.sigma_model = result.sigma_info = result.sigma_pp = result.calibration = None
        sroot = root / "sigmaml"
        if sroot.is_dir():
            result.sigma_info = load_manifest(sroot, verify=verify)
            if result.sigma_info["parent_zml_manifest_hash"] != file_sha256(zroot / "manifest.json"):
                raise ValueError("sigmaML bundle references a different zML model")
            with np.load(sroot / "grid.npz", allow_pickle=False) as arrays:
                if not np.array_equal(arrays["z_grid"], result.z_grid):
                    raise ValueError("zML and sigmaML use different redshift grids")
            result.sigma_model = tensorflow().keras.models.load_model(sroot / "model.keras", compile=False)
            result.sigma_pp = Preprocessor.load(sroot / "preprocessor.npz")
            result.calibration = Calibration.load(sroot / "calibration.npz")
            # The final zML Rescaling layer includes any configured override of the grid maximum.
            result.z_max = float(result.zml_model.layers[-1].scale)
        result.applicability = None
        if (root / "applicability.npz").is_file():
            from .applicability import ApplicabilityReference
            result.applicability = ApplicabilityReference.load(root / "applicability.npz")
        return result

    def _sigma_predictions(self, log_scale: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Decode raw scale, calibrated scale, reliability and out-of-range mask together."""
        bounded, outside = bound_log_scale(log_scale, epsilon=self.calibration.epsilon, z_max=self.z_max)
        raw = log_to_scale(bounded, self.calibration.epsilon)
        calibrated = self.calibration.apply(raw)
        reliability = self.calibration.reliability(calibrated)
        reliability[outside] = 0.0
        return raw, calibrated, reliability, outside

    def predict(self, pdz: np.ndarray, z_grid: np.ndarray, observables: pd.DataFrame | None = None,
                *, object_id: np.ndarray | None = None, representation: str | None = None,
                batch_size: int = 4096, precomputed_descriptors: pd.DataFrame | None = None,
                applicability: bool = False, include_sigma_flag: bool = False,
                include_pca_flags: bool = False) -> pd.DataFrame:
        """Return aligned z_ml, sigma_ml, and r_ml; optionally attach support flags.

        Precomputed descriptors are an explicit compatibility shortcut and
        must have been computed with the bundle's documented descriptor policy.
        Missing selected observables raise; no catalog rows are silently dropped.
        With sigmaML, include_sigma_flag adds a boolean sigma_ml_out_of_range
        column identifying predictions assigned zero reliability by the range check.
        Unsafe PCA inputs keep their IDs and receive NaN predictions. Request
        include_pca_flags for pdz_pca_extreme and pdz_pca_invalid on each row.
        """
        from .training.common import predict_model
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        grid = np.asarray(z_grid, dtype=float)
        if grid.shape != self.z_grid.shape or not np.allclose(grid, self.z_grid, rtol=1e-7, atol=1e-8):
            raise ValueError("Native redshift grid differs from training; no implicit regridding")
        representation = representation or self.zml_info["representation"]
        if representation != self.zml_info["representation"]:
            raise ValueError("PDZ mass/density convention differs from training")
        n = len(pdz)
        frame = pd.DataFrame(index=np.arange(n)) if observables is None else observables.reset_index(drop=True)
        ids = np.arange(n) if object_id is None else np.asarray(object_id)
        if len(frame) != n or ids.shape != (n,) or pd.Index(ids).has_duplicates:
            raise ValueError("Observables and unique IDs must match PDZ rows")
        if precomputed_descriptors is not None and len(precomputed_descriptors) != n:
            raise ValueError("Precomputed descriptors must be row aligned")
        rows = []
        n_outside = n_invalid = 0
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            obs = frame.iloc[start:stop].reset_index(drop=True).copy()
            if precomputed_descriptors is not None:
                for name in precomputed_descriptors:
                    obs[name] = precomputed_descriptors[name].iloc[start:stop].to_numpy()
            data = PDZDataset(pdz[start:stop], grid, obs, ids[start:stop], representation=representation)
            extreme, invalid = self.zml_pp.pca_flags(data.pdz)
            if self.sigma_model is not None:
                sigma_extreme, sigma_invalid = self.sigma_pp.pca_flags(data.pdz)
                extreme |= sigma_extreme
                invalid |= sigma_invalid
            n_invalid += np.count_nonzero(invalid)
            result = pd.DataFrame({"object_id": data.object_id})
            if invalid.any():
                data = data.subset(np.flatnonzero(~invalid))

            def predict_track(model, pp, info):
                if not len(data.pdz):
                    return np.empty(0, dtype=np.float32)
                config = dict(info["features"])
                if precomputed_descriptors is not None:
                    config["descriptor_source"] = "observables"
                features = feature_table(data, config)
                return predict_model(model, pp._transform_checked(data.pdz, features), batch_size)

            def aligned(values, fill=np.nan):
                if not invalid.any():
                    return values
                output = np.full(len(invalid), fill, dtype=values.dtype)
                output[~invalid] = values
                return output

            result["z_ml"] = aligned(predict_track(self.zml_model, self.zml_pp, self.zml_info))
            if self.sigma_model is not None:
                log_scale = predict_track(self.sigma_model, self.sigma_pp, self.sigma_info)
                _, scale, reliability, outside = self._sigma_predictions(log_scale)
                result["sigma_ml"] = aligned(scale)
                result["r_ml"] = aligned(reliability)
                n_outside += np.count_nonzero(outside)
                if include_sigma_flag:
                    result["sigma_ml_out_of_range"] = aligned(outside, False)
            if include_pca_flags:
                result["pdz_pca_extreme"] = extreme
                result["pdz_pca_invalid"] = invalid
            if applicability:
                if self.applicability is None:
                    raise ValueError("No applicability reference attached to this bundle")
                from .applicability import compute_applicability_flags
                result = pd.concat([result, compute_applicability_flags(obs, self.applicability)], axis=1)
            rows.append(result)
        if n_invalid:
            warnings.warn(
                f"{n_invalid} of {n} rows had unsafe PDZ scaling before PCA and received NaN predictions. "
                "Use include_pca_flags=True to identify these rows.",
                RuntimeWarning, stacklevel=2,
            )
        if n_outside:
            warnings.warn(
                f"{n_outside} of {n - n_invalid} sigmaML predictions fell outside the attainable log-error range "
                "and received the maximum raw error and r_ml=0. "
                "Use include_sigma_flag=True to identify these rows.",
                RuntimeWarning, stacklevel=2,
            )
        if rows:
            return pd.concat(rows, ignore_index=True)
        empty = pd.DataFrame(columns=["object_id", "z_ml"])
        if self.sigma_model is not None:
            empty["sigma_ml"] = pd.Series(dtype=float)
            empty["r_ml"] = pd.Series(dtype=float)
        if include_sigma_flag and self.sigma_model is not None:
            empty["sigma_ml_out_of_range"] = pd.Series(dtype=bool)
        if include_pca_flags:
            empty["pdz_pca_extreme"] = pd.Series(dtype=bool)
            empty["pdz_pca_invalid"] = pd.Series(dtype=bool)
        return empty
