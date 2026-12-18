"""Fold-fitted scaling and PCA with explicit native-grid bin selection."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


_F32 = np.finfo(np.float32)
DEFAULT_MIN_NONZERO = 2
DEFAULT_MIN_RELATIVE_STD = float(_F32.eps)


def validate_pca_limits(min_nonzero: int, min_relative_std: float) -> None:
    """Validate the per-fold bin selection settings."""
    if isinstance(min_nonzero, bool) or not isinstance(min_nonzero, int) or min_nonzero < 1:
        raise ValueError("pca_min_nonzero must be a positive integer")
    if (isinstance(min_relative_std, bool) or not isinstance(min_relative_std, (int, float))
            or not 0 <= min_relative_std < 1):
        raise ValueError("pca_min_relative_std must be in [0, 1)")


def _pca_fit_size(pca: PCA) -> int:
    """Recover the sample count omitted by legacy unweighted sklearn PCA exports."""
    # Each nonzero singular value obeys S**2 = (n_fit - 1) * explained_variance.
    variance = pca.explained_variance_.astype(float)
    positive = variance > 0
    if not positive.any():
        raise ValueError("Cannot infer training size from a degenerate PCA")
    singular = pca.singular_values_[positive].astype(float)
    return 1 + int(np.rint(np.median(singular**2 / variance[positive])))


@dataclass
class Preprocessor:
    """Fitted input schema, imputation, scalers, and optional PDZ PCA."""

    feature_names: tuple[str, ...]
    feature_fill: np.ndarray
    sc_feats: StandardScaler | None
    sc_pdf: StandardScaler | None
    pca: PCA | None
    guarded_bins: tuple[int, ...] = ()
    missing_policy: str = "raise"
    pca_mask: np.ndarray | None = None

    @classmethod
    def fit(cls, pdz: np.ndarray, features: pd.DataFrame, *, variance: float | int = 0.99,
            use_pca: bool = True, missing: str = "raise", seed: int = 50,
            pca_min_nonzero: int = DEFAULT_MIN_NONZERO,
            pca_min_relative_std: float = DEFAULT_MIN_RELATIVE_STD) -> "Preprocessor":
        """Fit on training rows only, learning a bin mask for the PCA block alone."""
        validate_pca_limits(pca_min_nonzero, pca_min_relative_std)
        feats = features.to_numpy(dtype=np.float64)
        if missing not in {"raise", "median"}:
            raise ValueError("missing must be 'raise' or 'median'")
        if missing == "raise" and not np.isfinite(feats).all():
            raise ValueError("Selected features contain missing values; choose an explicit policy")
        fill = np.nanmedian(np.where(np.isfinite(feats), feats, np.nan), axis=0) if missing == "median" else np.zeros(feats.shape[1])
        if not np.isfinite(fill).all():
            raise ValueError("Cannot impute a feature missing in every training row")
        feats = np.where(np.isfinite(feats), feats, fill)
        sc_feats = StandardScaler().fit(feats.astype(np.float32)) if feats.shape[1] else None
        sc_pdf = pca = mask = None
        guarded = ()
        if use_pca:
            pdf = np.asarray(pdz, dtype=np.float32)
            sc_pdf = StandardScaler().fit(pdf)
            # StandardScaler uses scale=1 for constant columns, so inspect variance.
            std = np.sqrt(sc_pdf.var_)
            mask = ((np.count_nonzero(pdf, axis=0) >= pca_min_nonzero)
                    & (std >= _F32.tiny) & (std > pca_min_relative_std * std.max()))
            if not mask.any():
                raise ValueError("No supported PDZ bins for PCA in this fit. Check the data or disable pdz_pca.")
            guarded = tuple(int(i) for i in np.flatnonzero(~mask))
            # Keep the scaler on the native grid for diagnostics. Never divide by
            # an excluded scale, even when future PDZs populate those bins.
            sc_pdf.scale_[~mask] = 1.0
            scaled = sc_pdf.transform(pdf)
            if guarded:
                scaled = scaled[:, mask]
            if not np.isfinite(scaled).all():
                raise ValueError("Non-finite scaled PDZ values after float32 guard")
            if isinstance(variance, float) and variance == 1.0:
                variance = None
            pca = PCA(n_components=variance, svd_solver="full", random_state=seed).fit(scaled)
        if sc_feats is None and pca is None:
            raise ValueError("At least one feature or the PDZ-PCA block is required")
        return cls(tuple(features.columns), fill, sc_feats, sc_pdf, pca, guarded, missing, mask)

    def pca_flags(self, pdz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return per-row (extreme, invalid) flags before any float32 division.

        A standardized training column with population variance one cannot
        exceed sqrt(n_fit - 1) in absolute value. Crossing that envelope is
        diagnostic on ordinary bins and unsafe on numerically fragile bins.
        """
        if self.pca is None:
            return np.zeros(len(pdz), dtype=bool), np.zeros(len(pdz), dtype=bool)
        scale = self.sc_pdf.scale_
        mean = self.sc_pdf.mean_
        if pdz.ndim != 2 or pdz.shape[1] != len(scale):
            raise ValueError("PDZ width differs from the fitted native grid")
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid PDZ scaler denominators")
        active = self.pca_mask if self.pca_mask is not None else np.ones(len(scale), dtype=bool)
        fragile = (scale < _F32.tiny) | (scale <= _F32.eps * np.sqrt(self.sc_pdf.var_.max()))
        # Allow rounding of a training extremum in a serialized float32 PCA.
        bound = np.sqrt(self.pca.n_samples_ - 1) * (1 + 4 * _F32.eps)
        # At 1/eps a float32 standardized coordinate loses sub-unit resolution.
        limit = np.where(fragile, bound, 1.0 / _F32.eps)

        def exceeds(width: np.ndarray | float) -> np.ndarray:
            radius = np.where(active, scale * width, np.inf)
            upper = np.minimum(mean + radius, _F32.max)
            return (pdz > upper).any(axis=1) | (pdz < mean - radius).any(axis=1)

        invalid = exceeds(limit)
        return exceeds(bound) | invalid, invalid

    def transform(self, pdz: np.ndarray, features: pd.DataFrame) -> np.ndarray:
        """Apply the fitted transforms, rejecting an unsafe cohort before scaling."""
        if self.pca is not None and self.pca_flags(pdz)[1].any():
            raise ValueError("Unsafe PDZ scaling before PCA. Inspect Preprocessor.pca_flags for affected rows.")
        return self._transform_checked(pdz, features)

    def _transform_checked(self, pdz: np.ndarray, features: pd.DataFrame) -> np.ndarray:
        """Transform rows already checked by pca_flags on this preprocessor."""
        if tuple(features.columns) != self.feature_names:
            raise ValueError("Feature order/schema differs from the trained model")
        feats = features.to_numpy(dtype=np.float64)
        if self.missing_policy == "raise" and not np.isfinite(feats).all():
            raise ValueError("Selected features contain missing values; model was fitted without imputation")
        feats = np.where(np.isfinite(feats), feats, self.feature_fill).astype(np.float32)
        parts = []
        if self.sc_feats is not None:
            parts.append(self.sc_feats.transform(feats))
        if self.pca is not None:
            scaled = self.sc_pdf.transform(np.asarray(pdz, dtype=np.float32))
            if self.pca_mask is not None and not self.pca_mask.all():
                scaled = scaled[:, self.pca_mask]
            parts.append(self.pca.transform(scaled))
        result = np.concatenate(parts, axis=1).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite model inputs after preprocessing")
        return result

    def save(self, path: str | Path) -> None:
        """Save scaler/PCA arrays without executable pickle state."""
        arrays = {"feature_names": np.asarray(self.feature_names, dtype=str),
                  "feature_fill": self.feature_fill, "guarded_bins": np.asarray(self.guarded_bins, dtype=int),
                  "missing_policy": np.asarray(self.missing_policy)}
        for name, scaler in (("feats", self.sc_feats), ("pdf", self.sc_pdf)):
            if scaler is not None:
                for attr in ("mean_", "scale_", "var_"):
                    arrays[f"{name}_{attr}"] = getattr(scaler, attr)
        if self.pca is not None:
            for attr in ("components_", "mean_", "explained_variance_", "explained_variance_ratio_", "singular_values_"):
                arrays[f"pca_{attr}"] = getattr(self.pca, attr)
            arrays["pca_whiten"] = np.asarray(self.pca.whiten)
            arrays["pca_n_samples"] = np.asarray(self.pca.n_samples_)
            if self.pca_mask is not None:
                arrays["pca_mask"] = self.pca_mask
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        """Reconstruct fitted sklearn transforms from portable numeric arrays."""
        with np.load(path, allow_pickle=False) as arrays:
            scalers = []
            for name in ("feats", "pdf"):
                scaler = None
                if f"{name}_mean_" in arrays:
                    scaler = StandardScaler()
                    for attr in ("mean_", "scale_", "var_"):
                        setattr(scaler, attr, arrays[f"{name}_{attr}"])
                    scaler.n_features_in_ = len(scaler.mean_)
                    scaler.n_samples_seen_ = 1
                scalers.append(scaler)
            pca = None
            mask = None
            if "pca_components_" in arrays:
                pca = PCA(whiten=bool(arrays["pca_whiten"]))
                for attr in ("components_", "mean_", "explained_variance_", "explained_variance_ratio_", "singular_values_"):
                    setattr(pca, attr, arrays[f"pca_{attr}"])
                pca.n_components_, pca.n_features_in_ = pca.components_.shape
                pca.n_samples_ = int(arrays["pca_n_samples"]) if "pca_n_samples" in arrays else _pca_fit_size(pca)
                if "pca_mask" in arrays:
                    mask = arrays["pca_mask"]
                # Legacy guarded_bins changed denominators only. Their PCA still used every bin.
                width = scalers[1].n_features_in_
                if mask is not None and (mask.dtype != bool or mask.shape != (width,)):
                    raise ValueError("Invalid PCA mask for native PDZ grid")
                if pca.n_samples_ < 2 or pca.n_features_in_ != (width if mask is None else mask.sum()):
                    raise ValueError("Inconsistent PCA fit size or bin mask")
            return cls(tuple(arrays["feature_names"].tolist()), arrays["feature_fill"],
                       *scalers, pca, tuple(arrays["guarded_bins"].tolist()), str(arrays["missing_policy"]), mask)
