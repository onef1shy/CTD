import math
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg
from sklearn.decomposition import PCA

from .sampling import matched_indices


@dataclass
class GaussianMoments:
    mean: np.ndarray
    covariance: np.ndarray


@dataclass
class PartitionReference:
    label: int
    pca: PCA
    moments: GaussianMoments
    n_samples: int


@dataclass
class MF2Calibration:
    alpha: float
    scale_quantile: float
    n_scale: int
    n_joint: int
    s_f: float
    s_m: float
    tau: float
    partition_scales: Dict[str, Dict[str, float]]

    def as_dict(self) -> Dict:
        return {
            "alpha": self.alpha,
            "scale_quantile": self.scale_quantile,
            "n_scale": self.n_scale,
            "n_joint": self.n_joint,
            "s_f": self.s_f,
            "s_m": self.s_m,
            "tau": self.tau,
            "partition_scales": self.partition_scales,
        }


class CheckTwiceDetector:
    def __init__(
        self,
        label_list: Optional[List[int]] = None,
        alpha: float = 0.01,
        scale_quantile: float = 0.99,
        epsilon: float = 1e-6,
    ):
        self.label_list = list(label_list) if label_list is not None else None
        self.alpha = alpha
        self.scale_quantile = scale_quantile
        self.epsilon = epsilon

        self.batch_n_pc: Optional[int] = None
        self.per_label_n_pc: Optional[int] = None
        self.batch_pca: Optional[PCA] = None
        self.batch_moments: Optional[GaussianMoments] = None
        self.partition_reference: Dict[str, PartitionReference] = {}
        self.reference_embeddings: Optional[np.ndarray] = None
        self.reference_predicted_labels: Optional[np.ndarray] = None
        self.calibration: Optional[MF2Calibration] = None
        self._warned_missing_reference = set()

    def estimate_reference(
        self,
        E: np.ndarray,
        Y: Optional[np.ndarray] = None,
        label_list: Optional[List[int]] = None,
        batch_n_pc: int = 150,
        per_label_n_pc: int = 75,
    ) -> None:
        E = self._as_2d(E)
        if Y is not None:
            Y = np.asarray(Y).reshape(-1)
            if len(Y) != len(E):
                raise ValueError("Y must have the same number of rows as E.")

        self.calibration = None
        self._warned_missing_reference.clear()
        self.label_list = list(label_list) if label_list is not None else (
            sorted(np.unique(Y).tolist()) if Y is not None else []
        )
        self.batch_n_pc = batch_n_pc
        self.per_label_n_pc = per_label_n_pc
        self.reference_embeddings = E
        self.reference_predicted_labels = Y

        self.batch_pca = self._fit_pca(E, batch_n_pc)
        Z_ref = self.batch_pca.transform(E)
        self.batch_moments = self._moments(Z_ref)

        self.partition_reference = {}
        if Y is None:
            return

        for label in self.label_list:
            E_c = E[Y == label]
            if len(E_c) == 0:
                continue
            pca_c = self._fit_pca(E_c, per_label_n_pc)
            Z_c = pca_c.transform(E_c)
            self.partition_reference[str(label)] = PartitionReference(
                label=int(label),
                pca=pca_c,
                moments=self._moments(Z_c),
                n_samples=len(E_c),
            )

    def calibrate(
        self,
        E: np.ndarray,
        Y: Optional[np.ndarray],
        window_size: int,
        n_samples: int = 10000,
        alpha: Optional[float] = None,
        scale_quantile: Optional[float] = None,
        replacement: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> MF2Calibration:
        self._require_reference()
        rng = rng if rng is not None else np.random
        E = self._as_2d(E)
        Y = np.asarray(Y).reshape(-1) if Y is not None else None
        if Y is not None and len(Y) != len(E):
            raise ValueError("Y must have the same number of rows as E.")
        if window_size <= 0:
            raise ValueError("window_size must be positive.")
        if not replacement and window_size > len(E):
            raise ValueError("window_size cannot exceed calibration size without replacement.")
        if n_samples < 2:
            raise ValueError("n_samples must contain both C_scale and C_joint windows.")

        alpha = self.alpha if alpha is None else alpha
        scale_quantile = self.scale_quantile if scale_quantile is None else scale_quantile
        n_scale = n_samples // 2
        n_joint = n_samples - n_scale
        min_alpha = 1.0 / (n_joint + 1)
        if not min_alpha <= alpha < 1:
            raise ValueError(
                f"alpha={alpha} must be in [1/(n_joint+1), 1) with lower bound {min_alpha:.6f}."
            )

        scale_f, scale_m = [], []
        partition_scale_f = {str(label): [] for label in self.label_list}
        partition_scale_m = {str(label): [] for label in self.label_list}

        for _ in range(n_scale):
            idx = rng.choice(len(E), window_size, replace=replacement)
            raw = self._global_evidence(E[idx])
            scale_f.append(raw["frechet"])
            scale_m.append(raw["mahalanobis"])

            if Y is not None:
                for label in self.label_list:
                    part = self._partition_evidence(E[idx], Y[idx], label)
                    if part is not None:
                        key = str(label)
                        partition_scale_f[key].append(part["frechet"])
                        partition_scale_m[key].append(part["mahalanobis"])

        s_f = self._positive_quantile(scale_f, scale_quantile)
        s_m = self._positive_quantile(scale_m, scale_quantile)
        missing = [key for key, values in partition_scale_f.items() if not values]
        if missing:
            warnings.warn(
                f"No partition evidence in C_scale for predicted classes {', '.join(missing)}. "
                "Using global MF2 scales for those classes.",
                RuntimeWarning,
                stacklevel=2,
            )
        partition_scales = {}
        for label in self.label_list:
            key = str(label)
            partition_scales[key] = {
                "s_f": self._positive_quantile(partition_scale_f[key], scale_quantile, fallback=s_f),
                "s_m": self._positive_quantile(partition_scale_m[key], scale_quantile, fallback=s_m),
            }

        joint_scores = []
        for _ in range(n_joint):
            idx = rng.choice(len(E), window_size, replace=replacement)
            raw = self._global_evidence(E[idx])
            joint_scores.append(self._mf2(raw["frechet"], raw["mahalanobis"], s_f, s_m))

        ordered = np.sort(np.asarray(joint_scores, dtype=float))
        k_alpha = int(math.ceil((n_joint + 1) * (1.0 - alpha)))
        tau = float(ordered[k_alpha - 1])

        self.calibration = MF2Calibration(
            alpha=float(alpha),
            scale_quantile=float(scale_quantile),
            n_scale=int(n_scale),
            n_joint=int(n_joint),
            s_f=float(s_f),
            s_m=float(s_m),
            tau=tau,
            partition_scales=partition_scales,
        )
        return self.calibration

    def score_window(self, E_w: np.ndarray) -> Dict[str, float]:
        self._require_calibration()
        raw = self._global_evidence(E_w)
        mf2 = self._mf2(
            raw["frechet"],
            raw["mahalanobis"],
            self.calibration.s_f,
            self.calibration.s_m,
        )
        return {
            "frechet": float(raw["frechet"]),
            "mahalanobis": float(raw["mahalanobis"]),
            "mf2": float(mf2),
            "tau": float(self.calibration.tau),
            "alarm": bool(mf2 > self.calibration.tau),
        }

    def refine_window(self, E_w: np.ndarray, Y_w: np.ndarray) -> Dict:
        self._require_calibration()
        if Y_w is None:
            raise ValueError("Y_w is required for post-alarm refinement.")
        Y_w = np.asarray(Y_w).reshape(-1)
        if len(Y_w) != len(E_w):
            raise ValueError("Y_w must have the same number of rows as E_w.")

        scores = {}
        total = 0.0
        covered = 0
        for label in self.label_list:
            key = str(label)
            part = self._partition_evidence(E_w, Y_w, label)
            if part is None:
                score = 0.0
                n_window = int(np.sum(Y_w == label))
                part = {"frechet": 0.0, "mahalanobis": 0.0}
            else:
                scales = self.calibration.partition_scales.get(
                    key, {"s_f": self.calibration.s_f, "s_m": self.calibration.s_m}
                )
                score = self._mf2(part["frechet"], part["mahalanobis"], scales["s_f"], scales["s_m"])
                n_window = int(np.sum(Y_w == label))
                covered += n_window
            scores[key] = {
                "frechet": float(part["frechet"]),
                "mahalanobis": float(part["mahalanobis"]),
                "mf2": float(score),
                "n_window": n_window,
                "n_reference": int(
                    self.partition_reference[key].n_samples
                    if key in self.partition_reference else 0
                ),
            }
            total += max(0.0, float(score))

        if covered < len(Y_w):
            known = {ref.label for ref in self.partition_reference.values()}
            missing = set(np.unique(Y_w).tolist()) - known - self._warned_missing_reference
            if missing:
                warnings.warn(
                    f"Skipping post-alarm refinement for predicted classes {sorted(missing)} "
                    "with no reference samples. Global detection still uses the entire window.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_missing_reference.update(missing)

        if total > 0:
            prior = {label: value["mf2"] / total for label, value in scores.items()}
        else:
            active = [str(label) for label in self.label_list if scores[str(label)]["n_window"] > 0]
            denom = len(active) or len(self.label_list) or 1
            prior = {str(label): (1.0 / denom if str(label) in active or not active else 0.0)
                     for label in self.label_list}

        return {"partition_scores": scores, "partition_prior": prior}

    def detect_window(self, E_w: np.ndarray, Y_w: Optional[np.ndarray] = None, refine: bool = True) -> Dict:
        global_score = self.score_window(E_w)
        result = {"global": global_score, "refinement": None}
        if refine and global_score["alarm"] and Y_w is not None:
            result["refinement"] = self.refine_window(E_w, Y_w)
        return result

    def build_matched_contrast_indices(
        self,
        Y_w: np.ndarray,
        partition_prior: Dict[str, float],
        n_samples: int,
        replacement: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
        if self.reference_predicted_labels is None:
            raise ValueError("Reference predicted labels are required for matched contrast sampling.")
        return matched_indices(
            self.reference_predicted_labels, Y_w, self.label_list,
            partition_prior, n_samples, replacement=replacement, rng=rng,
        )

    def _global_evidence(self, E_w: np.ndarray) -> Dict[str, float]:
        self._require_reference()
        Z_w = self.batch_pca.transform(self._as_2d(E_w))
        moments_w = self._moments(Z_w)
        return self._evidence(self.batch_moments, moments_w)

    def _partition_evidence(self, E_w: np.ndarray, Y_w: np.ndarray, label: int) -> Optional[Dict[str, float]]:
        key = str(label)
        ref = self.partition_reference.get(key)
        if ref is None:
            return None
        E_w = self._as_2d(E_w)
        Y_w = np.asarray(Y_w).reshape(-1)
        E_c = E_w[Y_w == label]
        if len(E_c) == 0:
            return None
        Z_c = ref.pca.transform(E_c)
        return self._evidence(ref.moments, self._moments(Z_c))

    def _evidence(self, reference: GaussianMoments, current: GaussianMoments) -> Dict[str, float]:
        frechet = self._frechet_evidence(
            reference.mean,
            current.mean,
            reference.covariance,
            current.covariance,
        )
        mahalanobis = self._mahalanobis_evidence(
            reference.mean,
            current.mean,
            reference.covariance,
        )
        return {"frechet": frechet, "mahalanobis": mahalanobis}

    def _moments(self, Z: np.ndarray) -> GaussianMoments:
        Z = self._as_2d(Z)
        mean = Z.mean(axis=0)
        d = Z.shape[1]
        if len(Z) <= 1:
            covariance = np.zeros((d, d), dtype=float)
        else:
            covariance = np.cov(Z, rowvar=False)
            covariance = np.atleast_2d(covariance).astype(float)
        covariance = 0.5 * (covariance + covariance.T)
        covariance = covariance + self.epsilon * np.eye(d)
        return GaussianMoments(mean=mean, covariance=covariance)

    @staticmethod
    def _fit_pca(E: np.ndarray, requested_components: int) -> PCA:
        E = CheckTwiceDetector._as_2d(E)
        n_components = max(1, min(int(requested_components), E.shape[0], E.shape[1]))
        pca = PCA(n_components=n_components)
        pca.fit(E)
        return pca

    @staticmethod
    def _as_2d(E: np.ndarray) -> np.ndarray:
        E = np.asarray(E, dtype=float)
        if E.ndim == 1:
            E = E.reshape(1, -1)
        if E.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")
        return E

    def _positive_quantile(self, values, q: float, fallback: Optional[float] = None) -> float:
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            if fallback is None:
                raise ValueError("Cannot estimate a positive scale from no calibration values.")
            return max(float(fallback), self.epsilon)
        value = float(np.quantile(arr, q))
        return max(value, self.epsilon)

    @staticmethod
    def _mf2(frechet: float, mahalanobis: float, s_f: float, s_m: float) -> float:
        return float(max(frechet / s_f, mahalanobis / s_m))

    @staticmethod
    def _frechet_evidence(mu_r, mu_i, sigma_r, sigma_i) -> float:
        delta = mu_i - mu_r
        sqrt_r = linalg.sqrtm(sigma_r)
        sqrt_r = np.real_if_close(sqrt_r, tol=1000).astype(float)
        inner = sqrt_r @ sigma_i @ sqrt_r
        sqrt_inner = linalg.sqrtm(inner)
        sqrt_inner = np.real_if_close(sqrt_inner, tol=1000).astype(float)
        value = float(delta @ delta + np.trace(sigma_r + sigma_i - 2.0 * sqrt_inner))
        return max(0.0, value)

    @staticmethod
    def _mahalanobis_evidence(mu_r, mu_i, sigma_r) -> float:
        delta = mu_i - mu_r
        try:
            solved = np.linalg.solve(sigma_r, delta)
        except np.linalg.LinAlgError:
            solved = np.linalg.pinv(sigma_r) @ delta
        value = float(delta @ solved)
        return max(0.0, value)

    def _require_reference(self) -> None:
        if self.batch_pca is None or self.batch_moments is None:
            raise RuntimeError("Reference statistics are not fitted. Call estimate_reference first.")

    def _require_calibration(self) -> None:
        self._require_reference()
        if self.calibration is None:
            raise RuntimeError("MF2 is not calibrated. Call calibrate first.")
