import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from src.priors import FeaturePriorTS


def make_purged_inner_splits(
    dates: pd.Series | pd.Index | np.ndarray,
    n_splits: int = 5,
    purge_days: int = 5,
    embargo_days: int = 5,
    min_train_dates: int = 10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Build expanding, date-grouped, forward-only purged inner splits inside one
    outer training window. All tickers on a date stay together, and every split
    enforces exact gap = purge_days + embargo_days before val_start_date.
    """
    date_arr = pd.to_datetime(dates).to_numpy()
    unique_dates = np.unique(date_arr)
    n_dates = len(unique_dates)
    gap = purge_days + embargo_days

    edges = np.linspace(0, n_dates, n_splits + 2, dtype=int)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(1, n_splits + 1):
        val_start_i = int(edges[k])
        val_end_i = int(edges[k + 1])
        train_end_i = val_start_i - gap
        if train_end_i < min_train_dates or val_end_i <= val_start_i:
            continue

        train_end_dt = unique_dates[train_end_i - 1]
        val_start_dt = unique_dates[val_start_i]
        val_end_dt = unique_dates[val_end_i - 1]

        tr_idx = np.flatnonzero(date_arr <= train_end_dt)
        va_idx = np.flatnonzero((date_arr >= val_start_dt) & (date_arr <= val_end_dt))
        if len(tr_idx) > 0 and len(va_idx) > 0:
            splits.append((tr_idx, va_idx))

    if not splits:
        raise ValueError(
            f"Not enough dates ({n_dates}) for purged inner splits "
            f"(n_splits={n_splits}, gap={gap}, min_train_dates={min_train_dates})."
        )
    return splits


def _fit_nonneg_meta(Z: np.ndarray, y: np.ndarray, mode: str = "nonneg_simplex") -> np.ndarray:
    """Learn non-negative convex stacking weights on strictly valid OOF predictions."""
    n_rows, n_models = Z.shape
    if n_models == 1:
        return np.array([1.0], dtype=float)

    if mode == "nnls":
        w, _ = nnls(Z, y)
        return w.astype(float)

    
    if mode == "nonneg_simplex":
        scale = float(np.std(Z))
        if not np.isfinite(scale) or scale < 1e-12:
            return np.full(n_models, 1.0 / n_models, dtype=float)
        Zs = Z / scale
        ys = y / scale

        def obj(w: np.ndarray) -> float:
            res = Zs @ w - ys
            return float(np.mean(res * res))

        def jac(w: np.ndarray) -> np.ndarray:
            res = Zs @ w - ys
            return (2.0 / n_rows) * (Zs.T @ res)

        w0 = np.full(n_models, 1.0 / n_models, dtype=float)
        bounds = [(0.0, 1.0)] * n_models
        constraints = {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}
        res = minimize(
            obj,
            w0,
            method="SLSQP",
            jac=jac,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if res.success and np.all(np.isfinite(res.x)):
            w = np.clip(res.x, 0.0, None)
            if w.sum() > 0:
                return w / w.sum()
        mses = np.mean((Z - y[:, np.newaxis]) ** 2, axis=0)
        w = np.zeros(n_models, dtype=float)
        w[int(np.argmin(mses))] = 1.0
        return w

    raise ValueError(f"Unknown meta_mode: {mode}")


def _build_base_learner(learner_name: str, random_state: int):
    inner_cv = TimeSeriesSplit(n_splits=3)
    if learner_name == "weighted_lasso":
        return LassoCV(
            alphas=np.logspace(-5, -1, 15),
            cv=inner_cv,
            max_iter=10_000,
            random_state=random_state,
        )
    if learner_name == "weighted_ridge":
        return RidgeCV(
            alphas=np.logspace(-1, 5, 13),
            cv=inner_cv,
        )
    raise ValueError(f"Unknown Statsformer base learner: {learner_name}")


def _penalty_to_col_divisor(learner_name: str, penalty: np.ndarray) -> np.ndarray:
    """
    Exact column rescaling equivalence after StandardScaler():
      - Weighted Lasso (lam * sum w_j |beta_j|) -> divide col j by w_j
      - Weighted Ridge (lam * sum w_j beta_j^2) -> divide col j by sqrt(w_j)
    """
    safe_p = np.clip(penalty, 1e-4, 1e4)
    if learner_name == "weighted_lasso":
        return safe_p
    if learner_name == "weighted_ridge":
        return np.sqrt(safe_p)
    raise ValueError(f"Unknown Statsformer base learner: {learner_name}")


class StatsformerTS:
    """
    Leakage-free time-series adaptation of pilancilab/statsformer.
    Combines uniform (temperature=0.0) and prior-weighted base learners via
    purged chronological OOF stacking.
    """

    def __init__(
        self,
        prior_scores: np.ndarray,
        temperatures: list[float] | None = None,
        epsilon: float = 0.05,
        inner_folds: int = 5,
        purge_days: int = 5,
        embargo_days: int = 5,
        meta_mode: str = "nonneg_simplex",
        base_learners: list[str] | None = None,
        random_state: int = 42,
    ) -> None:
        self.prior_scores = np.asarray(prior_scores, dtype=float)
        temps = list(temperatures) if temperatures is not None else [0.0, 0.5, 1.0, 2.0]
        if 0.0 not in temps:
            temps = [0.0] + temps
        self.temperatures = sorted(set(float(t) for t in temps))
        self.epsilon = float(epsilon)
        self.inner_folds = int(inner_folds)
        self.purge_days = int(purge_days)
        self.embargo_days = int(embargo_days)
        self.meta_mode = meta_mode
        self.base_learners = (
            list(base_learners)
            if base_learners is not None
            else ["weighted_lasso", "weighted_ridge"]
        )
        self.random_state = int(random_state)

        self.scaler_: StandardScaler | None = None
        self.candidates_: list[dict] = []
        self.meta_weights_: dict[str, float] = {}

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        dates: pd.Series | pd.Index | np.ndarray,
    ) -> "StatsformerTS":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        if X_arr.shape[1] != self.prior_scores.shape[0]:
            raise ValueError(
                f"Feature count mismatch: X has {X_arr.shape[1]} cols, "
                f"prior_scores has {self.prior_scores.shape[0]}."
            )

        splits = make_purged_inner_splits(
            dates=dates,
            n_splits=self.inner_folds,
            purge_days=self.purge_days,
            embargo_days=self.embargo_days,
        )

        # Precompute one StandardScaler fit per inner fold and reuse across all candidates
        scaled_splits = []
        for tr_idx, va_idx in splits:
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_arr[tr_idx])
            X_va_s = scaler.transform(X_arr[va_idx])
            scaled_splits.append((tr_idx, va_idx, X_tr_s, X_va_s, y_arr[tr_idx]))

        specs = []
        for learner_name in self.base_learners:
            for temp in self.temperatures:
                prior = FeaturePriorTS(
                    feature_prior=self.prior_scores,
                    temperature=temp,
                    epsilon=self.epsilon,
                )
                penalty = prior.get_penalty(normalize="mean")
                div = _penalty_to_col_divisor(learner_name, penalty)
                specs.append(
                    {
                        "name": f"{learner_name}__t{temp:g}",
                        "learner_name": learner_name,
                        "temperature": temp,
                        "divisor": div,
                    }
                )

        n_rows = X_arr.shape[0]
        n_specs = len(specs)
        oof_preds = np.zeros((n_rows, n_specs), dtype=float)
        oof_mask = np.zeros(n_rows, dtype=bool)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for j, spec in enumerate(specs):
                div = spec["divisor"]
                for tr_idx, va_idx, X_tr_s, X_va_s, y_tr in scaled_splits:
                    est = _build_base_learner(spec["learner_name"], self.random_state)
                    est.fit(X_tr_s / div, y_tr)
                    oof_preds[va_idx, j] = est.predict(X_va_s / div)
                    oof_mask[va_idx] = True

            weights = _fit_nonneg_meta(oof_preds[oof_mask], y_arr[oof_mask], self.meta_mode)

            # Final outer refit strictly for active (nonzero-weight) candidates
            self.scaler_ = StandardScaler()
            X_full_s = self.scaler_.fit_transform(X_arr)
            self.candidates_ = []
            self.meta_weights_ = {}

            for spec, w in zip(specs, weights):
                w_val = float(w)
                self.meta_weights_[spec["name"]] = w_val
                if w_val <= 1e-8:
                    continue
                est = _build_base_learner(spec["learner_name"], self.random_state)
                est.fit(X_full_s / spec["divisor"], y_arr)
                self.candidates_.append(
                    {
                        "name": spec["name"],
                        "model": est,
                        "divisor": spec["divisor"],
                        "weight": w_val,
                    }
                )

        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.scaler_ is None:
            raise RuntimeError("StatsformerTS must be fitted before calling predict().")
        X_s = self.scaler_.transform(np.asarray(X, dtype=float))
        pred = np.zeros(X_s.shape[0], dtype=float)
        for cand in self.candidates_:
            pred += cand["weight"] * cand["model"].predict(X_s / cand["divisor"])
        return pred