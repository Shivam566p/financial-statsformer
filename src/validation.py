from collections.abc import Iterator
import numpy as np
import pandas as pd


class PurgedWalkForwardSplit:
    """
    Rolling walk-forward splitter with a purge + embargo buffer before each test block.

    Advances strictly by ``test_window_days`` so out-of-sample test windows remain
    contiguous with zero skipped trading days across any refit cadence.
    """

    def __init__(
        self,
        train_window_days: int = 504,
        test_window_days: int = 63,
        purge_days: int = 5,
        embargo_days: int = 5,
    ) -> None:
        if train_window_days <= 0 or test_window_days <= 0:
            raise ValueError("train_window_days and test_window_days must be positive.")
        if purge_days < 0 or embargo_days < 0:
            raise ValueError("purge_days and embargo_days must be non-negative.")

        self.train_window_days = train_window_days
        self.test_window_days = test_window_days
        self.purge_days = purge_days
        self.embargo_days = embargo_days

    def split(
        self, dates: pd.Series | pd.Index
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        # Yield (train_pos_idx, test_pos_idx) positional index arrays per fold.
        date_arr = pd.to_datetime(dates).to_numpy()
        unique_dates = np.unique(date_arr)
        n_dates = len(unique_dates)

        gap = self.purge_days + self.embargo_days
        start_idx = self.train_window_days + gap

        while start_idx < n_dates:
            train_end_idx = start_idx - gap  # exclusive
            train_start_idx = train_end_idx - self.train_window_days
            test_end_idx = min(start_idx + self.test_window_days, n_dates)

            train_start_dt = unique_dates[train_start_idx]
            train_end_dt = unique_dates[train_end_idx - 1]
            test_start_dt = unique_dates[start_idx]
            test_end_dt = unique_dates[test_end_idx - 1]

            train_idx = np.flatnonzero(
                (date_arr >= train_start_dt) & (date_arr <= train_end_dt)
            )
            test_idx = np.flatnonzero(
                (date_arr >= test_start_dt) & (date_arr <= test_end_dt)
            )
            yield train_idx, test_idx

            start_idx += self.test_window_days