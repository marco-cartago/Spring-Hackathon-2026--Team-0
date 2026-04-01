from datetime import datetime
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import polars as pl
from prophet import Prophet

import sys
import os
sys.path.append(os.path.join(__file__, '..'))

from utils import _assign_column, merge_features, select_subset

class HeteroProphet(Prophet):
    """A Prophet-Based model for skewed data.
    
    Parameters
    ----------
    stabilizer: Callable
        A vectorizable function that stabilizes heteroschedasticity.
        We suggest:
            - np.sqrt for var=mu,
            - np.log for var=mu**2,
            - np.arcsin for var=mu(1-mu).
    inverse_stabilizer: Callable
        The stabilizer's inverse function.
    target_name: str
        The column name of the response variable
    date_column_name: str
        The column name of the day index.
    **kwargs
        Specific arguments for Prophet

    Notes
    -----
    Plot functions are not fully operative, since the return scale of the prediction
    interval is the same of the response variable, but internally a transformation is
    stored. We recommend manual plotting, also for flexibility.
    """
    def __init__(
        self,
        stabilizer: Callable = np.sqrt,
        inverse_stabilizer: Callable = np.square,
        seasonality_mode: str = 'multiplicative',
        target_name: str = 'demand_qty',
        date_column_name: str = 'date',
        n_changepoints: int = 25,
        changepoint_range: float = 0.8,
        interval_width: float = 0.9,
        changepoint_prior_scale: float = 0.02,
        **kwargs: Any
    ):
        # Inverse check
        test_val = 2.0
        assert np.isclose(
            stabilizer(inverse_stabilizer(test_val)),
            test_val,
            atol=1e-6
        ), "inverse_stabilizer must be the inverse function"

        super().__init__(seasonality_mode=seasonality_mode, 
                         n_changepoints=n_changepoints,
                         interval_width=interval_width,
                         changepoint_prior_scale=changepoint_prior_scale,
                         changepoint_range=changepoint_range,
                         **kwargs)

        self.stabilizer = stabilizer
        self.inverse_stabilizer = inverse_stabilizer

        # Default regressors
        self.target_name = target_name
        self.date_column_name = date_column_name
        self._default_regressors = {
            'promotion_active': 0
        }

        # Register regressors properly
        self.add_regressor('promotion_active')

        # Holidays
        self.add_country_holidays(country_name='IT')

        self._is_fitted = False

    def add_regressor(self, name: str, prior_scale=None, standardize='auto', mode='multiplicative'):
        """Add the name of a column that contains an exogenous variable. 
        """
        if not hasattr(self, "_default_regressors"):
            self._default_regressors = {}

        self._default_regressors[name] = 0
        return super().add_regressor(name, prior_scale, standardize, mode)

    def _prepare_df(self, df: pd.DataFrame | pl.DataFrame) -> pd.DataFrame | pl.DataFrame:
        """Internal pre-fitting function
        """
        df = df.clone() if isinstance(df, pl.DataFrame) else df.copy() 

        # Apply stabilizer
        if 'y' not in df:
            if self.target_name in df:
                df = _assign_column(df, 'y', self.stabilizer(df[self.target_name]))
        
        if 'ds' not in df:
            df = _assign_column(df, 'ds', df[self.date_column_name])

        # Ensure all regressors exist
        for col, default in self._default_regressors.items():
            if col not in df:
                df = _assign_column(df, col, df[col])

        return df

    def fit(self, df: pl.DataFrame | pd.DataFrame, **kwargs: Any):
        """Fit the model given a DataFrame that contains at least
        a column for the date, and one for the target.
        """
        df_prepared = self._prepare_df(df)
        super().fit(df_prepared.to_pandas(), **kwargs)

        # Learn default future values (mean of each regressor)
        for reg in self._default_regressors:
            if reg in df_prepared:
                self._default_regressors[reg] = df_prepared[reg].mean()

        self._is_fitted = True
        return self

    def predict(self, df: pd.DataFrame | pl.DataFrame, **kwargs: Any) -> pd.DataFrame:
        """Make a forecast of a period of time. 
        `df` must contain at least a column for the time and one for each extra-regressor.
        """

        if not self._is_fitted:
            raise ValueError("Model must be fitted before prediction.")

        df_prepared = self._prepare_df(df)
        forecast = super().predict(
            df_prepared.to_pandas() if isinstance(df_prepared, pl.DataFrame) else df_prepared, 
            **kwargs
        )

        # Inverse transform safely
        for col in ['yhat', 'yhat_lower', 'yhat_upper']:
            forecast[col] = self.inverse_stabilizer(np.maximum(forecast[col], 0))

        return forecast

    def make_future_dataframe(
        self,
        periods: int,
        freq: str = 'D',
        include_history: bool = True,
        regressors: dict | None = None
    ) -> pd.DataFrame:
        """Create a dataframe that contains future dates. If include_history=True,
        `regressors` must contain a dictionary with keys that are the names of
        extra-regressors and values that are arrays of length = history + new_points. 
        If None is provided, then a dummy imputation (the mean) is performed.
        """
        if not self._is_fitted:
            raise ValueError("Call fit before make_future_dataframe.")

        future = super().make_future_dataframe(periods, freq, include_history)

        regressors = regressors or {}

        n = len(future)

        for reg, default in self._default_regressors.items():
            if reg in regressors:
                values = regressors[reg]

                # Case 1: scalar → broadcast
                if np.isscalar(values):
                    future[reg] = values

                # Case 2: array-like → validate length
                else:
                    values = np.asarray(values)
                    if len(values) != n:
                        raise ValueError(
                            f"Regressor '{reg}' must have length {n}, got {len(values)}"
                        )
                    future[reg] = values
            else:
                # fallback → historical mean
                future[reg] = default

        future = future.rename(columns={'ds': self.date_column_name})
        return future
    