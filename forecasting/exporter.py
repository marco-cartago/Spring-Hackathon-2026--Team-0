from datetime import datetime, timedelta
import itertools
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl

from utils import merge_features, select_subset
from heteroprophet import HeteroProphet

def export(demand_extended: pl.DataFrame,
           ids: list[str] | str = 'all', 
           warehouse_ids: list[str] | str = 'all', 
           aggregation_level: str = 'sku_id',
           aggregate_n_days: int = 1,
           conf_level: float = 0.9,
           regressors: dict[str, Sequence] | None = None,
           start: pl.Date = datetime(2026, 3, 31), end: pl.Date = datetime(2026, 12, 31),
           file: str | None = None,
           verbose: bool = True,
           **kwargs) -> pl.DataFrame:
    """Fit a model for each product or aggregation of products and export
    a polars DataFrame containing all columns of demand_extended and the prediction interval
    """
    if isinstance(demand_extended, pd.DataFrame):
        demand_extended = pl.from_pandas(demand_extended)

    if ids == 'all':
        ids = demand_extended[aggregation_level].unique(maintain_order=True)
    if warehouse_ids == 'all':
        warehouse_ids = demand_extended['warehouse_id'].unique(maintain_order=True)

    train = demand_extended.filter(
        pl.col('date') < start
    )
    export_df = pl.DataFrame(schema=demand_extended.schema | {'yhat': pl.Float64, 
                                                             'yhat_lower': pl.Float64, 
                                                            'yhat_upper': pl.Float64})
    counter=0
    for id, w_id in itertools.product(ids, warehouse_ids):
        tot_models = len(ids)*len(warehouse_ids)
        counter += 1

        sel = select_subset(train, id, [w_id], 
                            aggregation_level=aggregation_level,
                            aggregate_n_days=aggregate_n_days)
        # print(sel)
        tmp_model = HeteroProphet(
            yearly_seasonality=5,
            interval_width=0.9, 
            changepoint_prior_scale=0.02,
            **kwargs
        )
        tmp_model.add_regressor('weather_goodness')
        # tmp_model.add_regressor('promotion_active')
        if verbose:
            print(f"Fitting model nr. {counter}/{tot_models}")
        tmp_model.fit(sel)

    regressors_local = {}

    if regressors is not None:
        regressors_local = regressors
    else:
        for reg in tmp_model._default_regressors:
            if reg in sel.columns:
                values = sel[reg].to_numpy()

                # Remove NaNs
                values = values[~np.isnan(values)]

                if len(values) == 0:
                    # No usable data → fallback to model default
                    regressors_local[reg] = tmp_model._default_regressors[reg]

                else:
                    # Heuristic:
                    # - binary → use last valid value
                    # - continuous → use recent average
                    if set(np.unique(values)).issubset({0, 1}):
                        regressors_local[reg] = values[-1]
                    else:
                        # use rolling mean of last k points
                        k = min(7, len(values))
                        regressors_local[reg] = values[-k:].mean()
            else:
                regressors_local[reg] = tmp_model._default_regressors[reg]

        future = tmp_model.make_future_dataframe(include_history=False,
                                                 periods=(end-start).days+1,
                                                 freq=timedelta(aggregate_n_days),
                                                 regressors=regressors_local)
        # print(future)
        tmp_fcst = tmp_model.predict(future)

        # Convert forecast to polars
        fcst = pl.from_pandas(tmp_fcst)

        # Rename Prophet columns to match schema
        fcst = fcst.rename({
            'ds': 'date'
        }).select(['date', 'yhat', 'yhat_lower', 'yhat_upper'])

        # Attach identifiers
        fcst = fcst.with_columns([
            pl.lit(id).alias(aggregation_level),
            pl.lit(w_id).alias('warehouse_id')
        ])

        # Filter to requested range (safety)
        fcst = fcst.filter(
            pl.col('date').is_between(start, end)
        )

        # Get corresponding slice from original dataset (to preserve all features)
        base = demand_extended.filter(
            (pl.col(aggregation_level) == id) &
            (pl.col('warehouse_id') == w_id) &
            pl.col('date').is_between(start, end)
        )

        # If no rows exist (pure future), create skeleton
        if base.is_empty():
            base = fcst.select([
                'date',
                pl.lit(id).alias(aggregation_level),
                pl.lit(w_id).alias('warehouse_id')
            ])

        # Merge predictions
        merged = base.join(
            fcst,
            on=['date', aggregation_level, 'warehouse_id'],
            how='left'
        )

        # Handle inactive products → force zero forecast
        if 'is_active' in merged.columns:
            merged = merged.with_columns([
                pl.when(~pl.col('is_active'))
                .then(0.0)
                .otherwise(pl.col(col))
                .alias(col)
                for col in ['yhat', 'yhat_lower', 'yhat_upper']
            ])

        # Append to export_df
        export_df = pl.concat([export_df, merged], how='diagonal')

        if file:
            export_df.write_parquet(file)


if __name__ == '__main__':
    demand = pl.read_parquet('../data/daily_demand.parquet')
    demand = demand.with_columns(
        pl.col('sku_id').cast(pl.String)
    )
    products = pl.read_parquet('../data/products.parquet')
    warehouses = pl.read_parquet('../data/warehouses.parquet')

    large_df = merge_features(demand, products, warehouses)
    large_df = large_df.filter(pl.col('date') < datetime(2023, 11, 1))

    export(large_df, aggregation_level='category',
           start=datetime(2023, 11, 1), end=datetime(2024, 5, 1), 
           file='../data/predictions.parquet')


    