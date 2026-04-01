from datetime import datetime, timedelta
import itertools
from typing import Sequence

import numpy as np
import pandas as pd
import polars as pl
import polars.selectors as cs

import sys
import os
sys.path.append(os.path.join(__file__, '..'))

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
                                                 freq=timedelta(days=aggregate_n_days),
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
                pl.col('date').cast(pl.Date),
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


def export2(demand_extended: pl.DataFrame,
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

    output_schema = demand_extended.schema.copy()
    
    # These columns are handled as regressors and will become floats in the loop
    regressor_cols = ['weather_goodness', 'promotion_active'] 
    for col in regressor_cols:
        if col in output_schema:
            output_schema[col] = pl.Float64
            
    # Add the prediction columns
    output_schema.update({
        'yhat': pl.Float64, 
        'yhat_lower': pl.Float64, 
        'yhat_upper': pl.Float64
    })
    
    export_df = pl.DataFrame(schema=output_schema)
    counter=0
    for id, w_id in itertools.product(ids, warehouse_ids):
        tot_models = len(ids)*len(warehouse_ids)
        counter += 1

        sel = select_subset(train, id, [w_id], 
                            aggregation_level=aggregation_level,
                            aggregate_n_days=aggregate_n_days)
        
        tmp_model = HeteroProphet(
            yearly_seasonality=5,
            interval_width=conf_level, # Fixed to use the parameter instead of hardcoded 0.9
            changepoint_prior_scale=0.02,
            **kwargs
        )
        tmp_model.add_regressor('weather_goodness')
        # tmp_model.add_regressor('promotion_active')
        if verbose:
            print(f"Fitting model nr. {counter}/{tot_models}")
        tmp_model.fit(sel)

        # -----------------------------------------------------------------
        # 1. Create a date spine for the exact prediction interval
        # -----------------------------------------------------------------
        date_type = demand_extended.schema['date']
        
        # Depending on your Polars version, you might need pl.datetime_range 
        # if 'date' is actually a Datetime type. pl.date_range is standard for Dates.
        date_series = pl.date_range(start, end, f"{aggregate_n_days}d", eager=True)
        
        # Create the spine and strictly cast ALL join keys to match the base schema
        spine = pl.DataFrame({
            'date': date_series,
            aggregation_level: id,
            'warehouse_id': w_id
        }).with_columns([
            pl.col('date').cast(date_type),
            pl.col(aggregation_level).cast(demand_extended.schema[aggregation_level]),
            pl.col('warehouse_id').cast(demand_extended.schema['warehouse_id'])
        ])

        # -----------------------------------------------------------------
        # 2. Extract historical base for the prediction window
        # -----------------------------------------------------------------
        base = demand_extended.filter(
            (pl.col(aggregation_level) == id) &
            (pl.col('warehouse_id') == w_id) &
            pl.col('date').is_between(start, end)
        ).with_columns(pl.col('promotion_active').cast(pl.Float64))

        # 3. Join to get actuals for past dates (unobserved future dates will be nulls)
        pred_df = spine.join(base, on=['date', aggregation_level, 'warehouse_id'], how='left')

        # Ensure all columns from demand_extended are present (in case base was completely empty)
        for col, dtype in demand_extended.schema.items():
            if col not in pred_df.columns:
                pred_df = pred_df.with_columns(pl.lit(None).cast(dtype).alias(col))

        # -----------------------------------------------------------------
        # 4. Fill regressors according to user rules
        # -----------------------------------------------------------------
        for reg, default_val in tmp_model._default_regressors.items():
            if regressors is not None and reg in regressors:
                val = regressors[reg]
                if isinstance(val, (list, tuple, np.ndarray, pd.Series, pl.Series)):
                    # Rule 3: Sequence provided => cycle/truncate to prediction length
                    seq = list(itertools.islice(itertools.cycle(val), len(pred_df)))
                    pred_df = pred_df.with_columns(pl.Series(reg, seq).cast(pl.Float64))
                else:
                    # Rule 2: Single value => actuals for past (already there via join), custom for future
                    pred_df = pred_df.with_columns(pl.col(reg).cast(pl.Float64).fill_null(val))
            else:
                # Rule 1: No value => actuals for past, model default for future
                pred_df = pred_df.with_columns(pl.col(reg).cast(pl.Float64).fill_null(default_val))

        # -----------------------------------------------------------------
        # 5. Predict using the populated DataFrame
        # -----------------------------------------------------------------
        tmp_fcst = tmp_model.predict(pred_df)
        
        fcst = (
            pl.from_pandas(tmp_fcst)
            .select(['ds', 'yhat', 'yhat_lower', 'yhat_upper'])
            .rename({'ds': 'date'})
            .with_columns(pl.col('date').cast(date_type))
        )

        # 6. Merge predictions back onto the spine containing all extended columns
        merged = pred_df.join(fcst, on='date', how='left')

        # 7. Handle inactive products -> force zero forecast
        if 'is_active' in merged.columns:
            merged = merged.with_columns([
                # fill_null(True) assumes it's active in the future if no data says otherwise
                pl.when(~pl.col('is_active').fill_null(True))
                .then(0.0)
                .otherwise(pl.col(col))
                .alias(col)
                for col in ['yhat', 'yhat_lower', 'yhat_upper']
            ])

        # Safely align columns and append to the export DataFrame
        merged = merged.select(export_df.columns)
        export_df = pl.concat([export_df, merged], how='diagonal')

    if file:
        export_df.write_parquet(file)
        
    return export_df


if __name__ == '__main__':  
    demand = pl.read_parquet('../data/daily_demand.parquet')
    demand = demand.with_columns(
        pl.col('sku_id').cast(pl.String)
    )
    products = pl.read_parquet('../data/products.parquet')
    warehouses = pl.read_parquet('../data/warehouses.parquet')

    large_df = merge_features(demand, products, warehouses)
    large_df = large_df.filter(pl.col('date') < datetime(2023, 11, 1))

    export2(large_df, aggregation_level='category',
           start=datetime(2023, 11, 1), end=datetime(2024, 5, 1), 
           file='../data/preds_category_2023-11-1_to_2024-5-1.parquet')
    
    export2(large_df, aggregation_level='subcategory',
           start=datetime(2023, 11, 1), end=datetime(2024, 5, 1), 
           file='../data/preds_subcategory_2023-11-1_to_2024-5-1.parquet')
    
    export2(large_df, aggregation_level='sku_id',
           start=datetime(2023, 11, 1), end=datetime(2024, 5, 1), 
           file='../data/preds_sku_id_2023-11-1_to_2024-5-1.parquet')


    