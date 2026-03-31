from datetime import datetime
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd
import polars as pl

def _assign_column(df: pd.DataFrame | pl.DataFrame, name: str, values: Sequence):
    """Separate polars vs pandas behaviour for column assignment. For internal use."""
    if isinstance(df, pd.DataFrame):
        df[name] = values
        return df
    elif isinstance(df, pl.DataFrame):
        return df.with_columns(pl.Series(name, values))
    else:
        raise TypeError("Unsupported dataframe type")


def merge_features(demand: pl.DataFrame, 
                   products: pl.DataFrame, 
                   warehouses: pl.DataFrame) -> pl.DataFrame:
    """Joins the most important DataFrames"""

    if isinstance(demand, pd.DataFrame):
        demand = pl.from_pandas(demand)
    if isinstance(products, pd.DataFrame):
        products = pl.from_pandas(products)
    if isinstance(warehouses, pd.DataFrame):
        warehouses = pl.from_pandas(warehouses)

    products_ext = products.with_columns(
        products.select('base_popularity_class')
        .to_dummies(drop_first=True)
    )
    warehouses_ext = warehouses.with_columns(
        warehouses.select('size_class')
        .to_dummies(drop_first=True)
    )

    return (
        demand.join(
            products_ext,
            on='sku_id',
            how='left'
        )
        .join(
            warehouses_ext,
            on='warehouse_id',
            how='left'
        )
    )

def select_subset(df: pl.DataFrame, 
                  id: str, 
                  warehouse_ids: list[str], 
                  aggregation_level: str = 'sku_id',
                  aggregate_n_days: int = 1,
                  start: pl.Date = datetime(2020, 1, 6), end: pl.Date = datetime(2024, 2, 17)) -> pl.DataFrame:
    """A smart query for quick selection, aggregation and cleaning.

    Parameters
    ----------
    df: pl.DataFrame
        The enlarged daily_demand table (commonly output of merge_features(...)).
    id: str
        The key for filtering on aggregation_level.
    warehouse_ids: list[str]
        The warehouses we want to consider in the selection.
    aggregate_n_days: int
        Set equal to 7 to aggregate weekly data. Default 1=daily data.
    start: Date
        From when.
    end: Date
        To when.

    Returns
    -------
    A filtered and aggregated table.

    Notes
    -----
    Boolean variables are aggregated in order to result True if at least one was true,
    continuous variables are aggregated with the mean.
    """

    agg_levels = ('sku_id', 'category', 'subcategory', 'base_popularity_class')
    assert aggregation_level in agg_levels, f"Valid aggregation levels are {agg_levels}"

    if isinstance(df, pd.DataFrame):
        df = pl.from_pandas(df)

    return (
        df.filter(
            (pl.col(aggregation_level) == id) & (pl.col('warehouse_id').is_in(warehouse_ids)) &
            pl.col('is_active') & pl.col('date').is_between(start, end)
        )
        .with_columns(
            pl.col('demand_qty').fill_null(strategy='forward', limit=14).fill_null(0), 
            # data during lockdown are often not available
            pl.col('promotion_active').fill_null(False),
            pl.col('weather_goodness').fill_null(strategy='forward', limit=7).fill_null(0.6).fill_nan(0.6)
        )
        .group_by(['date', aggregation_level])  
        .agg(
            pl.col('demand_qty').sum(),
            pl.col('weather_goodness').mean(),
            pl.col('unit_cost_eur').mean(),
            pl.col('is_holiday').any(),
            pl.col('base_popularity_class_Medium').any(),
            pl.col('base_popularity_class_High').any(),
            pl.col('weather_sensitivity').mean(),
            pl.col('promotion_active').any()
            
        )
        .sort(['date', aggregation_level])
        .group_by_dynamic('date', every=f"{aggregate_n_days}d", 
                          start_by='monday', group_by=aggregation_level)
        .agg(
            pl.col('demand_qty').sum(),
            pl.col('weather_goodness').mean(),
            pl.col('unit_cost_eur').mean(),
            pl.col('is_holiday').any(),
            pl.col('base_popularity_class_Medium').any(),
            pl.col('base_popularity_class_High').any(),
            pl.col('weather_sensitivity').mean(),
            pl.col('promotion_active').any()
        )
        .sort('date')
        # .upsample(time_column='date', every=f"{aggregate_n_days}d", by=aggregation_level)
    )