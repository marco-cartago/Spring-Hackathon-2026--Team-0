import tkinter as tk
import pygubu
import os
import json
import pathlib
import random
import pandas as pd
import numpy as np
import openpyxl
import datetime

# import forecasting


def load_tabular_dataset(base_path: str, schema_path: str) -> dict:

    """
    Given the directory to search in loads the database files in memory
    """

    with open(schema_path) as f:
        all_schemas = json.load(f)

    DTYPE_MAP = {
        "int8": "Int8", "int16": "Int16",
        "int32": "Int32", "int64": "Int64",
        "float32": "float32", "float64": "float64",
        "string": "string", "bool": "boolean",
        "timestamp[us]": "datetime64[us]",
        "timestamp[ms]": "datetime64[ms]",
        "date32": "object",
    }

    base = pathlib.Path(base_path)
    tables = {}

    for filename, schema_def in all_schemas.items():
        file_path = base / (filename if filename.endswith(".parquet") else f"{filename}.parquet")

        if not file_path.exists():
            print(f"Warning: '{file_path}' not found, skipping.")
            continue

        fields = schema_def.get("fields", {})

        df = pd.read_parquet(file_path, columns=list(fields.keys()))

        # Cast dtypes
        for field_name, field_meta in fields.items():
            dtype = DTYPE_MAP.get(field_meta["type"])
            if dtype and field_name in df.columns:
                if field_meta["type"] == "date32":
                    df[field_name] = pd.to_datetime(df[field_name])
                else:
                    df[field_name] = df[field_name].astype(dtype)

        # Package into a single dict
        table_key = filename.removesuffix(".parquet")
        tables[table_key] = df

    return tables

def stockout_rate(tables):
    
    """
    Proportion of active days that ended in a stockout.
    """

    df = tables["daily_demand"]
    active_days = df.groupby("warehouse_id")["is_active"].sum()
    stockouts = df.groupby("warehouse_id")["stockout_flag"].sum()

    return (stockouts / active_days).rename("stockout_rate").to_frame()

def safety_stock_breach_rate(tables):
    
    """
    Fraction of days where received_qty was triggered by a safety‑stock breach.
    """

    shipments = tables["inter_warehouse_shipments"]
    breaches = shipments[shipments["trigger"] == "safety_stock_breach"]\
        .groupby("to_warehouse_id")["shipment_id"].count()
    total_arrivals = shipments.groupby("to_warehouse_id")["shipment_id"].count()
    rate = breaches / total_arrivals
    return rate.rename("safety_stock_breach_rate").to_frame()

class WindowedApp(object):


    def __init__(self, ui_file_path, master, database, forecast_model):

        """
        Constructor for the window. Takes as input:

         - `ui_file`: Path of where the .ui file specifing the interface structure is located. 
         - `master`: The root window on which to construct the application.
         - `database`: The database from which to load the data for plots and visualizations.
        
        """
        # Stores models
        self.forecast_model = forecast_model

        # Inits the window schema with pygubu
        self.builder = pygubu.Builder()
        self.builder.add_from_file(ui_file_path)

        # Main widgets
        self.root = self.builder.get_object('master', master) or master
        self.canvas = self.builder.get_object('canvas', master)
        self.treeview = self.builder.get_object('optimizer_treeview', master)
        self.builder.connect_callbacks(self)
        
        # Construct corrispondences from OIDs to warehouse id
        # useful for the interactive factory graph
        self.warehouses_oid = dict()
        
        # Bindings to database tables
        self.forecast = None
        self.database = database
        self.warehouses = database["warehouses"]
        self.warehouses_positions = dict(
            zip(self.warehouses["warehouse_id"], zip(self.warehouses["lat"], self.warehouses["lon"]))
        )
        
        # Forecast parameters
        self.inter_shipments = database.get("inter_warehouse_shipments")
        self.daily_demand = database["daily_demand"]
        self.products = database.get("products")
        self.warehouse_product_config = database.get("warehouse_product_config")
        self.current_wh_id = None
        self._setup_sku_dropdown(master)
        self._refresh_demand_summary()

        # Export options
        self.export_all_optimizer = False
        self.export_all_warehouse = False
        self.export_all_forecast = False

        # Warehouse syles for drawing
        wh_sizes = {"L": 7, "M": 6, "S": 5}
        wh_colors = {"L": '#add8e6', "M": '#ffa500', "S": '#ff0000'}
        self.warehouses_style = dict(
            zip(self.warehouses["warehouse_id"], 
            map(
                lambda x : (wh_sizes[x], wh_colors[x]), 
                self.warehouses["size_class"])
            )
        )

        # Current state of the optimisation table
        self.current_optimizations = None
        self._generate_dummy_optimizations()

        # Inits canvas by draiwing the cities
        self._init_canvas()

        # Load a precomputed forecast
        self.forecast_df = pd.read_parquet("./data/preds_sku_id_2023-11-1_to_2024-5-1.parquet")
        self.forecast_df["date"] = pd.to_datetime(self.forecast_df["date"])
        self.forecast_df["warehouse_id"] = self.forecast_df["warehouse_id"].astype(str)
        #print(self.forecast_df["sku_id"].isna().sum(), "NaN sku_ids out of", len(self.forecast_df))

    @staticmethod
    def _project_lat_lon(lat, lon, min_lat, min_lon, range_scale_x, range_scale_y, border, sq):
        x = border + ((lon - min_lon) / range_scale_x) * sq
        y = border + sq - ((lat - min_lat) / range_scale_y) * sq
        return x, y

    def _compute_forecast_demand_and_inflows(self, forecast_rows: pd.DataFrame):
        """
        Compute forecasted demand (and optional inflows) for the given horizon window.
        This is the integration point for the forecast deliverable.
        Replace the internals of this method with the real forecast model, but keep
        the returned dataframe schema stable:
          - forecast_demand_df: columns ['sku_id', 'forecast_demand_qty']
          - inflows_df: columns ['sku_id', 'forecast_inflows_qty'] (0 if unavailable)

        """
        # --- this is mock forecast: use historical aggregated demand ---
        demand_col = "yhat" if "yhat" in forecast_rows.columns else "demand_qty"
        forecast_demand_df = (
            forecast_rows.groupby("sku_id", as_index=False)[demand_col].sum()
        ).rename(columns={demand_col: "forecast_demand_qty"})

        # --- Optional inflows (only if columns exist) ---
        received_col = "received_qty" if "received_qty" in forecast_rows.columns else None
        production_col = "production_qty" if "production_qty" in forecast_rows.columns else None

        if received_col is None and production_col is None:
            inflows_df = pd.DataFrame(columns=["sku_id", "forecast_inflows_qty"])
            return forecast_demand_df, inflows_df

        inflows_df = pd.DataFrame(columns=["sku_id", "forecast_inflows_qty"])

        parts = []
        if received_col is not None:
            recv = (
                forecast_rows.groupby("sku_id", as_index=False)[received_col].sum().rename(columns={received_col: "recv_qty"})
            )
            parts.append(recv)
        if production_col is not None:
            prod = (
                forecast_rows.groupby("sku_id", as_index=False)[production_col].sum().rename(columns={production_col: "prod_qty"})
            )
            parts.append(prod)

        if len(parts) == 1:
            # Only one inflow source: rename it to forecast_inflows_qty
            inflows_df = parts[0].rename(columns={"recv_qty": "forecast_inflows_qty", "prod_qty": "forecast_inflows_qty"})
        else:
            # Two inflow sources: outer merge and sum
            inflows_df = parts[0].merge(parts[1], on="sku_id", how="outer")
            inflows_df["forecast_inflows_qty"] = (
                inflows_df["recv_qty"].fillna(0) + inflows_df["prod_qty"].fillna(0)
            )
            inflows_df = inflows_df[["sku_id", "forecast_inflows_qty"]]

        return forecast_demand_df, inflows_df

    def _setup_sku_dropdown(self, master):
        self.sku_combo = self.builder.get_object("sku_combo", master)
        if self.products is not None and len(self.products) > 0:
            skus = sorted(self.products["sku_id"].astype(str).unique().tolist())
        else:
            skus = sorted(self.daily_demand["sku_id"].astype(str).unique().tolist())
        self.sku_combo["values"] = skus
        if skus:
            self.sku_combo.set(skus[0])
        self.sku_combo.bind("<<ComboboxSelected>>", self.on_sku_selected)

    def on_sku_selected(self, event=None):
        self._refresh_demand_summary()

    def _refresh_demand_summary(self):
        msg_widget = self.builder.get_object("message_forecast", self.root)
        sku_selected = self.sku_combo.get()

        if not sku_selected:
            msg_widget.config(text="No SKU in catalog.")
            return
        if self.current_wh_id is None:
            msg_widget.config(
                text=f"SKU {sku_selected}: select a warehouse on the map for demand risk details."
            )
            return

        horizon_days = 7
        wh_id = str(self.current_wh_id)

        # Only change
        wh_df = self.forecast_df[
            self.forecast_df["warehouse_id"].astype(str) == wh_id
        ]
        if wh_df.empty:
            msg_widget.config(text=f"No daily_demand rows for warehouse {wh_id}.")
            return

        max_date = wh_df["date"].max()
        cutoff = max_date - pd.Timedelta(days=horizon_days)
        current_day_candidates = wh_df[wh_df["date"] <= cutoff]

        if current_day_candidates.empty:
            msg_widget.config(
                text=f"Not enough history in daily_demand for warehouse {wh_id} to compute a {horizon_days}-day risk window."
            )
            return

        current_day = current_day_candidates["date"].max()
        forecast_end = min(max_date, current_day + pd.Timedelta(days=horizon_days))

        current_rows = wh_df[wh_df["date"] == current_day]
        forecast_rows = wh_df[
            (wh_df["date"] > current_day) & (wh_df["date"] <= forecast_end)
        ]
        if forecast_rows.empty:
            msg_widget.config(
                text=f"No forecast window rows from {current_day.date()} to {forecast_end.date()} for warehouse {wh_id}."
            )
            return

        # Current stock per SKU at current_day
        current_stock_df = (
            current_rows.groupby("sku_id", as_index=False)["stock_qty"].last()
        ).rename(columns={"stock_qty": "current_stock_qty"})

        # Forecast demand/inflows for the horizon window.

        forecast_demand_df, inflows_df = self._compute_forecast_demand_and_inflows(
            forecast_rows
        )
        # print(forecast_demand_df, inflows_df)

        # Combine into a risk table for all SKUs in the warehouse
        risk_df = current_stock_df.merge(forecast_demand_df, on="sku_id", how="inner")
        risk_df = risk_df.merge(inflows_df, on="sku_id", how="left")
        risk_df["forecast_inflows_qty"] = risk_df["forecast_inflows_qty"].fillna(0)

        # Safety stock per SKU (if available); missing => 0 (so "under safety" reduces to "projected < 0")
        if self.warehouse_product_config is not None:
            cfg = self.warehouse_product_config
            cfg_wh = cfg[cfg["warehouse_id"].astype(str) == wh_id][
                ["sku_id", "safety_stock_units"]
            ]
            risk_df = risk_df.merge(cfg_wh, on="sku_id", how="left")
        else:
            risk_df["safety_stock_units"] = 0

        if "safety_stock_units" not in risk_df.columns:
            risk_df["safety_stock_units"] = 0
        risk_df["safety_stock_units"] = risk_df["safety_stock_units"].fillna(0)

        # Projected end-of-horizon stock
        risk_df["projected_stock_end"] = (
            risk_df["current_stock_qty"]
            + risk_df["forecast_inflows_qty"]
            - risk_df["forecast_demand_qty"]
        )

        risk_df["shortage"] = risk_df["projected_stock_end"] < 0
        risk_df["under_safety"] = risk_df["projected_stock_end"] < risk_df["safety_stock_units"]
        risk_df["risk_score"] = (
            risk_df["safety_stock_units"] - risk_df["projected_stock_end"]
        ).clip(lower=0)

        # Selected SKU status
        selected_mask = risk_df["sku_id"].astype(str) == str(sku_selected)
        selected = risk_df[selected_mask]
        if selected.empty:
            msg_widget.config(
                text=f"Selected SKU {sku_selected} has no rows in daily_demand for warehouse {wh_id} (within the computed horizon)."
            )
            return
        selected_row = selected.iloc[0]

        projected_end = float(selected_row["projected_stock_end"])
        safety = float(selected_row["safety_stock_units"])
        forecast_demand = float(selected_row["forecast_demand_qty"])
        forecast_inflows = float(selected_row["forecast_inflows_qty"])

        status = "✅ OK"
        foreground = "black"
        if bool(selected_row["shortage"]):
            status = "🚨 SHORTAGE"
            foreground = "red"
        elif pd.notna(selected_row["under_safety"]) and bool(selected_row["under_safety"]):
            status = "⚠️ UNDER SAFETY STOCK"
            foreground = "orange"

        # Products at risk: top-N risky SKUs for this warehouse
        top_n = 5
        at_risk = (
            risk_df[risk_df["risk_score"] > 0]
            .sort_values("risk_score", ascending=False)
            .head(top_n)
        )

        risk_lines = []
        product_meta = {}
        if self.products is not None and len(self.products) > 0 and not at_risk.empty:
            top_skus = at_risk["sku_id"].astype(str).tolist()
            prod_df = self.products[self.products["sku_id"].astype(str).isin(top_skus)]
            if "description" in prod_df.columns:
                for _, r in prod_df.iterrows():
                    product_meta[str(r["sku_id"])] = str(r["description"])

        for _, r in at_risk.iterrows():
            sku = str(r["sku_id"])
            proj = float(r["projected_stock_end"])
            saf = float(r["safety_stock_units"])
            if sku in product_meta:
                risk_lines.append(f"- {sku} ({product_meta[sku]}): proj {proj:.0f} | safety {saf:.0f}")
            else:
                risk_lines.append(f"- {sku}: proj {proj:.0f} | safety {saf:.0f}")

        horizon_text = (
            f"Forecast horizon: {current_day.date()} → {forecast_end.date()} ({horizon_days}d window)"
        )
        safety_note = ""
        if self.warehouse_product_config is None:
            safety_note = "\nNote: warehouse_product_config not found; safety_stock assumed 0."

        msg_widget.config(
            foreground=foreground,
            text=(
                f"Warehouse {wh_id} | Selected SKU {sku_selected}\n"
                f"{horizon_text}\n"
                f"Current stock: {float(selected_row['current_stock_qty']):.0f}\n"
                f"Forecast demand: {forecast_demand:.0f} | Expected inflows: {forecast_inflows:.0f}\n"
                f"Projected stock end: {projected_end:.0f} | Safety stock: {safety:.0f}\n"
                f"Status: {status}\n\n"
                f"Top at-risk products:{'' if risk_lines else ' None'}\n"
                + ("\n".join(risk_lines) if risk_lines else "")
                + safety_note
            ),
        )

    def _init_canvas(self, border=40, vpad=10):

        """
        Draws shipment lines between warehouses, then each warehouse on the canvas;
        populates `warehouses_oid`.
        """

        width = self.canvas.winfo_reqwidth()
        height = self.canvas.winfo_reqheight()

        coords = [self.warehouses_positions[wh] for wh in self.warehouses_positions]
        lats = [c[0] for c in coords]
        lons = [c[1] for c in coords]

        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)
        range_scale_x = max_lon - min_lon
        range_scale_y = max_lat - min_lat
        if range_scale_x == 0:
            range_scale_x = 1
        if range_scale_y == 0:
            range_scale_y = 1
        sq = min(width, height) - 2 * border

        if self.inter_shipments is not None and len(self.inter_shipments) > 0:
            edges = self.inter_shipments[
                ["from_warehouse_id", "to_warehouse_id"]
            ].drop_duplicates()
            for _, row in edges.iterrows():
                fa = row["from_warehouse_id"]
                ta = row["to_warehouse_id"]
                
                if fa not in self.warehouses_positions or ta not in self.warehouses_positions:
                    continue
                
                lat1, lon1 = self.warehouses_positions[fa]
                lat2, lon2 = self.warehouses_positions[ta]
                
                x1, y1 = self._project_lat_lon(
                    lat1, lon1, min_lat, min_lon, range_scale_x, range_scale_y, border, sq
                )

                x2, y2 = self._project_lat_lon(
                    lat2, lon2, min_lat, min_lon, range_scale_x, range_scale_y, border, sq
                )

                self.canvas.create_line(
                    x1, y1, x2, y2,
                    fill="#888888",
                    width=1,
                    dash=(4, 3),
                    tags="shipment_line",
                )

        for wh, (lat, lon) in self.warehouses_positions.items():
            x, y = self._project_lat_lon(
                lat, lon, min_lat, min_lon, range_scale_x, range_scale_y, border, sq
            )

            rad, col = self.warehouses_style[wh]

            oid = self.canvas.create_oval(
                x - rad, y - rad,
                x + rad, y + rad,
                fill=col, outline=""
            )

            self.warehouses_oid[oid] = wh


    def _update_info_tabs(self, wh):

        """
        When a new warehouse is selected from the map this 
        function triggers the update of the all the other 
        panel info.
        """

        self._update_warehouse_tab(wh)
        self._update_forecast_tab(wh)
        self._update_optimization_treeview(wh)

    def _generate_dummy_optimizations(self,sz=100):
        
        """
        Create a dummy DataFrame with 20 rows that mimics an
        optimization request:
        dispatch_day | from_warehouse_id | to_warehouse_id | sku_id | quantity
        """
        
        dispatch_day = np.random.randint(1, 6, size=sz)
        warehouses = ["W01", "W02", "W03", "W04", "W05", "W06", "W07"]
        from_warehouse = [random.choice(warehouses) for _ in range(sz)]
        to_warehouse   = [random.choice(warehouses) for _ in range(sz)]
        sku_choices = ["A001", "A002", "B001", "B002"]
        sku_id = [random.choice(sku_choices) for _ in range(sz)]
        quantity = np.random.randint(1, 500, size=sz)
        # Assemble the DataFrame
        self.current_optimizations = pd.DataFrame({
            "dispatch_day":      dispatch_day,
            "from_warehouse_id": from_warehouse,
            "to_warehouse_id":   to_warehouse,
            "sku_id":            sku_id,
            "quantity":         quantity
        })

    def _update_optimization_treeview(self, wh):

        """
        Refresh the Treeview with the contents of `self.current_optimizations`
        for the currently selected warehouse.
        """

        columns = ('dispatch_day', 'to_warehouse_id', 'sku_id', 'quantity')
        col_headers = ('Dispatch Day', 'To', 'SKU', 'Quant.')

        tv = self.treeview
        tv["columns"] = columns
        tv["show"] = "headings"                

        # Configure columns
        for col_id, header in zip(columns, col_headers):
            tv.column(col_id, width=80, anchor="w")
            tv.heading(col_id, text=header)

        # Remove any rows that are already displayed
        for item in tv.get_children():
            tv.delete(item)

        self.treeview.tag_configure('odd',  background='#f0f0f0')
        self.treeview.tag_configure('even', background='#ffffff')

        filtered_wh_table = self.current_optimizations[
            self.current_optimizations["from_warehouse_id"] == wh
        ]

        for i, (_, row) in enumerate(filtered_wh_table.iterrows()):   
            values = tuple(row[col] for col in columns)          
            tag = 'odd' if i % 2 else 'even'                     
            self.treeview.insert(
                parent='', index='end', iid=i, values=values, tags=(tag,))


    def _update_forecast_tab(self, wh):

        """
        Caller for updating the forecast tab.
        """

        self.current_wh_id = wh
        self._refresh_demand_summary()


    def _update_warehouse_tab(self, wh):

        """
        Updates the main info of the warehous tab.
        """

        wh_info = self.warehouses[self.warehouses["warehouse_id"] == wh]
        msg = f"Warehouse: {wh}\nName: {wh_info["name"].item()}\nRegion: {(wh_info["region"]).item()}\nSize: {wh_info["size_class"].item()}"
        
        self.builder.get_object('message_warehouse').config(
            text=msg
        )
        sb = safety_stock_breach_rate(self.database)
        metric1 = round(sb.iloc[int(wh[1:])-1].item(), ndigits=5)
        self.builder.get_object('wh_info_stock_breach_rate').config(
            text=f"{metric1}"
        )
        
        sr = stockout_rate(self.database)
        metric2 = round(sr.iloc[int(wh[1:])-1].item(), ndigits=5)
        self.builder.get_object('wh_info_stockout_rate').config(
            text=f"{metric2}"
        )


    def on_canvas_click(self, event):
        
        """
        On click finds the closest warehouse to the cursor.
        Proceeds to update the tabs in all the visualization with information
        that concerns that particular warehouse.
        """

        oid = None
        for cid in self.canvas.find_closest(event.x, event.y):
            if cid in self.warehouses_oid:
                oid = cid
                break
        if oid is None:
            return

        self._update_info_tabs(self.warehouses_oid[oid])

        # Remove and set highlight with a certain delay
        self.canvas.itemconfig(oid, outline="black", width=2)
        self.root.after(1000, lambda i=oid: self.canvas.itemconfig(i, outline="", width=1))


    def export_optimizer_fn(self):
        
        wh = self.current_wh_id
        now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")    
        file_path = f"results_{now}.xlsx"
        selection = None

        if self.export_all_optimizer:
            selection = self.current_optimizations[self.current_optimizations["from_warehouse_id"] == wh]
        else:
            selection = self.current_optimizations
            
        selection.to_excel(
                file_path, 
                sheet_name="Data", 
                engine="openpyxl",
                index=False
            )


    def export_warehouse_fn(self):
        # example: update message widget
        msg = "Warehouse exported to Excel (example)."
        self.builder.get_object('message_warehouse').config(text=msg)


    def export_forecast_fn(self):
        # your forecast message widget id is message6 in the .ui
        self.builder.get_object('message_forecast').config(text=msg)


    def export_all_optimizer_fn(self):
        self.export_all_optimizer = not self.export_all_optimizer


    def export_all_warehouse_fn(self):
        self.export_all_warehouse = not self.export_all_warehouse


    def export_all_forecast_fn(self):
        self.export_all_forecast = not self.export_all_forecast


if __name__ == "__main__":

    # Interface specification
    ui_file_path = './gui/gui.ui'

    # Init models
    # forecast_model = fc.HeteroProphet()


    # Load the database from the data folder
    database = load_tabular_dataset("./data", "./data/schema.json")
    root = tk.Tk()
    root.title("Demo")

    app = WindowedApp(ui_file_path, root, database, 0)
    root.mainloop()
