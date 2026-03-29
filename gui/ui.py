import tkinter as tk
import pygubu
import os
import json
import pyarrow
import pathlib
import random
import pandas as pd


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



class WindowedApp(object):


    def __init__(self, ui_file, master, database):

        """
        Constructor for the window. Takes as input:

         - `ui_file`: Path of where the .ui file specifing the interface structure is located. 
         - `master`: The root window on which to construct the application.
         - `database`: The database from which to load the data for plots and visualizations.
        
        """
        # Inits the window schema with pygubu
        self.builder = pygubu.Builder()
        self.builder.add_from_file(ui_file)

        self.root = self.builder.get_object('master', master) or master
        self.canvas = self.builder.get_object('canvas', master)
        self.builder.connect_callbacks(self)
        
        # Construct corrispondences from OIDs to warehouse id
        # useful for the interactive factory graph
        self.warehouses_oid = dict()

        self.warehouses = database["warehouses"]
        self.warehouses_positions = dict(
            zip(self.warehouses["warehouse_id"], zip(self.warehouses["lat"], self.warehouses["lon"]))
        )

        # Inits canvas by draiwing the cities
        self._init_canvas()


    def _init_canvas(self, border=40, radius=6.5):

        """
        Draws each warehouse on the canvas and populates the 
        `warehouses_oid` dict.
        """

        width = self.canvas.winfo_reqwidth()
        height = self.canvas.winfo_reqheight()

        coords = [self.warehouses_positions[wh] for wh in self.warehouses_positions]
        lats = [c[0] for c in coords]
        lons = [-c[1] for c in coords]

        range_scale_x = max(lons) - min(lons)
        range_scale_y = max(lats) - min(lats)
        sq = min(width, height) - 2*border


        for wh, (lat, lon) in self.warehouses_positions.items():
            x = border + sq - ((lon - min(lons)) / range_scale_x) * sq
            y = border + sq - ((lat - min(lats)) / range_scale_y) * sq
            r, g, b = [random.randint(0, 100) for _ in range(3)]
            col = f'#{r:02x}{g:02x}{b:02x}'
            oid = self.canvas.create_oval(
                x - radius, y - radius,
                x + radius, y + radius,
                fill=col, outline=""
            )
            self.warehouses_oid[oid] = wh


    def _update_info_tabs(self, wh):
        self._update_warehouse_tab(wh)
        self._update_forecast_tab(wh)


    def _update_forecast_tab(self, wh):
        pass


    def _update_warehouse_tab(self, wh):

        wh_info = self.warehouses[self.warehouses["warehouse_id"] == wh]
        msg = f"{wh_info["name"].item()} ({(wh_info["region"]).item()}) - {wh_info["size_class"].item()}"
        
        self.builder.get_object('message_warehouse').config(text=msg)


    def on_canvas_click(self, event):
        
        """
        On click finds the closest warehouse to the cursor.
        Proceeds to update the tabs in all the visualization with information
        that concerns that particular warehouse.
        """

        closest = self.canvas.find_closest(event.x, event.y)
        if not closest:
            return
        oid = closest[0]
        
        # Update all the other info tabs
        self._update_info_tabs(self.warehouses_oid[oid])

        # Remove and set highlight with a certain delay
        self.canvas.itemconfig(oid, outline="black", width=2)
        self.root.after(500, lambda i=oid: self.canvas.itemconfig(i, outline="", width=1))


    def export_warehouse_fn(self):
        # example: update message widget
        msg = "Warehouse exported to Excel (example)."
        self.builder.get_object('message_warehouse').config(text=msg)


    def export_forecast_fn(self):
        msg = "Forecast exported to Excel (example)."
        # your forecast message widget id is message6 in the .ui
        self.builder.get_object('message_forecast').config(text=msg)



if __name__ == "__main__":

    # Interface specification
    ui_file = os.path.join(os.path.dirname(__file__), 'gui.ui')

    # Load the database from the data folder
    database = load_tabular_dataset("./data", "./data/schema.json")
    
    root = tk.Tk()
    root.title("Demo")
    app = WindowedApp(ui_file, root, database)
    root.mainloop()
