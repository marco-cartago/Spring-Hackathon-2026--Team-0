# Relational Scheme — CS3/Cybertec/Novalia Spring Hackathon 2026

```mermaid
erDiagram

    warehouses {
        STRING warehouse_id PK
        STRING name
        STRING city
        STRING region
        FLOAT  lat
        FLOAT  lon
        ENUM   size_class
        INT    floor_area_m2
        INT    max_storage_units
        INT    num_docks
    }

    products {
        STRING sku_id            PK
        STRING category
        STRING subcategory
        STRING description
        FLOAT  unit_cost_eur
        FLOAT  unit_weight_kg
        BOOL   perishable
        INT    shelf_life_days
        ENUM   base_popularity_class
        FLOAT  weather_sensitivity
    }

    warehouse_distances {
        STRING from_warehouse_id PK "FK → warehouses"
        STRING to_warehouse_id   PK "FK → warehouses"
        FLOAT  distance_km
        INT8   lead_time_days
    }

    warehouse_product_config {
        STRING warehouse_id          PK "FK → warehouses"
        STRING sku_id                PK "FK → products"
        INT32  production_rate_per_day
        INT32  safety_stock_units
        INT32  reorder_point_units
        INT32  initial_stock_units
        INT16  active_from_day
        INT16  active_to_day
    }

    daily_demand {
        DATE    date
        INT16   day_index
        STRING  warehouse_id             FK
        STRING  sku_id                   FK
        BOOL    is_active
        INT32   stock_qty
        INT32   demand_qty
        INT32   unmet_demand_qty
        INT32   production_qty
        INT32   received_qty
        INT32   shipped_to_network_qty
        INT32   local_client_sales_qty
        FLOAT32 unit_cost_eur
        BOOL    promotion_active
        FLOAT32 weather_goodness
        INT8    day_of_week
        INT8    week_of_year
        INT8    month
        BOOL    is_holiday
        BOOL    stockout_flag
        INT8    lead_time_incoming_days
    }

    inter_warehouse_shipments {
        STRING  shipment_id       PK
        INT16   dispatch_day
        INT16   arrival_day
        STRING  from_warehouse_id FK
        STRING  to_warehouse_id   FK
        STRING  sku_id            FK
        INT32   quantity
        ENUM    trigger           "safety_stock_breach | rebalancing"
        FLOAT32 unit_cost_eur
    }

    warehouses ||--o{ warehouse_distances        : "from_warehouse_id"
    warehouses ||--o{ warehouse_distances        : "to_warehouse_id"
    warehouses ||--o{ warehouse_product_config   : "warehouse_id"
    warehouses ||--o{ daily_demand               : "warehouse_id"
    warehouses ||--o{ inter_warehouse_shipments  : "from_warehouse_id"
    warehouses ||--o{ inter_warehouse_shipments  : "to_warehouse_id"
    products   ||--o{ warehouse_product_config   : "sku_id"
    products   ||--o{ daily_demand               : "sku_id"
    products   ||--o{ inter_warehouse_shipments  : "sku_id"
```
