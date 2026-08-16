# Prosper or Perish static modifiers

Python 3.12 project (`uv`). Package: `popsm`. Do not commit `data/` or `.venv/`.

## Layout

- `data/input_data/gaez/` — GAEZ rasters, **keep FAO's `DATA/GAEZ-V5/...` paths**
- `data/output_data/people_fed_yearly/` — PFY rasters (`{layer}_{water}.tif`) plus optional `population_capacity.tif`
- `data/output_data/trade_goods/{category}/{good}/` — per-good maps (`{good}_{water}.tif`, optional `output_modifier.tif`)
- `data/output_data/eu5_map/` — QGIS overlay: georeferenced `locations.tif` + warped rasters in `layers/`
- `config/gaez.yaml` — which GAEZ layers to download (empty filter lists = all)
- `config/pfy.yaml` — People Fed Yearly job spec (climate, water × input, optional `steps`)
- `config/crops.yaml` — Module V crop codes, CADI kcal/100g, include flags
- `config/trade_goods/crops/{good}.yaml` — EU5 crop job spec (GAEZ codes, water × input, optional `steps`)
- `config/eu5_map.yaml` — EU5 map projection, vanilla `locations.png`, ownable-location parquet
- `config/availability/` — 1337 crop-availability masks for PFY: `regions.yaml`, `regions.tif` (GAEZ 5′ uint8 IDs), `crops.yaml` allow-lists, `research/{CODE}.yaml` verdicts

## Commands

```bash
uv sync
uv run setup-gaez --dry-run
uv run setup-gaez
uv run setup-gaez --only yc
uv run compute-pfy --dry-run
uv run compute-pfy
uv run compute-pfy --water HILM
uv run compute-trade-good coffee --dry-run
uv run compute-trade-good coffee
uv run compute-trade-good coffee --water HRLM
uv run map-to-eu5 --dry-run
uv run map-to-eu5 --pfy
uv run map-to-eu5 data/output_data/people_fed_yearly
uv run pfy-stats
uv run pfy-stats --by region
uv run build-availability-regions
uv run pytest
```

Add new GAEZ layers in `config/gaez.yaml`, not as one-off download scripts.

## Data notes

- `yc` → GAEZ v5 `RES05-YCX` (attainable yield, current cropland, kg/ha)
- Cropland shares → `LR-LCC` LC02/LC12 + `LR-IRR`
- Module VI harvested area → `RES06-HAR` (`WSR` rain-fed, `WSI` irrigated, `WST` total). Pixel values are **1000 ha** (GeoTIFF scale tag); PFY multiplies by that scale.
- PFY default is CADI mix plus empty-area fill: remaining legal mix is scaled over `reassign_area` harvested hectares (`none` / `renormalize`; area `caloric` / `all_but_fodder` / `all`). Cells with no legal mix use argmax of allowed crops. Set `aggregation: argmax` for calorie-optimal crop per cell. The `argmax_crop` map is always written.
- Default water/input layer in `config/pfy.yaml` is `LRLM` (string or list; each writes `{layer}_{water}.tif` in one folder)
- PFY applies 1337 availability masks from `config/availability` **before** mix/argmax (disallowed GAEZ yields become NaN). With `reassign: none` that harvested area is dropped; with `renormalize` it is filled from the remaining mix. `availability: null` in a job YAML disables this. Rebuild `regions.tif` with `build-availability-regions` (Natural Earth 50m countries on the 5′ grid).
- `compute-pfy` `steps.location_mean` maps `pfy_cell` onto ownable EU5 locations (`statistic: mean` → `population_capacity.tif`)
- `pfy-stats` prints min/max/mean/median/count/sum of that painted raster per `macro_region` (or `--by region` / `area` / `super_region` / `province`)
- QGIS: each GeoTIFF is written with a same-name `.qml` (Viridis for PFY, paletted crops for `argmax_crop`)
- QGIS EU5 overlay: `map-to-eu5` warps geographic rasters onto `locations.png` using the Constructor cylindrical calibration (lon linear in x, lat cubic in y). Open `data/output_data/eu5_map/eu5_map.qgs`. All layers share a local pixel CRS so they stack on the game map. Use `--scale 0.25` for a lighter QGIS project. Point `config/eu5_map.yaml` at the EU5 install if `locations.png` is not at the default Steam path.
- Ownable locations: `config/eu5_map.yaml` `labeling_baseline` defaults to the v1 parquet (`../ProsperOrPerishLabelingPipeline/base_data/locations_with_raw_material.parquet`). `location_mean` paints only rows with `raw_material`; other PNG colors stay nodata.
