# Prosper or Perish static modifiers

Python 3.12 project (`uv`). Package: `popsm`. Do not commit `data/` or `.venv/`.

## Layout

- `data/input_data/gaez/` — GAEZ rasters, **keep FAO's `DATA/GAEZ-V5/...` paths**
- `data/output_data/people_fed_yearly/attainable/calorie_optimal/{period}/{model}/{scenario}/{water}/` — PFY rasters (QGIS loads matching `.qml` Viridis styles automatically)
- `data/output_data/trade_goods/{category}/{good}/` — per-good maps (`{good}_{water}.tif`, optional `output_modifier.tif`)
- `data/output_data/eu5_map/` — QGIS overlay: georeferenced `locations.tif` + warped rasters in `layers/`
- `config/gaez.yaml` — which GAEZ layers to download (empty filter lists = all)
- `config/pfy.yaml` — People Fed Yearly Attainable pipeline (water management, period, mask)
- `config/crops.yaml` — Module V crop codes, CADI kcal/100g, include flags
- `config/trade_goods/crops/{good}.yaml` — EU5 crop job spec (GAEZ codes, water × input, optional `steps`)
- `config/eu5_map.yaml` — EU5 map projection, vanilla `locations.png`, ownable-location parquet

## Commands

```bash
uv sync
uv run setup-gaez --dry-run
uv run setup-gaez
uv run setup-gaez --only yc
uv run compute-pfy --dry-run
uv run compute-pfy
uv run compute-trade-good coffee --dry-run
uv run compute-trade-good coffee
uv run compute-trade-good coffee --water HRLM
uv run map-to-eu5 --dry-run
uv run map-to-eu5 --pfy
uv run map-to-eu5 data/output_data/people_fed_yearly/attainable/calorie_optimal/HP0120/AGERA5/HIST/HRLM
uv run pytest
```

Add new GAEZ layers in `config/gaez.yaml`, not as one-off download scripts.

## Data notes

- `yc` → GAEZ v5 `RES05-YCX` (attainable yield, current cropland, kg/ha)
- Cropland shares → `LR-LCC` LC02/LC12 + `LR-IRR`
- Module VI water split → `RES06-HAR` (`WSR` rain-fed, `WSI` irrigated, `WST` total)
- PFY attainable is **max calorie crop per cell**, not CADI's observed harvested-area mix:
  `kcal/ha_c = yield_kg/ha_c × kcal_per_100g_c × 10`, then `c_max = argmax_c(kcal/ha_c)`
- Default water/input layers in `config/pfy.yaml` are `LRLM`, `HRLM`, `LILM`, `HILM` (string or list; each writes its own folder)
- QGIS: each GeoTIFF is written with a same-name `.qml` (Viridis for PFY, paletted crops for `argmax_crop`)
- QGIS EU5 overlay: `map-to-eu5` warps geographic rasters onto `locations.png` using the Constructor cylindrical calibration (lon linear in x, lat cubic in y). Open `data/output_data/eu5_map/eu5_map.qgs`. All layers share a local pixel CRS so they stack on the game map. Use `--scale 0.25` for a lighter QGIS project. Point `config/eu5_map.yaml` at the EU5 install if `locations.png` is not at the default Steam path.
- Ownable locations: `config/eu5_map.yaml` `labeling_baseline` defaults to the v1 parquet (`../ProsperOrPerishLabelingPipeline/base_data/locations_with_raw_material.parquet`). `location_mean` paints only rows with `raw_material`; other PNG colors stay nodata.
