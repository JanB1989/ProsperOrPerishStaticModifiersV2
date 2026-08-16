# Prosper or Perish static modifiers

Python 3.12 project (`uv`). Package: `popsm`. Do not commit `data/` or `.venv/`.

## Layout

- `data/input_data/gaez/` — GAEZ rasters, **keep FAO's `DATA/GAEZ-V5/...` paths**
- `data/output_data/people_fed_yearly/attainable/calorie_optimal/{period}/{model}/{scenario}/{water}/` — PFY rasters (QGIS loads matching `.qml` Viridis styles automatically)
- `data/output_data/trade_goods/{category}/{good}/` — per-good outputs (`crops`, `animals`, `deposits`, `manufactured`, `other`)
- `config/gaez.yaml` — which GAEZ layers to download (empty filter lists = all)
- `config/pfy.yaml` — People Fed Yearly Attainable pipeline (water management, period, mask)
- `config/crops.yaml` — Module V crop codes, CADI kcal/100g, include flags
- `config/trade_goods/crops/{good}.yaml` — EU5 crop → GAEZ crop codes (each GAEZ code in at most one config)

## Commands

```bash
uv sync
uv run setup-gaez --dry-run
uv run setup-gaez
uv run setup-gaez --only yc
uv run compute-pfy --dry-run
uv run compute-pfy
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
