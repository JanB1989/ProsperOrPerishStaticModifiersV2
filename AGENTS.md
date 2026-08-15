# Prosper or Perish static modifiers

Python 3.12 project (`uv`). Package: `popsm`. Do not commit `data/` or `.venv/`.

## Layout

- `data/input_data/gaez/` — GAEZ rasters, **keep FAO's `DATA/GAEZ-V5/...` paths**
- `data/output_data/` — generated outputs
- `config/gaez.yaml` — which GAEZ layers to download (empty filter lists = all)

## Commands

```bash
uv sync
uv run setup-gaez --dry-run
uv run setup-gaez
uv run setup-gaez --only yc
```

Add new GAEZ layers in `config/gaez.yaml`, not as one-off download scripts.

## Data notes

- `yc` → GAEZ v5 `RES05-YCX` (attainable yield, current cropland, kg/ha)
- Cropland shares → `LR-LCC` LC02/LC12 + `LR-IRR`
- Module VI water split → `RES06-HAR` (`WSR` rain-fed, `WSI` irrigated, `WST` total)
