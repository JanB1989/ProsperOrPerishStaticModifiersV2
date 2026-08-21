# Prosper or Perish static modifiers

Python 3.12 project (`uv`). Package: `popsm`. Do not commit `data/` or `.venv/`.

## Layout

- `data/input_data/gaez/` — GAEZ rasters, **keep FAO's `DATA/GAEZ-V5/...` paths**
- `data/input_data/hyde/` — HYDE 3.5 yearly NetCDF (`cropland.nc`, `pasture.nc`, `population.nc`, …)
- `data/output_data/hyde_3_5/` — HYDE 3.5 year slices (`{layer}_{year}.tif` + Viridis `.qml`) plus optional EU5 location paints (`population_locations_{year}.tif`, paletted `dominant_land_locations_{year}.tif`, `gaez_cell_mapping.tif`, `unmapped_gaez_land.tif`)
- `data/output_data/people_fed_yearly/` — PFY rasters (`{layer}_{water}.tif`) plus optional `population_capacity.tif`, `source_kcal_{water}.tif`, `gaez_cell_mapping.tif`, and `unmapped_gaez_land.tif`
- `data/output_data/trade_goods/crops/{good}/` — canonical per-good efficiency, extent, winner, score, and preview rasters
- `data/output_data/trade_goods/location_efficiency/` — combined 25-good location CSV/Parquet exports and reproducibility manifests
- `data/output_data/eu5_map/` — QGIS overlay: georeferenced `locations.tif` + warped rasters in `layers/`
- `config/gaez.yaml` — which GAEZ layers to download (empty filter lists = all)
- `config/hyde.yaml` — which HYDE 3.5 yearly NetCDF files to download
- `config/hyde_maps.yaml` — HYDE year slices to write (`years` + `maps`; empty maps = all; optional `steps`)
- `config/pfy.yaml` — People Fed Yearly job spec (climate, water × input, optional `steps`)
- `config/crops.yaml` — Module V crop codes, CADI kcal/100g, include flags
- `config/trade_goods/crops/{good}.yaml` — schema-v2 farmed-good components, conversions, management branches, labor models, confidence, and evidence IDs
- `config/plant_registry.yaml` — complete disposition of all configured GAEZ codes, including explicit cross-good output-form reuse
- `config/normalization_anchors.yaml` — frozen per-good log-Q05/log-Q95 anchors; changes require explicit recalibration
- `config/data_sources.yaml` — tracked source/version/license manifest; bulk source rasters remain ignored
- `config/custom_yields.yaml` / `config/auxiliary_surfaces.yaml` — evidence-gated custom yield, irrigation-demand, terrain, and water-access materialization jobs
- `config/trade_goods/audits.yaml` — post-score HYDE 1300 and 1337 historical-availability diagnostic contract
- `config/auxiliary_surfaces.yaml` — reviewed terrain-labor builds and HydroSHEDS distance/lift provenance registrations
- `research/farmed_goods/model_cards/` — one evidence and uncertainty card per EU5 farmed good
- `config/eu5_map.yaml` — EU5 map projection, vanilla `locations.png`, ownable-location parquet
- `config/availability/` — 1337 crop-availability masks for PFY: `regions.yaml`, `regions.tif` (GAEZ 5′ uint8 IDs), `crops.yaml` allow-lists, `research/{CODE}.yaml` verdicts

## Commands

```bash
uv sync
uv run setup-gaez --dry-run
uv run setup-gaez
uv run setup-gaez --only yc
uv run setup-gaez --only yxx
uv run setup-gaez --only wdl
uv run setup-gaez --only sxx
uv run setup-gaez --only sx3
uv run setup-gaez --only terrain-slope
uv run setup-hyde --dry-run
uv run setup-hyde
uv run setup-hyde --only land-use
uv run setup-hyde --only cropland.nc
uv run compute-hyde --dry-run
uv run compute-hyde
uv run compute-hyde --year 1337 --map cropland
uv run compute-pfy --dry-run
uv run compute-pfy
uv run compute-pfy --water HILM
uv run compute-trade-good coffee --dry-run
uv run compute-trade-good coffee
uv run compute-trade-good rice --water LRLM --water LILM
uv run compute-trade-good all --dry-run
uv run compute-trade-good all
uv run compute-trade-good all --calibrate-normalizers
uv run compute-trade-good sugar millet tea --provider gaez_yxx --pilot-normalizers
uv run export-location-efficiency
uv run materialize-custom-yields --config config/custom_yields.yaml --dry-run
uv run materialize-custom-yields --config config/custom_yields.yaml
uv run materialize-auxiliary-surfaces --dry-run
uv run materialize-auxiliary-surfaces
uv run map-to-eu5 --dry-run
uv run map-to-eu5 --pfy
uv run map-to-eu5 data/output_data/people_fed_yearly
uv run pfy-stats
uv run pfy-stats --by region
uv run pfy-stats --sources
uv run pfy-stats --sources --by region
uv run build-availability-regions
uv run pytest
```

Add new GAEZ layers in `config/gaez.yaml`, not as one-off download scripts.
Add HYDE NetCDF layers in `config/hyde.yaml`. Add years or maps to slice in `config/hyde_maps.yaml`.

## Data notes

- HYDE 3.5 yearly NetCDF (GCB 2025, DOI `10.24416/uu01-f45d44`) → `data/input_data/hyde/{file}.nc`. 5′ grids, 10 000 BCE–2025 CE. Land use is km²/cell; `grazing_land` is pasture + rangeland. Utrecht's vault may serve an HTML bot-check; retry from a browser or drop files in by hand.
- `compute-hyde` reads `config/hyde_maps.yaml` (`years` + `maps`) and writes `{layer}_{year}.tif` on the GAEZ 5′ grid (EPSG:4326, LZW tiled, NaN nodata, Viridis QML). Each requested year snaps to the nearest HYDE step (`365_day` days since 1 May year 1; 1337 → 1300 CE). Empty `maps` writes every file from `config/hyde.yaml`. Add more years to the list to write another set. Optional `steps.location_mean` uses the same EU5 mapping as PFY; default `statistic: sum` adds each overlapping HYDE cell once at full value (`overlap` would split shared cells). `per: none` keeps people totals. Also writes `gaez_cell_mapping.tif`. Optional `steps.location_argmax` paints each ownable location with the exclusive land class that has the most overlap-split hectares (default: cropland / pasture / rangeland / urban; not parent layers such as `grazing_land`). Paletted QML sits next to `dominant_land_locations_{year}.tif`.
- `yc` → GAEZ v5 `RES05-YCX` (attainable yield, current cropland, kg/ha)
- Canonical farmed-good yield uses `RES05-YXX` on low-input rainfed `LRLM`. `YCX`, current cropland, HYDE, historical access, and existing RGOs are diagnostic inputs only and cannot enter canonical jobs.
- Convert every component to the good's declared merchantable-output unit, divide by fixed/establishment, yield-dependent harvest/processing, irrigation, and terrain labor, then select the most efficient component/regime per cell.
- Costed `LILM` is available only where explicitly configured and requires `RES05-WDL` plus HydroSHEDS source-distance and elevation-lift rasters. Canonical jobs reject high-input regimes.
- Custom-provider `LILM` demand rasters are named `*.wdl_mm.tif` and require a formula-checked `.tif.json` sidecar from `materialize-custom-yields`; arbitrary or relabeled demand rasters are rejected.
- Terrain-slope, terrain-labor, freshwater-distance, and freshwater-lift GeoTIFFs require fail-closed `.tif.json` sidecars from `materialize-auxiliary-surfaces`; their exact units are `degree`, `person_days_per_ha`, `km`, and `m` respectively. The lift provenance must link the configured distance raster.
- A `--provider` filter is an explicitly incomplete pilot and must use `--pilot-normalizers`; its manifest is barred from the complete canonical export.
- EU5 locations use geodesic-area-weighted P75 over positive viable cells. Viable and suitable area shares remain separate; missing required data is an error, not zero.
- The authoritative score is `0..1`, using frozen log-space Q05/Q95 anchors. The signed `-0.3..0.3` value is a configurable preview only.
- Custom EcoCrop, MOD17, forest, spice, medicinal, silk, and similar components consume calibrated yield rasters under `data/input_data/custom_yields/{good}/{component}.{regime}.tif`; model cards visibly mark provisional priors and calibration gaps.
- Standard all-good exports build HYDE-1300-for-1337 and historical-availability diagnostics through `config/trade_goods/audits.yaml`. They are joined only after scoring and normalization, include explicit spatial/component missing flags, and are also written in a separate `audits/` namespace.
- Cropland shares → `LR-LCC` LC02/LC12 + `LR-IRR`
- Module VI harvested area → `RES06-HAR` (`WSR` rain-fed, `WSI` irrigated, `WST` total). Pixel values are **1000 ha** (GeoTIFF scale tag); PFY multiplies by that scale.
- PFY default is CADI mix plus empty-area fill: remaining legal mix is scaled over `reassign_area` harvested hectares (`none` / `renormalize`; area `caloric` / `all_but_fodder` / `all`). Cells with no legal mix use argmax of allowed crops. Set `aggregation: argmax` for calorie-optimal crop per cell. The `argmax_crop` map is always written.
- Default water/input layer in `config/pfy.yaml` is `LRLM` (string or list; each writes `{layer}_{water}.tif` in one folder)
- PFY applies 1337 availability masks from `config/availability` **before** mix/argmax (disallowed GAEZ yields become NaN). With `reassign: none` that harvested area is dropped; with `renormalize` it is filled from the remaining mix. `availability: null` in a job YAML disables this. Rebuild `regions.tif` with `build-availability-regions` (Natural Earth 50m countries on the 5′ grid).
- `compute-pfy` `steps.location_mean` first aggregates `pfy_cell` onto ownable EU5 locations (`statistic: overlap` splits each GAEZ cell by overlapping map pixels). `per: location_size` then divides those totals by the EU5 `location_size` attribute (density); omit or `per: none` to keep people/year totals. Land GAEZ cells that hit no ownable location are written to `unmapped_gaez_land.tif` / `.json`. Also writes `gaez_cell_mapping.tif` (RGB mosaic of GAEZ cells on the game map).
- `pfy-stats` prints min/max/mean/median/count/sum of that painted raster per `macro_region` (or `--by region` / `area` / `super_region` / `province`). `pfy-stats --sources` prints each group's share of PFY calories by crop group (CADI HAR group after 1337 availability and reassign; overlap-allocated like location totals). Needs `source_kcal_{water}.tif` from `compute-pfy`. `--min-share PCT` folds smaller global sources into `other`.
- QGIS: each GeoTIFF is written with a same-name `.qml` (Viridis for PFY, paletted crops for `argmax_crop`)
- QGIS EU5 overlay: `map-to-eu5` warps geographic rasters onto `locations.png` using the Constructor cylindrical calibration (lon linear in x, lat cubic in y). Open `data/output_data/eu5_map/eu5_map.qgs`. All layers share a local pixel CRS so they stack on the game map. Use `--scale 0.25` for a lighter QGIS project. Point `config/eu5_map.yaml` at the EU5 install if `locations.png` is not at the default Steam path.
- Location reference: `config/eu5_map.yaml` `labeling_baseline` defaults to the v1 parquet (`../ProsperOrPerishLabelingPipeline/base_data/locations_with_raw_material.parquet`). Legacy PFY `location_mean` still filters rows by `raw_material`; canonical farmed-good scoring deliberately uses every referenced location tag/color without reading that current-RGO field.
