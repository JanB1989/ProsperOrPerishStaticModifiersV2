# Physical auxiliary-surface materialization

Terrain/extraction labor and water access enter the canonical worker-day
denominator. They are therefore physical model inputs, not convenient map
overlays. Each accepted GeoTIFF must have a deterministic adjacent
`.tif.json` sidecar produced or registered by
`materialize-auxiliary-surfaces`.

The ingestion boundary verifies the output hash and grid description, every
source file or directory-tree hash, exact source roles and units, the fixed
formula, evidence IDs, validation record, and a fingerprint over the complete
sidecar. Missing, modified, relabelled, or semantically incompatible inputs
stop the canonical run.

## Fixed surface contracts

`terrain_slope` converts the official GAEZ v5 `SLOPE-MED` map, derived from
AW3D30, from 30 arc-second ordinal percent-slope classes to the canonical
5 arc-minute grid. The modal source class in each target cell is converted by
an explicit tracked representative-percent table and then:

```text
slope_degrees = atan(representative_slope_percent / 100) * 180 / pi
```

The nine closed classes use their midpoints. The open-ended `>45%` class uses
the conservative 45% lower bound, which remains visible in config and
provenance rather than being silently extrapolated.

`terrain_labor` has output unit `person_days_per_ha` and is built as:

```text
T_spatial = max(slope_degrees - free_slope_degrees, 0)
            * person_days_per_ha_per_degree
            + extraction_distance_km
            * person_days_per_ha_per_extraction_km
```

The required source role is `terrain_slope_degrees` with unit `degree`.
`manual_extraction_distance_km` with unit `km` is optional. This raster is the
spatial surcharge; the component's scalar establishment/maintenance and
baseline terrain labor remain separately visible in its model card.

`freshwater_distance` has output unit `km` and fixed semantic:

```text
D_km = minimum geodesic surface distance from the cell centre to the union
       of HydroRIVERS and HydroLAKES freshwater geometry
```

It requires one `hydrorivers_vector` and one `hydrolakes_vector` source, both
declared with unit `vector_geometry`. Because vector reading, freshwater
filtering, antimeridian handling, and nearest-feature engines differ between
GIS environments, V2 registers an externally reviewed raster instead of
silently guessing those choices. The job parameters must record the engine,
version, earth model, freshwater filters, and grid construction.

The tracked `materialize-hydro-access` command is the reviewed implementation
used by this repository. It streams HydroRIVERS/HydroLAKES into a one
arc-minute all-touched working grid, selects candidates on a unit sphere, and
calculates final cell-centre distances on the WGS84 ellipsoid. The working
grid and exact algorithm version are recorded when the resulting rasters are
registered; the one-working-cell geometric approximation is explicit in the
validation record.

For the tracked global v1 sources, materialize and then register the pair:

```bash
uv run materialize-hydro-access \
  --rivers data/input_data/hydrosheds/hydrorivers/HydroRIVERS_v10_shp/HydroRIVERS_v10.shp \
  --lakes data/input_data/hydrosheds/hydrolakes/HydroLAKES_polys_v10_shp/HydroLAKES_polys_v10.shp \
  --dem data/input_data/hydrosheds/dem/hyd_glo_dem_30s.tif \
  --reference data/input_data/gaez/DATA/GAEZ-V5/MAPSET/RES05-YXX/GAEZ-V5.RES05-YXX.HP0120.AGERA5.HIST.COT.LRLM.tif \
  --distance-output data/input_data/hydrosheds/freshwater_distance_km.tif \
  --lift-output data/input_data/hydrosheds/freshwater_lift_m.tif \
  --working-mask-cache data/input_data/hydrosheds/freshwater_working_mask_1m.npy
uv run materialize-auxiliary-surfaces
```

`freshwater_lift` has output unit `m` and fixed semantic:

```text
L_m = max(cell_elevation_m
          - elevation_of_nearest_freshwater_source_selected_by_D_km, 0)
```

It requires `hydrosheds_dem` (`m`), the same HydroRIVERS/HydroLAKES sources,
the registered `freshwater_distance_raster` (`km`), and that raster's
`freshwater_distance_provenance` (`manifest`). Validation recursively checks
the distance sidecar, and farmed-good ingestion requires the lift raster to
link the exact configured distance raster.

## Job interface

Jobs live in `config/auxiliary_surfaces.yaml` and use this shape:

```yaml
- id: wine-grape-terrain
  kind: terrain_labor
  output: data/input_data/terrain_labor/wine/grape_wine.person_days_per_ha.tif
  sources:
    - role: terrain_slope_degrees
      path: data/input_data/terrain/slope_degrees.tif
      unit: degree
      evidence_ids: [reviewed-slope-source]
  parameters:
    free_slope_degrees: 3
    person_days_per_ha_per_degree: 0.5
    person_days_per_ha_per_extraction_km: 0
  evidence_ids: [reviewed-operation-budget]
  validation:
    status: pending
    regions: []
    evidence_ids: [reviewed-validation-protocol]
    notes: Replace pending with reviewed holdouts before accepting calibration.
```

Hydro jobs have the same outer structure, use `kind:
freshwater_distance`/`freshwater_lift`, list the exact source roles above, and
point `output` at an already materialized reviewed float32 GeoTIFF. Run:

```bash
uv run materialize-auxiliary-surfaces --dry-run
uv run materialize-auxiliary-surfaces
uv run materialize-auxiliary-surfaces --only terrain_labor
```

## Forbidden canonical sources

Source roles are a strict allow-list. The validator also rejects source paths
that identify occurrence density, native range, HYDE, historical availability
or access, present production, prices, current RGO/raw-material placement,
GAEZ `RES05-YCX`, current cropland, or cropland masks. Those layers remain
separately namespaced audits and cannot train, mask, multiply, or otherwise
alter terrain labor, source distance, or lift.
