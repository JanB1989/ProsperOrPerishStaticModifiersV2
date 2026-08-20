# Custom yield materialization

Canonical custom yield rasters are not arbitrary TIFF inputs. Run
`materialize-custom-yields` to create a raster and its deterministic
`.tif.json` provenance sidecar. The farmed-good pipeline validates that
sidecar before using the yield.

The sidecar records the exact model formula and version, output unit and hash,
every file source's semantic role and hash, explicit parameters and evidence
IDs, calibration and validation status, and a fingerprint over the manifest.
There are no timestamp fields, so the same model inputs produce the same
sidecar bytes.

The materializer rejects occurrence or presence-density data, current or
modern production, GAEZ YCX/current-cropland inputs, HYDE, historical-access
layers, current RGO placement, prices, and native-range masks. These may be
used later as audit layers but cannot train, mask, or scale canonical yields.

## EcoCrop response

The required inputs are aligned 2001–2020 AgERA5 temperature and precipitation
climatologies, a normalized HWSD or GAEZ soil-response raster, an explicit
EcoCrop parameter JSON file, and an explicit low-input trial JSON file. The
cell response is the minimum of the temperature trapezoid, precipitation
trapezoid, and soil response:

```text
R = min(trapezoid(T), trapezoid(P), soil_response)
```

The yield ceiling is calibrated only from the declared low-input trials:

```text
Ymax = quantile(trial_yield / R_at_trial, declared_quantile)
Ycell = Rcell * Ymax
```

An EcoCrop parameter file has this structure; every numeric value must come
from reviewed evidence:

```json
{
  "schema_version": 1,
  "temperature_c": {
    "minimum": "REQUIRED_NUMBER",
    "lower_optimum": "REQUIRED_NUMBER",
    "upper_optimum": "REQUIRED_NUMBER",
    "maximum": "REQUIRED_NUMBER"
  },
  "annual_precipitation_mm": {
    "minimum": "REQUIRED_NUMBER",
    "lower_optimum": "REQUIRED_NUMBER",
    "upper_optimum": "REQUIRED_NUMBER",
    "maximum": "REQUIRED_NUMBER"
  },
  "calibration_quantile": "REQUIRED_NUMBER_0_TO_1",
  "evidence_ids": ["REQUIRED_EVIDENCE_ID"]
}
```

The trial file must declare `management: low_input`, the exact output unit,
and one or more trials. Every trial includes `trial_id`, `yield_per_ha`,
`mean_temperature_c`, `annual_precipitation_mm`, `soil_response`,
`evidence_id`, and `validation_region`. A trial outside the declared
physiological response is an error.

## MOD17 forest increment

The MOD17 provider calculates the declared upper quantile across aligned
annual NPP rasters, requires a declared minimum number of valid years, and
then applies only explicit conversion factors:

```text
Y = NPPq
    * input_to_kg_carbon_per_m2_year
    * 10000 m2/ha
    * carbon_to_dry_biomass_ratio
    * stem_allocation_fraction
    * merchantable_fraction
    / kg_dry_biomass_per_output_unit
```

An optional normalized FAO forest-zone response may multiply the result. The
conversion parameter JSON must supply `input_unit`, `output_unit`,
`climatology_quantile` (at least 0.5), `minimum_years`, every factor named in
the formula, and `evidence_ids`. The code has no empirical defaults.

## Sericulture chain

The sericulture provider accepts only a host-leaf raster that already has a
valid EcoCrop sidecar. Its explicit parameter file converts leaf yield through
the cocoon and processing chain:

```text
Yraw_silk = Yleaf
    / leaf_kg_per_cocoon_kg
    / cocoon_kg_per_raw_silk_kg
    * rearing_survival_fraction
    * processing_recovery_fraction
```

The parameter JSON supplies `input_unit`, `output_unit`, all four factors, and
`evidence_ids`; again there are no defaults.

## Custom irrigation-demand contract

A custom-provider LILM branch cannot use an arbitrary sibling
`.wdl_mm.tif`. Its irrigation raster must be produced by
`materialize_irrigation_demand` and accepted by
`validate_materialized_irrigation_demand`. The filename ends in
`.wdl_mm.tif`; its sidecar uses the exact output semantic
`irrigation_water_delivery_requirement` and unit
`mm_per_growing_period`.

The only canonical provider is `custom_crop_water_balance`, with this frozen
formula:

```text
WDL_mm_per_growing_period = max(
    crop_water_requirement_mm_per_growing_period
    - effective_precipitation_mm_per_growing_period,
    0
)
```

The inputs are exactly aligned growing-period rasters. One represents the
reviewed crop water requirement; the other represents 2001–2020 AgERA5
effective precipitation. Each source has a SHA-256 hash, an exact semantic
role and unit, and one or more evidence IDs. The sidecar also hashes the output
and its own canonical JSON body. No occurrence, current-production,
current-cropland/YCX, HYDE/history, RGO, native-range, price, or other audit
layer may be a source.

Canonical validation uses `verify_sources=True` (the default). It reopens the
hashed inputs, verifies their alignment and nonnegative values, conserves
their joint missing-data mask, and recomputes every output cell from the
frozen formula. Recomputing only a forged sidecar fingerprint is therefore
insufficient. Required evidence IDs can be pinned at ingestion:

```python
from popsm.custom_yields import validate_materialized_irrigation_demand

manifest = validate_materialized_irrigation_demand(
    component_wdl_path,
    required_evidence_ids=("reviewed_crop_water_requirement",),
)
```

## Job configuration

`config/custom_yields.yaml` contains explicit yield `jobs`. Each job has `id`, one of
the providers `ecocrop`, `mod17_npp`, or `ecocrop_sericulture`, an `output`, an
`output_unit`, provider-specific `sources`, and a validation mapping with
`status`, `regions`, `evidence_ids`, and optional `notes`. Paths are resolved
relative to the job configuration file.

Custom water balances are declared separately under `irrigation_jobs`. The
unit and semantic are deliberately repeated in configuration and checked
exactly:

```yaml
irrigation_jobs:
  - id: example_crop_lilm_water
    provider: custom_crop_water_balance
    output: ../data/custom/example_crop.wdl_mm.tif
    output_unit: mm_per_growing_period
    output_semantic: irrigation_water_delivery_requirement
    sources:
      crop_water_requirement:
        path: ../data/physical/example_crop_requirement_mm.tif
        evidence_ids: [reviewed_crop_water_requirement]
      effective_precipitation:
        path: ../data/climate/agera5_effective_precipitation_mm.tif
        evidence_ids: [agera5_2001_2020, effective_precipitation_method]
    validation:
      status: partial
      regions: [declared_holdout_region]
      evidence_ids: [water_balance_validation]
      notes: Replace this illustrative job with reviewed paths and IDs.
```

```bash
uv run materialize-custom-yields --config config/custom_yields.yaml --dry-run
uv run materialize-custom-yields --config config/custom_yields.yaml
uv run materialize-custom-yields --config config/custom_yields.yaml --validate-only
```

Empty yield and irrigation job lists are intentional until evidence-backed
values are entered. Sparse evidence must remain visible through the sidecar's
validation status; it must never trigger a modern-production or
occurrence-density fallback.
