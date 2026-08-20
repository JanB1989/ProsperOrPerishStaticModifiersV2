# Farmed-good location efficiency pipeline

The canonical artifact is one stable `0..1` score for each ownable EU5
location and each of the 25 farmed goods. It answers a conditional physical
question: if producers deliberately choose the best declared component and
low-technology management branch here, how much merchantable output can one
worker-day produce?

For each component/regime/cell, the pipeline converts attainable yield to the
good's common output unit and calculates:

```text
efficiency = merchantable_yield /
             (fixed_labor
              + harvest_labor_per_output_unit * merchantable_yield
              + irrigation_labor
              + terrain_or_extraction_labor)
```

Direct crops use GAEZ `RES05-YXX` under `LRLM`, plus only explicitly declared
and costed `LILM` branches. Custom crops must be materialized from the reviewed
EcoCrop/trial, MOD17, or sericulture models and carry a validated provenance
sidecar. `YCX`, high-input regimes, present production, current cropland,
prices, native-range masks, current RGOs, HYDE, and historical access cannot
enter the canonical numerator, denominator, or component selection.

The best component/regime is selected per source cell after common-unit
conversion. A cached sparse overlap index then aggregates each location using
the geodesic-area-weighted P75 of positive viable cells. Zero means observed
but unsuitable; missing required data remains missing and fails acceptance.
Viable and suitable area fractions are exported separately and never multiply
the conditional efficiency.

Positive location efficiencies are normalized independently by good using
accepted, committed log-space Q05/Q95 anchors:

```text
score = clip((log1p(efficiency) - log_q05) /
             (log_q95 - log_q05), 0, 1)
```

Only a complete 25-good run may recalibrate anchors. The new anchor set is
validated against every per-good artifact and the combined export before it is
published atomically. The signed `-0.3..0.3` modifier is a configurable preview;
the `0..1` score is authoritative.

Standard exports include per-good physical and location rasters, QML, per-good
tables and manifests, a 25-column wide table, a long diagnostic table, and a
combined reproducibility manifest. HYDE 1300 (the slice used for the requested
1337 audit) and researched 1337 availability are built in a separate audit
namespace and joined only after normalization. Partial component history is
reported with explicit coverage and missing flags instead of being treated as
absence.

The component registry, GAEZ dispositions, V1 taxon snapshot, source catalog,
normalizer anchors, and one model card per good are tracked in the repository.
Bulk rasters remain ignored. Numeric labor/conversion priors and empty
validation regions remain visibly provisional until reviewed trials and
operation-level enterprise budgets are supplied; the code deliberately refuses
to fill those gaps with occurrence or modern-production data.

## Execution order

```bash
uv run setup-gaez --only yxx
uv run setup-gaez --only wdl
uv run setup-gaez --only sxx
uv run setup-gaez --only sx3
uv run materialize-custom-yields --config config/custom_yields.yaml
uv run materialize-auxiliary-surfaces
uv run compute-hyde --year 1337 --map cropland
uv run compute-trade-good all --calibrate-normalizers
uv run compute-trade-good all
uv run export-location-efficiency
```

The first accepted calibration remains intentionally blocked while required
evidence-backed materialization jobs are absent. `compute-trade-good all
--dry-run` is the canonical inventory of missing physical inputs.
