# HYDE and historical-availability audit layers

Canonical farmed-good scores answer a physical output-per-worker-day question.
HYDE cropland and 1337 crop access do not enter yields, labor, component
selection, location aggregation, normalization, or modifiers. They are joined
to the long diagnostic table only after normalization.

The tracked specification is `config/trade_goods/audits.yaml`. The standard
builder uses the same sparse, geodesic EU5-location/source-cell overlap index as
the canonical location aggregation, so it does not expand a full 16,384 x
8,192 game-map array.

## HYDE field

The configured 1337 slice must carry provenance tags proving that it is the
1300 CE HYDE time step requested for 1337 and that its unit is square kilometres
per grid cell. Each cell is converted to a physical cropland fraction:

`HYDE cropland km² / geodesic source-cell km²`

The location value is the overlap-area-weighted mean over observed land. The
separate observed fraction prevents coastal or missing coverage from being
mistaken for zero cropland. Values outside physical 0..1 bounds fail validation.

## Historical field

For each EU5 good, the builder reads its schema-v2 components. A component is
mapped only when its `gaez_crop` has a researched entry in
`config/availability/crops.yaml`. The cell is historically available when at
least one mapped component allows the cell's exclusive 1337 region. The
location value is available overlap area divided by observed regional overlap
area.

Many custom EcoCrop, forest, spice, medicinal, and sericulture components do
not yet have a component-level 1337 availability record. They are not silently
treated as historically absent. Every row includes mapped/total component
counts, a component-coverage fraction, a status, and a missing flag. Thus a
partial value remains usable as an audit while its limits are machine-readable.

## Complete artifacts

`build_farmed_good_audit_layers` returns exactly one null-free row for every
ownable `location_tag` and each of the 25 farmed goods. `write_audit_layers`
writes CSV, Parquet, and a deterministic manifest containing source/config,
overlap-index, location-reference, logical-table, and artifact hashes.
`load_audit_layers` validates those hashes and the complete key domain before a
precomputed audit can enter the combined diagnostic export.

The default source policy is fail-closed. A deliberately incomplete diagnostic
run may use `missing_policy: flags`; it still emits the full key domain with
zeros, zero observed coverage, and explicit `missing_source` states rather than
nulls.
