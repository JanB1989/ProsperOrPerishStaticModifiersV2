# ProsperOrPerishStaticModifiersV2

The farmed-good pipeline produces normalized `0..1` physical
labor-output-efficiency scores for all 25 EU5 farmed goods. Its metric,
materialization contracts, audit separation, outputs, and calibration workflow
are documented in
[`research/farmed_goods/location_efficiency_pipeline.md`](research/farmed_goods/location_efficiency_pipeline.md).

Provider-filtered runs such as `--provider gaez_yxx` are explicit incomplete
pilots: they require `--pilot-normalizers`, record their scope in the surface
manifest, and are rejected by the complete canonical export.
