# Farmed-good model cards

The 25 files in `model_cards/` are the research and uncertainty record for the
canonical farmed-good efficiency configs. Taxonomy and commodity boundaries
were distilled from the checked V1 mapping files; V2 has no runtime dependency
on that sibling repository.

The canonical question is conditional: if producers deliberately choose a
component and management regime at a location, what merchantable output can
they obtain per worker-day? Historical availability, HYDE land use, existing
RGOs, prices, occurrence density, and viable-area share are not inputs to that
score. They are validation or separately exported diagnostics.

Each card intentionally labels the initial labor and output-conversion numbers
as `provisional` model priors. V1 evidence supports plant identity, commodity
scope, historical context, or ecological validation; it is not silently reused
as labor evidence. A later calibration must add field-trial or enterprise-budget
sources and sensitivity results before changing that status.

Shared method and raster sources are declared in `config/data_sources.yaml`.
Normalizer anchors remain null in `config/normalization_anchors.yaml` until an
explicit full-data calibration run records accepted log-Q05/log-Q95 values and
the source/config hashes used to produce them.
