from __future__ import annotations

from popsm.farmed_goods import load_climate, load_good_configs
from popsm.gaez import repo_root
from popsm.location_exports import FARMED_GOODS
from popsm.plant_registry import canonical_gaez_goods


def test_every_vanilla_farmed_good_has_a_schema_v2_config() -> None:
    configs = load_good_configs()
    assert tuple(config.eu5_good for config in configs) == FARMED_GOODS
    assert all(config.components for config in configs)


def test_gaez_components_are_registered_and_explicit_reuse_is_allowed() -> None:
    registry = canonical_gaez_goods()
    for config in load_good_configs():
        for code in config.gaez_crops:
            assert config.eu5_good in registry[code]

    # Coconut fruit and coir are distinct output forms of the same source crop.
    assert registry["CON"] == ("fruit", "fiber_crops")


def test_all_components_use_canonical_sources_and_management() -> None:
    for config in load_good_configs():
        for component in config.components:
            assert component.yield_provider != "gaez_ycx"
            assert set(component.regimes) <= {"LRLM", "LILM"}


def test_config_output_dir_matches_folder_layout() -> None:
    root = repo_root()
    for config in load_good_configs(root):
        expected = root / "data/output_data/trade_goods/crops" / config.eu5_good
        assert config.output_dir == expected
        assert config.path == (
            root / "config/trade_goods/crops" / f"{config.eu5_good}.yaml"
        )


def test_coffee_uses_yxx_low_input_and_explicit_labor() -> None:
    configs = {config.eu5_good: config for config in load_good_configs()}
    coffee = configs["coffee"]
    assert coffee.gaez_crops == ("COF",)
    assert len(coffee.components) == 1
    component = coffee.components[0]
    assert component.yield_provider == "gaez_yxx"
    assert component.regimes == ("LRLM",)
    assert component.labor.fixed_days_per_ha > 0
    assert component.labor.harvest_days_per_output_unit > 0


def test_climate_inherits_from_pfy_without_cropland_conditioning() -> None:
    climate = load_climate()
    assert climate.time_period == "HP0120"
    assert climate.climate_model == "AGERA5"
    assert climate.scenario == "HIST"


def test_cloves_has_complete_rainfed_aromatic_spice_components() -> None:
    cloves = {config.eu5_good: config for config in load_good_configs()}["cloves"]
    components = {component.id: component for component in cloves.components}
    assert set(components) == {
        "clove_bud_direct",
        "nutmeg_seed_proxy",
        "mace_aril_proxy",
        "true_cinnamon_bark_proxy",
        "star_anise_fruit_proxy",
        "vanilla_pod_proxy",
    }
    for component in components.values():
        assert component.yield_provider == "ecocrop"
        assert component.regimes == ("LRLM",)
        assert component.output_unit == "kg_dried_aromatic_spice"
        assert component.labor.fixed_days_per_ha > 0
        assert component.labor.harvest_days_per_output_unit > 0

    assert components["nutmeg_seed_proxy"].scientific_names == (
        "Myristica fragrans",
    )
    assert components["mace_aril_proxy"].scientific_names == (
        "Myristica fragrans",
    )


def test_lumber_and_silk_use_complete_physical_provider_chains() -> None:
    configs = {config.eu5_good: config for config in load_good_configs()}
    assert {item.id for item in configs["lumber"].components} == {
        "hardwood_timber", "softwood_timber", "fuelwood", "bamboo_cane"
    }
    for component in configs["lumber"].components:
        assert component.yield_provider == "mod17_npp"
        assert component.regimes == ("LRLM",)
        assert component.labor.terrain_labor_raster is not None

    silk = {item.id: item for item in configs["silk"].components}
    assert set(silk) == {"mulberry_silk", "tasar_silk", "eri_silk", "muga_silk"}
    assert silk["mulberry_silk"].regimes == ("LRLM", "LILM")
    assert silk["eri_silk"].regimes == ("LRLM", "LILM")
    assert silk["tasar_silk"].regimes == ("LRLM",)
    assert silk["muga_silk"].regimes == ("LRLM",)
    assert all(item.yield_provider == "ecocrop_sericulture" for item in silk.values())


def test_fiber_crops_use_complete_physical_provider_set() -> None:
    fibers = {
        item.id: item
        for item in {config.eu5_good: config for config in load_good_configs()}[
            "fiber_crops"
        ].components
    }
    assert set(fibers) == {
        "flax_fiber", "coir_fiber", "hemp_fiber", "jute_fiber",
        "ramie_fiber", "kenaf_fiber", "abaca_fiber", "agave_fiber",
        "esparto_fiber", "nettle_fiber", "papyrus_fiber",
        "new_zealand_flax_fiber", "kapok_fiber",
    }
    assert fibers["flax_fiber"].yield_provider == "gaez_yxx"
    assert fibers["coir_fiber"].yield_provider == "gaez_yxx"
    assert fibers["jute_fiber"].provider_for("LILM") == "ecocrop_irrigated"
    assert fibers["jute_fiber"].labor.irrigation_days_per_ha == 0
    assert all(item.labor.fixed_days_per_ha > 0 for item in fibers.values())
    assert all(item.labor.harvest_days_per_output_unit > 0 for item in fibers.values())


def test_dyes_use_complete_plant_dyestuff_provider_set() -> None:
    dyes = {
        item.id: item
        for item in {config.eu5_good: config for config in load_good_configs()}[
            "dyes"
        ].components
    }
    assert set(dyes) == {
        "indigo_dye", "woad_dye", "madder_dye", "brazilwood_dye",
        "logwood_dye", "annatto_dye", "weld_dye", "safflower_dye",
        "turmeric_dye",
    }
    assert all(item.yield_provider == "ecocrop" for item in dyes.values())
    assert all(item.regimes == ("LRLM",) for item in dyes.values())
    assert all(
        item.output_unit == "kg_standard_dyestuff_equivalent"
        for item in dyes.values()
    )
    assert all(item.labor.fixed_days_per_ha > 0 for item in dyes.values())
    assert all(
        item.labor.harvest_days_per_output_unit > 0 for item in dyes.values()
    )


def test_incense_uses_complete_aromatic_resin_provider_set() -> None:
    incense = {
        item.id: item
        for item in {config.eu5_good: config for config in load_good_configs()}[
            "incense"
        ].components
    }
    assert set(incense) == {
        "frankincense_direct", "myrrh_resin_proxy",
        "agarwood_resinous_wood_proxy", "sandalwood_heartwood_proxy",
        "benzoin_resin_proxy", "storax_balsam_proxy",
        "mastic_resin_proxy", "copal_resin_proxy",
        "dragons_blood_resin_proxy",
    }
    assert all(item.yield_provider == "ecocrop" for item in incense.values())
    assert all(item.regimes == ("LRLM",) for item in incense.values())
    assert all(
        item.output_unit == "kg_aromatic_resin_equivalent"
        for item in incense.values()
    )
    assert all(item.labor.fixed_days_per_ha > 0 for item in incense.values())
    assert all(
        item.labor.harvest_days_per_output_unit > 0
        for item in incense.values()
    )


def test_medicaments_use_complete_processed_medicinal_provider_set() -> None:
    medicaments = {
        item.id: item
        for item in {config.eu5_good: config for config in load_good_configs()}[
            "medicaments"
        ].components
    }
    assert set(medicaments) == {
        "castor_medicinal_product", "cinchona_bark_direct",
        "opium_poppy_direct", "coca_leaf_direct", "ginseng_root_proxy",
        "rhubarb_root_proxy", "senna_leaf_proxy", "aloe_resin_proxy",
        "camphor_wood_proxy", "liquorice_root_proxy",
        "betel_leaf_proxy", "kola_nut_proxy",
    }
    assert medicaments["castor_medicinal_product"].yield_provider == "gaez_yxx"
    assert medicaments["castor_medicinal_product"].gaez_crop == "CST"
    for component_id in {
        "opium_poppy_direct", "senna_leaf_proxy",
        "liquorice_root_proxy", "betel_leaf_proxy",
    }:
        component = medicaments[component_id]
        assert component.regimes == ("LRLM", "LILM")
        assert component.provider_for("LILM") == "ecocrop_irrigated"
        assert component.labor.irrigation_days_per_ha == 0
    assert all(
        item.output_unit == "kg_standard_medicinal_product"
        for item in medicaments.values()
    )
    assert all(item.labor.fixed_days_per_ha > 0 for item in medicaments.values())
    assert all(
        item.labor.harvest_days_per_output_unit > 0
        for item in medicaments.values()
    )
