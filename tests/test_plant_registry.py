from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from popsm.gaez import GaezConfig, repo_root
from popsm.plant_registry import (
    CANONICAL_REGIMES,
    canonical_gaez_goods,
    load_data_sources,
    load_normalization_anchors,
    load_plant_registry,
)
from popsm.trade_goods import VANILLA_CROP_GOODS


EXCLUDED_FROM_CANONICAL = {
    "TRI",
    "MZS",
    "ALF",
    "NAP",
    "RCG",
    "PST",
    "BCH",
    "BSG",
    "SWG",
    "MIS",
    "JTR",
    "EC2",
    "EC3",
    "ECN",
    "SOL",
    "RSD",
    "SFL",
    "SES",
    "OLP",
    "CAM",
    "CRT",
    "MCA",
    "CAB",
    "CAR",
    "ONI",
    "OKRA",
    "TOM",
    "RUB",
}


def _crop_documents() -> dict[str, dict]:
    root = repo_root()
    folder = root / "config/trade_goods/crops"
    return {
        path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))
        for path in sorted(folder.glob("*.yaml"))
    }


def _evidence_catalog() -> dict[str, dict]:
    path = repo_root() / "research/farmed_goods/evidence_catalog.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert document["schema_version"] == 1
    return document["evidence"]


def _custom_taxon_registry() -> dict:
    path = repo_root() / "config/custom_taxon_registry.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _effective_v1_disposition(registry: dict, mapping: dict, taxon: dict) -> str:
    disposition = mapping["disposition"]
    for override in registry.get("v2_disposition_overrides", []):
        if override["mapping_id"] != mapping["id"]:
            continue
        name = override.get("canonical_name")
        if name is None or name == taxon["canonical_name"]:
            disposition = override["disposition"]
    return disposition


def test_registry_exactly_covers_all_77_gaez_codes() -> None:
    entries = load_plant_registry()
    assert len(entries) == 77
    assert len({entry.code for entry in entries}) == 77
    assert {entry.disposition for entry in entries} == {
        "included",
        "proxy",
        "diagnostic",
        "excluded",
    }


def test_required_exclusions_never_enter_canonical_goods() -> None:
    entries = {entry.code: entry for entry in load_plant_registry()}
    assert EXCLUDED_FROM_CANONICAL <= entries.keys()
    for code in EXCLUDED_FROM_CANONICAL:
        assert not entries[code].canonical
        assert not entries[code].canonical_goods


def test_shared_gaez_crop_requires_explicit_output_forms() -> None:
    entries = {entry.code: entry for entry in load_plant_registry()}
    coconut = entries["CON"]
    assert coconut.canonical_goods == ("fruit", "fiber_crops")
    assert coconut.output_forms == ("edible_coconut_fruit", "coir_fiber")


def test_all_25_goods_have_explicit_canonical_components() -> None:
    documents = _crop_documents()
    assert tuple(documents) == VANILLA_CROP_GOODS
    for good, document in documents.items():
        assert document["schema_version"] == 2
        assert document["eu5_good"] == good
        assert document["metric"] == "labor_output_efficiency"
        assert document["aggregation"] == "maximum_component_efficiency"
        assert document["location_statistic"] == "geodesic_area_weighted_p75_positive"
        assert "gaez_crops" not in document
        assert document["components"], f"{good} has no components"
        assert document["normalization"]["anchors"] == "config/normalization_anchors.yaml"
        assert document["normalization"]["anchor_fields"] == [
            "log_q05",
            "log_q95",
        ]
        assert {"gaez_sxx", "gaez_sx3"} <= set(document["diagnostics"])
        assert any("hyde" in diagnostic for diagnostic in document["diagnostics"])
        assert any("historical" in diagnostic for diagnostic in document["diagnostics"])


def test_component_contract_is_explicit_and_low_technology_only() -> None:
    registry = canonical_gaez_goods()
    for good, document in _crop_documents().items():
        component_ids: set[str] = set()
        for component in document["components"]:
            component_id = component["id"]
            assert component_id not in component_ids
            component_ids.add(component_id)
            assert component["scientific_names"]
            assert component["output_form"]
            assert component["output_unit"] == document["output_unit"]
            assert component["yield_provider"] != "gaez_ycx"
            for regime, provider in component.get(
                "regime_yield_providers", {}
            ).items():
                assert regime in component["regimes"]
                assert provider in {"gaez_yxx", "ecocrop", "ecocrop_irrigated", "mod17_npp", "ecocrop_sericulture"}
            assert set(component["regimes"]) <= CANONICAL_REGIMES
            assert component["regimes"]
            assert isinstance(component["output_conversion"], (int, float))
            assert component["output_conversion"] > 0
            assert component["calibration_status"] == "provisional_prior"
            assert component["evidence_role"]
            labor = component["labor"]
            for key, value in labor.items():
                if key == "terrain_labor_raster":
                    assert isinstance(value, str) and value.endswith(".tif")
                elif key == "terrain_labor_raster_unit":
                    assert value == "person_days_per_ha"
                else:
                    assert isinstance(value, (int, float))
                    assert value >= 0
            assert ("terrain_labor_raster" in labor) == (
                "terrain_labor_raster_unit" in labor
            )
            code = component.get("gaez_crop")
            if code:
                assert good in registry[code]


def test_model_cards_mirror_every_component() -> None:
    root = repo_root()
    catalog = _evidence_catalog()
    for good, document in _crop_documents().items():
        path = root / f"research/farmed_goods/model_cards/{good}.yaml"
        card = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert card["good"] == good
        assert card["model_card_contract_version"] == 2
        assert card["evidence_catalog"] == "research/farmed_goods/evidence_catalog.yaml"
        assert card["calibration_status"] == "provisional"
        assert card["historical_access_role"] == "audit_only"
        assert card["normalization"]["anchor_fields"] == ["log_q05", "log_q95"]
        assert [item["id"] for item in card["component_cards"]] == [
            item["id"] for item in document["components"]
        ]
        assert "not attributed" in card["coefficient_provenance"]
        config_components = {item["id"]: item for item in document["components"]}
        for component in card["component_cards"]:
            source = config_components[component["id"]]
            assert component["scientific_names"] == source["scientific_names"]
            assert component["output_form"] == source["output_form"]
            assert component["output_unit"] == source["output_unit"]
            assert component["yield_provider"] == source["yield_provider"]
            assert component.get("regime_yield_providers") == source.get(
                "regime_yield_providers"
            )
            assert [branch["regime"] for branch in component["management_branches"]] == source["regimes"]
            for branch in component["management_branches"]:
                assert branch["status"] == "provisional"
                assert branch["dynamic_irrigation_labor"] == (branch["regime"] == "LILM")
                assert branch.get("yield_provider", source["yield_provider"]) == source.get(
                    "regime_yield_providers", {}
                ).get(branch["regime"], source["yield_provider"])
            assert component["labor_coefficients"] == source["labor"]
            assert component["labor_evidence_status"] == "provisional_prior_not_empirically_calibrated"
            assert component["conversion_factors"]["yield_to_declared_output"] == source["output_conversion"]
            assert component["conversion_factors"]["note"] == source["output_conversion_note"]
            assert component["conversion_factors"]["status"] == "provisional_prior_not_empirically_calibrated"
            assert component["uncertainty"]
            assert isinstance(component["validation_regions"], list)
            if not component["validation_regions"]:
                assert "provisional" in component["validation_status"]
                assert component["validation_note"]
            assert component["exclusion_notes"]
            assert component["evidence_citations"]
            citation_ids = {item["id"] for item in component["evidence_citations"]}
            assert set(source["evidence_ids"]) <= citation_ids
            for citation in component["evidence_citations"]:
                assert citation["id"] in catalog
                assert citation["citation"] == catalog[citation["id"]]["citation"]
            unresolved = component["unresolved_evidence_ids"]
            if unresolved:
                assert component["evidence_resolution"] == "unresolved"
                assert component["evidence_resolution_reason"]
            else:
                assert component["evidence_resolution"] in {
                    "resolved",
                    "provider_method_only",
                }


def test_every_config_evidence_id_resolves_to_the_tracked_catalog() -> None:
    catalog = _evidence_catalog()
    for document in _crop_documents().values():
        for component in document["components"]:
            for evidence_id in component["evidence_ids"]:
                assert evidence_id in catalog, (
                    f"{document['eu5_good']}/{component['id']} has unresolved "
                    f"evidence id {evidence_id}"
                )


def test_normalizers_are_explicitly_uncalibrated() -> None:
    anchors = load_normalization_anchors()
    assert tuple(sorted(anchors)) == tuple(VANILLA_CROP_GOODS)
    for anchor in anchors.values():
        assert anchor.status == "uncalibrated"
        assert anchor.log_q05 is None
        assert anchor.log_q95 is None
        assert not anchor.calibrated


def test_source_manifest_and_gaez_selectors_cover_declared_inputs() -> None:
    root = repo_root()
    sources = load_data_sources(root)
    required_sources = {
        "gaez_yxx",
        "gaez_wdl",
        "gaez_sxx",
        "gaez_sx3",
        "agera5",
        "gaez_hwsd",
        "fao_ecocrop",
        "hydrorivers",
        "hydrolakes",
        "nasa_mod17",
        "hyde_3_5",
    }
    assert required_sources <= sources.keys()
    gaez = GaezConfig.load(root / "config/gaez.yaml", root)
    assert {"yxx", "wdl", "sxx", "sx3"} <= {dataset.id for dataset in gaez.datasets}
    for dataset_id in ("yxx", "wdl", "sxx", "sx3"):
        selected = gaez.selected(dataset_id)
        assert len(selected) == 1
        assert selected[0].id == dataset_id


def test_mandatory_taxa_and_management_branches_are_present() -> None:
    documents = _crop_documents()
    fiber = {item["id"]: item for item in documents["fiber_crops"]["components"]}
    assert fiber["kapok_fiber"]["scientific_names"] == ["Ceiba pentandra"]
    assert fiber["jute_fiber"]["regimes"] == ["LRLM", "LILM"]
    assert fiber["jute_fiber"]["regime_yield_providers"]["LILM"] == "ecocrop_irrigated"
    assert fiber["jute_fiber"]["labor"]["irrigation_days_per_ha"] == 0

    legumes = {item["id"]: item for item in documents["legumes"]["components"]}
    assert "Lathyrus sativus" in legumes["pea_family_proxy"]["scientific_names"]

    cloves = {item["id"]: item for item in documents["cloves"]["components"]}
    assert set(cloves["true_cinnamon_bark_proxy"]["scientific_names"]) >= {
        "Cinnamomum verum",
        "Cinnamomum cassia",
        "Cinnamomum aromaticum",
        "Cinnamomum burmannii",
        "Cinnamomum loureiroi",
    }

    silk = {item["id"]: item for item in documents["silk"]["components"]}
    assert "Bombyx mori" in silk["mulberry_silk"]["scientific_names"]
    assert "Antheraea mylitta" in silk["tasar_silk"]["scientific_names"]
    assert {"Samia ricini", "Samia cynthia ricini"} <= set(
        silk["eri_silk"]["scientific_names"]
    )
    assert "Antheraea assamensis" in silk["muga_silk"]["scientific_names"]

    wine = documents["wine"]["components"]
    assert [item["id"] for item in wine] == ["grape_wine"]
    assert wine[0]["scientific_names"] == ["Vitis vinifera"]


def test_non_grape_fruit_wine_is_preserved_but_excluded_by_v2_override() -> None:
    registry = _custom_taxon_registry()
    mapping = next(
        item
        for item in registry["v1_mappings"]
        if item["id"] == "v1:wine:non_grape_fruit_wine"
    )
    assert mapping["disposition"] == "proxy"
    assert {
        _effective_v1_disposition(registry, mapping, taxon)
        for taxon in mapping["taxa"]
    } == {"excluded"}


def test_v1_taxon_snapshot_is_locked_and_self_contained() -> None:
    registry = _custom_taxon_registry()
    snapshot = registry["source_snapshot"]
    mappings = registry["v1_mappings"]
    assert registry["schema_version"] == 1
    assert snapshot["runtime_dependency"] == "none"
    assert snapshot["commit"] == "8b47b3a715751c69420d4e6b4092ee45d13ea44a"
    assert len(snapshot["files"]) == 25
    assert registry["summary"] == {
        "goods": 25,
        "v1_mappings": 145,
        "v1_taxon_occurrences": 192,
        "v1_plant_taxon_occurrences": 179,
        "v2_additions": 14,
    }
    manifest_payload = json.dumps(
        snapshot["files"], sort_keys=True, separators=(",", ":")
    ).encode()
    assert hashlib.sha256(manifest_payload).hexdigest() == (
        "fcfd601f646982d4bd83a0cf153c56bef7969277a231e2a65c5f6a043743e9b6"
    )
    mapping_payload = json.dumps(mappings, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(mapping_payload).hexdigest() == snapshot["mapping_payload_sha256"]
    assert snapshot["mapping_payload_sha256"] == (
        "34a3cdbfc5457e4c08070e6e6d4f6bc2b192731a8198720d43c9e49bf1c589aa"
    )


def test_v1_taxa_have_dispositions_and_canonical_taxa_resolve_in_v2() -> None:
    registry = _custom_taxon_registry()
    documents = _crop_documents()
    configured_names = {
        good: {
            name
            for component in document["components"]
            for name in component["scientific_names"]
        }
        for good, document in documents.items()
    }
    allowed = set(registry["allowed_dispositions"])
    assert allowed == {"included", "proxy", "diagnostic", "excluded"}
    assert len({item["id"] for item in registry["v1_mappings"]}) == 145
    for mapping in registry["v1_mappings"]:
        assert mapping["disposition"] in allowed
        assert mapping["rationale"]
        assert mapping["taxa"]
        for taxon in mapping["taxa"]:
            assert taxon["scientific_name"]
            assert taxon["canonical_name"]
            assert taxon["taxon_kind"]
            if _effective_v1_disposition(registry, mapping, taxon) in {
                "included",
                "proxy",
            }:
                assert taxon["canonical_name"] in configured_names[mapping["good"]]
    for addition in registry["v2_additions"]:
        assert addition["disposition"] in allowed
        assert addition["rationale"]
        if addition["disposition"] in {"included", "proxy"}:
            assert addition["scientific_name"] in configured_names[addition["good"]]

    cinnamon_additions = [
        item
        for item in registry["v2_additions"]
        if item["good"] == "cloves"
        and item["component_id"] == "true_cinnamon_bark_proxy"
    ]
    assert len(cinnamon_additions) == 4
    assert all(not item["evidence_ids"] for item in cinnamon_additions)
    assert all("provisional" in item["rationale"] for item in cinnamon_additions)


def test_custom_provider_taxa_are_covered_by_snapshot_or_v2_additions() -> None:
    registry = _custom_taxon_registry()
    covered = {
        (mapping["good"], taxon["canonical_name"])
        for mapping in registry["v1_mappings"]
        for taxon in mapping["taxa"]
        if _effective_v1_disposition(registry, mapping, taxon)
        in {"included", "proxy"}
    }
    covered.update(
        (addition["good"], addition["scientific_name"])
        for addition in registry["v2_additions"]
        if addition["disposition"] in {"included", "proxy"}
    )
    for good, document in _crop_documents().items():
        for component in document["components"]:
            if component["yield_provider"] == "gaez_yxx":
                continue
            for name in component["scientific_names"]:
                assert (good, name) in covered, f"unregistered custom taxon: {good}/{name}"


def test_removed_lumber_taxa_remain_explicitly_excluded() -> None:
    inventory = {
        (item["good"], item["source_mapping_id"]): item
        for item in _custom_taxon_registry()["v1_mappings"]
    }
    cork = inventory[("lumber", "cork")]
    resin = inventory[("lumber", "forest_resin_proxy")]
    assert cork["disposition"] == "excluded"
    assert cork["taxa"][0]["canonical_name"] == "Quercus suber"
    assert "non-wood" in cork["rationale"]
    assert resin["disposition"] == "excluded"
    assert resin["taxa"][0]["canonical_name"] == "Pinus pinaster"
    assert "non-wood" in resin["rationale"]


def test_chili_and_pepper_have_complete_costed_custom_branches() -> None:
    documents = _crop_documents()
    expected = {
        "chili": {
            "capsicum_annuum_fruit",
            "capsicum_baccatum_fruit",
            "capsicum_chinense_fruit",
            "capsicum_frutescens_fruit",
            "capsicum_pubescens_fruit",
        },
        "pepper": {
            "black_pepper_direct",
            "long_pepper_direct",
            "cubeb_direct",
            "sichuan_pepper_direct",
            "grains_paradise_direct",
            "ginger_proxy",
            "cardamom_proxy",
            "cumin_proxy",
        },
    }
    for good, ids in expected.items():
        components = documents[good]["components"]
        assert {item["id"] for item in components} == ids
        for component in components:
            assert component["regimes"] == ["LRLM", "LILM"]
            assert component["regime_yield_providers"] == {
                "LRLM": "ecocrop",
                "LILM": "ecocrop_irrigated",
            }
            assert component["labor"]["irrigation_days_per_ha"] == 0.0
            assert "dried" in component["output_form"]
