from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import yaml
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.warp import reproject

from popsm.gaez import resolve_path

REGION_KEYS: tuple[str, ...] = (
    "europe",
    "north_africa",
    "west_africa",
    "central_africa",
    "east_africa",
    "southern_africa",
    "near_east",
    "central_asia",
    "south_asia",
    "east_asia",
    "southeast_asia",
    "oceania",
    "north_america",
    "mesoamerica",
    "caribbean",
    "andes",
    "tropical_south_america",
    "southern_cone",
)
REGION_ID_BY_KEY: dict[str, int] = {key: index + 1 for index, key in enumerate(REGION_KEYS)}
NODATA_REGION_ID = 0

GAEZ_WIDTH = 4320
GAEZ_HEIGHT = 2160
GAEZ_TRANSFORM = Affine(5.0 / 60.0, 0.0, -180.0, 0.0, -5.0 / 60.0, 90.0)
GAEZ_CRS = CRS.from_epsg(4326)

NATURAL_EARTH_COUNTRIES_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "master/geojson/ne_50m_admin_0_countries.geojson"
)

# UN M49-style Natural Earth SUBREGION → region key.
SUBREGION_TO_KEY: dict[str, str] = {
    "northern europe": "europe",
    "western europe": "europe",
    "southern europe": "europe",
    "eastern europe": "europe",
    "northern africa": "north_africa",
    "western africa": "west_africa",
    "middle africa": "central_africa",
    "eastern africa": "east_africa",
    "southern africa": "southern_africa",
    "western asia": "near_east",
    "central asia": "central_asia",
    "southern asia": "south_asia",
    "eastern asia": "east_asia",
    "south-eastern asia": "southeast_asia",
    "australia and new zealand": "oceania",
    "melanesia": "oceania",
    "micronesia": "oceania",
    "polynesia": "oceania",
    "northern america": "north_america",
    "central america": "mesoamerica",
    "caribbean": "caribbean",
}

# South America is one UN subregion; split by ISO A3 for crop geography.
SOUTH_AMERICA_ISO_TO_KEY: dict[str, str] = {
    "PER": "andes",
    "ECU": "andes",
    "BOL": "andes",
    "CHL": "andes",
    "ARG": "southern_cone",
    "URY": "southern_cone",
    "PRY": "southern_cone",
    "BRA": "tropical_south_america",
    "VEN": "tropical_south_america",
    "GUY": "tropical_south_america",
    "SUR": "tropical_south_america",
    "GUF": "tropical_south_america",
    "COL": "tropical_south_america",
    "FLK": "tropical_south_america",
    "SGS": "tropical_south_america",
}


@dataclass(frozen=True)
class CropAvailability:
    code: str
    name: str
    scientific_name: str
    existed_in_1337: bool
    allowed_regions: tuple[str, ...]
    notes: str
    sources: tuple[str, ...]

    @property
    def allowed_ids(self) -> tuple[int, ...]:
        return tuple(REGION_ID_BY_KEY[key] for key in self.allowed_regions)


@dataclass
class Availability:
    year: int
    directory: Path
    regions_path: Path
    id_to_key: dict[int, str]
    crops: dict[str, CropAvailability]

    def allowed_ids(self, crop_code: str) -> tuple[int, ...]:
        return self.crop(crop_code).allowed_ids

    def crop(self, crop_code: str) -> CropAvailability:
        code = crop_code.upper()
        if code not in self.crops:
            known = ", ".join(sorted(self.crops)) or "(none)"
            raise SystemExit(
                f"No 1337 availability entry for crop {code}. Known: {known}"
            )
        return self.crops[code]

    def globally_excluded(self) -> list[str]:
        return sorted(
            code for code, crop in self.crops.items() if not crop.allowed_regions
        )

    def region_ids_for(
        self,
        shape: tuple[int, int],
        transform: Affine,
        crs: Any,
    ) -> np.ndarray:
        return load_region_ids(self.regions_path, shape, transform, crs)

    def mask_for(self, crop_code: str, region_ids: np.ndarray) -> np.ndarray:
        allowed = self.allowed_ids(crop_code)
        if not allowed:
            return np.zeros(region_ids.shape, dtype=bool)
        return np.isin(region_ids, allowed)

    def apply(
        self,
        yield_kg_ha: np.ndarray,
        crop_code: str,
        region_ids: np.ndarray,
    ) -> np.ndarray:
        mask = self.mask_for(crop_code, region_ids)
        return apply_availability(yield_kg_ha, mask)

    def metadata(self) -> dict[str, Any]:
        return {
            "year": self.year,
            "regions": str(self.regions_path),
            "globally_excluded": self.globally_excluded(),
            "crops": {
                code: list(crop.allowed_regions) for code, crop in self.crops.items()
            },
        }


def apply_availability(yield_kg_ha: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Set disallowed cells to NaN so they cannot enter the PFY argmax."""
    values = np.asarray(yield_kg_ha, dtype=np.float32).copy()
    keep = np.asarray(mask, dtype=bool)
    if values.shape != keep.shape:
        raise ValueError(
            f"availability mask shape {keep.shape} != yield shape {values.shape}"
        )
    values[~keep] = np.nan
    return values


def load_region_ids(
    path: Path,
    shape: tuple[int, int],
    transform: Affine,
    crs: Any,
) -> np.ndarray:
    if not path.exists():
        raise SystemExit(f"Availability region raster not found: {path}")
    import rasterio

    dest = np.zeros(shape, dtype=np.uint8)
    with rasterio.open(path) as src:
        same_grid = (
            src.height == shape[0]
            and src.width == shape[1]
            and src.transform.almost_equals(transform)
            and (src.crs == crs or src.crs is None)
        )
        if same_grid:
            dest = src.read(1)
        else:
            reproject(
                source=rasterio.band(src, 1),
                destination=dest,
                src_transform=src.transform,
                src_crs=src.crs or GAEZ_CRS,
                dst_transform=transform,
                dst_crs=crs or GAEZ_CRS,
                resampling=Resampling.nearest,
                src_nodata=src.nodata if src.nodata is not None else 0,
                dst_nodata=NODATA_REGION_ID,
            )
    return dest.astype(np.uint8, copy=False)


def load_availability(
    directory: Path,
    *,
    required_codes: Iterable[str] | None = None,
) -> Availability:
    if not directory.exists():
        raise SystemExit(f"Availability directory not found: {directory}")
    regions_yaml = directory / "regions.yaml"
    crops_yaml = directory / "crops.yaml"
    regions_tif = directory / "regions.tif"
    if not regions_yaml.exists():
        raise SystemExit(f"Missing {regions_yaml}")
    if not crops_yaml.exists():
        raise SystemExit(f"Missing {crops_yaml}")
    if not regions_tif.exists():
        raise SystemExit(
            f"Missing {regions_tif}. Run build-availability-regions to create it."
        )

    id_to_key = load_region_table(regions_yaml)
    crops = load_crop_availability(crops_yaml)
    if required_codes is not None:
        missing = [code.upper() for code in required_codes if code.upper() not in crops]
        if missing:
            raise SystemExit(
                "Availability crops.yaml missing included PFY crops: "
                + ", ".join(missing)
            )
    year_raw = yaml.safe_load(crops_yaml.read_text(encoding="utf-8")) or {}
    year = int(year_raw.get("year", 1337))
    return Availability(
        year=year,
        directory=directory,
        regions_path=regions_tif,
        id_to_key=id_to_key,
        crops=crops,
    )


def load_region_table(path: Path) -> dict[int, str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    rows = raw.get("regions") or []
    id_to_key: dict[int, str] = {}
    for item in rows:
        key = str(item["key"]).strip()
        if key not in REGION_ID_BY_KEY:
            raise SystemExit(f"{path}: unknown region key {key!r}")
        region_id = int(item["id"])
        expected = REGION_ID_BY_KEY[key]
        if region_id != expected:
            raise SystemExit(
                f"{path}: {key} has id {region_id}, expected {expected}"
            )
        id_to_key[region_id] = key
    missing = [key for key in REGION_KEYS if REGION_ID_BY_KEY[key] not in id_to_key]
    if missing:
        raise SystemExit(f"{path}: missing regions {', '.join(missing)}")
    return id_to_key


def load_crop_availability(path: Path) -> dict[str, CropAvailability]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    crops_raw = raw.get("crops")
    if not isinstance(crops_raw, dict) or not crops_raw:
        raise SystemExit(f"{path}: crops must be a non-empty mapping keyed by GAEZ code")
    crops: dict[str, CropAvailability] = {}
    for code, item in crops_raw.items():
        crops[str(code).upper()] = parse_crop_entry(path, str(code), item)
    return crops


def parse_crop_entry(path: Path, code: str, item: Any) -> CropAvailability:
    if not isinstance(item, dict):
        raise SystemExit(f"{path}: crops.{code} must be a mapping")
    allowed = _region_list(path, f"crops.{code}.allowed_regions", item.get("allowed_regions"))
    existed = bool(item.get("existed_in_1337", True))
    if not existed and allowed:
        raise SystemExit(
            f"{path}: crops.{code} has existed_in_1337 false but allowed_regions is not empty"
        )
    sources = tuple(str(source).strip() for source in (item.get("sources") or []) if str(source).strip())
    if not sources:
        raise SystemExit(f"{path}: crops.{code} needs at least one source")
    return CropAvailability(
        code=code.upper(),
        name=str(item.get("name") or code).strip(),
        scientific_name=str(item.get("scientific_name") or "").strip(),
        existed_in_1337=existed,
        allowed_regions=tuple(allowed),
        notes=str(item.get("notes") or "").strip(),
        sources=sources,
    )


def _region_list(path: Path, key: str, value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise SystemExit(f"{path}: {key} must be a list of region keys")
    regions: list[str] = []
    seen: set[str] = set()
    for item in value:
        region = str(item).strip()
        if not region:
            continue
        if region not in REGION_ID_BY_KEY:
            raise SystemExit(f"{path}: {key} has unknown region {region!r}")
        if region in seen:
            continue
        seen.add(region)
        regions.append(region)
    return regions


def resolve_availability_dir(root: Path, value: Any) -> Path | None:
    if value is None or value is False or value == "":
        return None
    return resolve_path(root, str(value))


def region_key_for_feature(properties: Mapping[str, Any]) -> str | None:
    iso = str(
        properties.get("ISO_A3")
        or properties.get("ADM0_A3")
        or properties.get("iso_a3")
        or ""
    ).upper()
    if iso in SOUTH_AMERICA_ISO_TO_KEY:
        return SOUTH_AMERICA_ISO_TO_KEY[iso]
    subregion = str(properties.get("SUBREGION") or properties.get("subregion") or "").strip().lower()
    if subregion in SUBREGION_TO_KEY:
        return SUBREGION_TO_KEY[subregion]
    continent = str(properties.get("CONTINENT") or properties.get("continent") or "").strip().lower()
    if continent == "south america":
        return "tropical_south_america"
    if continent == "europe":
        return "europe"
    return None


def rasterize_natural_earth(geojson: dict[str, Any]) -> np.ndarray:
    shapes: list[tuple[Any, int]] = []
    for feature in geojson.get("features") or []:
        geom = feature.get("geometry")
        if not geom:
            continue
        key = region_key_for_feature(feature.get("properties") or {})
        if key is None:
            continue
        shapes.append((geom, REGION_ID_BY_KEY[key]))
    if not shapes:
        raise SystemExit("No Natural Earth features mapped to availability regions")
    return rasterize(
        shapes,
        out_shape=(GAEZ_HEIGHT, GAEZ_WIDTH),
        transform=GAEZ_TRANSFORM,
        fill=NODATA_REGION_ID,
        dtype=np.uint8,
        all_touched=False,
    )


def write_region_raster(path: Path, data: np.ndarray) -> Path:
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": GAEZ_WIDTH,
        "height": GAEZ_HEIGHT,
        "count": 1,
        "dtype": "uint8",
        "crs": GAEZ_CRS,
        "transform": GAEZ_TRANSFORM,
        "nodata": NODATA_REGION_ID,
        "compress": "lzw",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    with rasterio.open(path, "w", **profile) as dest:
        dest.write(np.asarray(data, dtype=np.uint8), 1)
        dest.set_band_description(1, "1337 agricultural region id")
    return path


def build_region_raster(
    dest: Path,
    *,
    geojson: dict[str, Any] | None = None,
    client: Any = None,
) -> Path:
    if geojson is None:
        geojson = fetch_natural_earth_countries(client)
    data = rasterize_natural_earth(geojson)
    return write_region_raster(dest, data)


def fetch_natural_earth_countries(client: Any = None) -> dict[str, Any]:
    import json

    import httpx

    owned = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(120.0, read=None), follow_redirects=True)
    try:
        response = http.get(NATURAL_EARTH_COUNTRIES_URL)
        response.raise_for_status()
        return json.loads(response.content)
    finally:
        if owned:
            http.close()


def default_availability_dir(root: Path | None = None) -> Path:
    from popsm.gaez import repo_root

    base = root or repo_root()
    return base / "config" / "availability"
