from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import yaml

from popsm.gaez import repo_root
from popsm.hyde import (
    HydeConfig,
    HydeObject,
    default_config_path,
    download_objects,
    resolve_objects,
    stat_url,
)

YEARLY_NETCDF = (
    "cropland.nc",
    "pasture.nc",
    "rangeland.nc",
    "grazing_land.nc",
    "urban_area.nc",
    "total_irrigated.nc",
    "total_rainfed.nc",
    "total_rice.nc",
    "irrigated_rice.nc",
    "rainfed_rice.nc",
    "irrigated_not_rice.nc",
    "rainfed_not_rice.nc",
    "population.nc",
    "population_density.nc",
    "rural_population.nc",
    "urban_population.nc",
)

NETCDF_BYTES = b"CDF\x01" + b"\x00" * 12


def _write_config(path: Path, hyde_root: Path) -> Path:
    payload = {
        "doi": "10.24416/uu01-f45d44",
        "base_url": "https://example.test/hyde/NetCDF",
        "data_root": str(path.parent / "data"),
        "hyde_root": str(hyde_root),
        "datasets": [
            {"id": "land-use", "enabled": True, "files": ["cropland.nc", "pasture.nc"]},
            {"id": "population", "enabled": True, "files": ["population.nc"]},
        ],
    }
    config_path = path / "hyde.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return config_path


def _client(handler) -> httpx.Client:
    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport, follow_redirects=True)


def test_committed_config_lists_yearly_netcdf() -> None:
    root = repo_root()
    config = HydeConfig.load(default_config_path(root), root)
    assert config.doi == "10.24416/uu01-f45d44"
    assert config.iter_filenames() == list(YEARLY_NETCDF)
    assert [dataset.id for dataset in config.datasets] == [
        "land-use",
        "cropland-breakdown",
        "population",
    ]
    assert config.file_url("cropland.nc").endswith("/NetCDF/cropland.nc")


def test_selected_accepts_dataset_id_or_filename(tmp_path: Path) -> None:
    config = HydeConfig.load(_write_config(tmp_path, tmp_path / "hyde"), tmp_path)
    assert [d.id for d in config.selected(None)] == ["land-use", "population"]
    assert config.selected("land-use")[0].files == ["cropland.nc", "pasture.nc"]
    assert config.selected("cropland.nc")[0].files == ["cropland.nc"]
    assert config.selected("population")[0].files == ["population.nc"]
    with pytest.raises(SystemExit, match="Unknown HYDE"):
        config.selected("coffee")


def test_invalid_filename_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "hyde.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "base_url": "https://example.test/hyde",
                "hyde_root": str(tmp_path / "hyde"),
                "datasets": [
                    {"id": "bad", "files": ["../secret.nc"]},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="Invalid HYDE filename"):
        HydeConfig.load(config_path, tmp_path)


def test_dry_run_lists_sizes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = HydeConfig.load(_write_config(tmp_path, tmp_path / "hyde"), tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        name = Path(str(request.url)).name
        size = {"cropland.nc": 10, "pasture.nc": 20, "population.nc": 30}[name]
        return httpx.Response(
            200,
            headers={"content-length": str(size), "content-type": "application/x-netcdf"},
        )

    with _client(handler) as client:
        objects = resolve_objects(client, config, config.selected(None))
        download_objects(client, config, objects, force=False, dry_run=True)

    out = capsys.readouterr().out
    assert "3 file(s)" in out
    assert "cropland.nc" in out
    assert not (tmp_path / "hyde" / "cropland.nc").exists()


def test_download_writes_netcdf_and_skips_complete(tmp_path: Path) -> None:
    hyde_root = tmp_path / "hyde"
    config = HydeConfig.load(_write_config(tmp_path, hyde_root), tmp_path)
    hits = {"get": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(
                200,
                headers={
                    "content-length": str(len(NETCDF_BYTES)),
                    "content-type": "application/x-netcdf",
                },
            )
        hits["get"] += 1
        return httpx.Response(
            200,
            content=NETCDF_BYTES,
            headers={"content-type": "application/octet-stream"},
        )

    with _client(handler) as client:
        objects = resolve_objects(client, config, config.selected("cropland"))
        download_objects(client, config, objects, force=False, dry_run=False)
        download_objects(client, config, objects, force=False, dry_run=False)

    dest = hyde_root / "cropland.nc"
    assert dest.read_bytes() == NETCDF_BYTES
    assert hits["get"] == 1


def test_html_bot_check_is_rejected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"<!doctype html><html>Anubis</html>",
            headers={"content-type": "text/html; charset=utf-8"},
        )

    with _client(handler) as client:
        with pytest.raises(RuntimeError, match="bot-check"):
            stat_url(
                client,
                "https://example.test/hyde/NetCDF/cropland.nc",
                name="cropland.nc",
                doi="10.24416/uu01-f45d44",
            )


def test_non_netcdf_payload_is_rejected(tmp_path: Path) -> None:
    config = HydeConfig.load(_write_config(tmp_path, tmp_path / "hyde"), tmp_path)
    obj = HydeObject(
        name="cropland.nc",
        url="https://example.test/hyde/NetCDF/cropland.nc",
        size=5,
        dataset_id="land-use",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"hello",
            headers={"content-type": "application/octet-stream"},
        )

    with _client(handler) as client:
        with pytest.raises(RuntimeError, match="not a NetCDF file"):
            download_objects(client, config, [obj], force=True, dry_run=False)
