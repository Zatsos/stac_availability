"""Offline regression tests. No CDSE account or network access is required.

Run from the repository root:
    python -m pytest tests/test_optimized_pipeline.py -q
NetCDF tests are skipped when netCDF4 is unavailable; they are not replaced by mocks.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from stac.pipeline_runtime import PipelineSettings


def make_tif(path, data, *, transform=None, crs="EPSG:32635", nodata=0, driver="GTiff"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(data)
    if data.ndim == 2:
        data = data[None]
    options = dict(driver=driver, width=data.shape[2], height=data.shape[1], count=data.shape[0],
                   dtype=data.dtype.name, crs=crs, transform=transform or from_origin(300000, 3900000, 10, 10),
                   nodata=nodata)
    if driver == "JP2OpenJPEG":
        options.update(REVERSIBLE="YES", QUALITY=100)
    with rasterio.open(path, "w", **options) as dst:
        dst.write(data)
    return path


def target(width=128, height=128):
    from stac.sentinel2_packager import normalize_target_grid
    return normalize_target_grid(dict(crs="EPSG:32635", transform=from_origin(300000, 3900000, 10, 10),
                                      width=width, height=height))


def box_for_grid(grid):
    b = grid["bounds"]
    return list(transform_bounds(grid["crs"], "EPSG:4326", b["left"], b["bottom"], b["right"], b["top"]))


def assert_same_raster(first, second):
    with rasterio.open(first) as a, rasterio.open(second) as b:
        assert a.crs == b.crs
        assert a.transform == b.transform
        assert a.shape == b.shape
        assert a.count == b.count
        assert a.dtypes == b.dtypes
        assert a.nodata == b.nodata
        assert a.descriptions == b.descriptions
        np.testing.assert_array_equal(a.read_masks(), b.read_masks())
        np.testing.assert_array_equal(a.read(), b.read())


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("STAC_PIPELINE_MODE", "optimized")
    monkeypatch.setenv("STAC_PIPELINE_PROGRESS", "0")
    monkeypatch.setenv("STAC_PACKAGE_WORKERS", "2")
    monkeypatch.setenv("STAC_PROCESS_WORKERS", "2")
    monkeypatch.setenv("STAC_DOWNLOAD_WORKERS", "2")
    monkeypatch.setenv("STAC_MIN_PARALLEL_PIXELS", "1")
    monkeypatch.setenv("STAC_PROFILE", "1")


def test_invalid_settings(monkeypatch):
    monkeypatch.setenv("STAC_BLOCK_SIZE", "127")
    with pytest.raises(ValueError):
        PipelineSettings.from_env()


@pytest.mark.parametrize("source_nodata", [None, 0])
def test_direct_native_crop_matches_legacy(tmp_path, source_nodata):
    from stac.raster_clipper import clip_geotiff_to_bbox
    from stac.raster_pipeline import clip_source_direct
    rng = np.random.default_rng(4)
    data = rng.integers(0, 1000, size=(256, 256), dtype=np.uint16)
    source = make_tif(tmp_path / "raw.tif", data, nodata=source_nodata)
    grid = target(120, 110)
    grid["transform"] = from_origin(300320, 3899700, 10, 10)
    bbox = list(transform_bounds("EPSG:32635", "EPSG:4326", 300322, 3898593, 301511, 3899691))
    legacy = tmp_path / "legacy.tif"
    fast = tmp_path / "fast.tif"
    clip_geotiff_to_bbox(source, bbox, output_path=legacy, delete_source=False)
    clip_source_direct(source, fast, bbox, overwrite=False, delete_source=False,
                       settings=PipelineSettings.from_env())
    assert_same_raster(legacy, fast)
    assert source.exists()


def test_jp2_direct_crop_matches_convert_then_clip(tmp_path):
    from stac.geotiff_converter import convert_jp2_to_geotiff
    from stac.raster_clipper import clip_geotiff_to_bbox
    from stac.raster_pipeline import clip_source_direct
    with rasterio.Env() as env:
        if "JP2OpenJPEG" not in env.drivers():
            pytest.skip("JP2OpenJPEG driver unavailable")
    data = np.arange(256 * 256, dtype=np.uint16).reshape(256, 256) % 10000
    jp2 = make_tif(tmp_path / "input.jp2", data, driver="JP2OpenJPEG")
    bbox = list(transform_bounds("EPSG:32635", "EPSG:4326", 300350, 3898700, 301300, 3899700))
    full = tmp_path / "legacy_full.tif"
    convert_jp2_to_geotiff(jp2, output_path=full, delete_source=False)
    clip_geotiff_to_bbox(full, bbox, output_path=tmp_path / "legacy.tif", delete_source=False)
    clip_source_direct(jp2, tmp_path / "optimized.tif", bbox, overwrite=False, delete_source=False,
                       settings=PipelineSettings.from_env())
    assert_same_raster(tmp_path / "legacy.tif", tmp_path / "optimized.tif")
    assert not (tmp_path / "input.tif").exists()


def test_failed_crop_preserves_source_and_previous_output(tmp_path):
    from stac.raster_pipeline import clip_source_direct
    source = make_tif(tmp_path / "source.tif", np.ones((32, 32), dtype=np.uint16))
    previous = make_tif(tmp_path / "out.tif", np.full((8, 8), 8, dtype=np.uint16))
    contents = previous.read_bytes()
    with pytest.raises(Exception):
        clip_source_direct(source, previous, [0, 0, 0.01, 0.01], overwrite=True,
                           delete_source=True, settings=PipelineSettings.from_env())
    assert source.exists()
    assert previous.read_bytes() == contents
    assert not list(tmp_path.glob("*.tmp.tif"))


def test_direct_gcp_projection_matches_rasterio_reference(tmp_path):
    from stac.raster_pipeline import clip_source_direct
    from rasterio.control import GroundControlPoint
    from rasterio.warp import reproject, Resampling
    path = tmp_path / "gcp.tif"
    data = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) + 1
    gcps = [GroundControlPoint(row=r + .5, col=c + .5,
                               x=25 + c * .0001, y=35.1 - r * .0001)
            for r in [0, 20, 40, 63] for c in [0, 20, 40, 63]]
    with rasterio.open(path, "w", driver="GTiff", width=64, height=64, count=1,
                       dtype="uint16", nodata=0) as dst:
        dst.write(data, 1)
        dst.gcps = gcps, rasterio.crs.CRS.from_epsg(4326)
    from stac.sentinel2_packager import build_target_grid
    bbox = [25.001, 35.095, 25.005, 35.099]
    grid = build_target_grid(bbox, 10)
    output = tmp_path / "clipped.tif"
    clip_source_direct(path, output, bbox, overwrite=False, delete_source=False,
                       settings=PipelineSettings.from_env(), target_grid=grid)
    expected = np.zeros((grid["height"], grid["width"]), dtype=np.uint16)
    with rasterio.open(path) as src:
        reproject(rasterio.band(src, 1), expected, gcps=gcps, src_crs="EPSG:4326", src_nodata=0,
                  dst_crs=grid["crs"], dst_transform=grid["transform"], dst_nodata=0,
                  resampling=Resampling.nearest)
    with rasterio.open(output) as src:
        np.testing.assert_array_equal(src.read(1), expected)
        assert src.transform == grid["transform"]


def s2_sources(tmp_path):
    grid = target(128, 128)
    first = np.full((128, 128), 100, dtype=np.uint16)
    first[:32] = 0
    second = np.full((128, 128), 200, dtype=np.uint16)
    a = make_tif(tmp_path / "a.tif", first)
    b = make_tif(tmp_path / "b.tif", second)
    clouds = make_tif(tmp_path / "clouds.tif", np.zeros((128, 128), dtype=np.uint8), nodata=None)
    scl = make_tif(tmp_path / "scl.tif", np.full((64, 64), 6, dtype=np.uint8),
                   transform=from_origin(300000, 3900000, 20, 20))
    specs = [dict(output_name="B02", source_band="B02", source_files=[a, b]),
             dict(output_name="CLOUD_PROBABILITY", source_band="CLOUD_PROBABILITY", source_files=[clouds]),
             dict(output_name="SCL", source_band="SCL", source_files=[scl])]
    return grid, specs


@pytest.mark.parametrize("workers", [1, 2])
def test_s2_mosaic_nodata_cloud_zero_and_mask_match(tmp_path, monkeypatch, workers):
    from stac.sentinel2_packager import _write_streamed_sentinel2_mosaic
    grid, specs = s2_sources(tmp_path)
    monkeypatch.setenv("STAC_PIPELINE_MODE", "legacy")
    _write_streamed_sentinel2_mosaic(tmp_path / "legacy.tif", specs, grid, {},
                                     add_valid_data_mask=True, overwrite=False)
    monkeypatch.setenv("STAC_PIPELINE_MODE", "optimized")
    monkeypatch.setenv("STAC_PACKAGE_WORKERS", str(workers))
    _write_streamed_sentinel2_mosaic(tmp_path / "optimized.tif", specs, grid, {},
                                     add_valid_data_mask=True, overwrite=False)
    assert_same_raster(tmp_path / "legacy.tif", tmp_path / "optimized.tif")
    with rasterio.open(tmp_path / "optimized.tif") as src:
        assert np.all(src.read(2) == 0)  # 0% cloud is DATA, not NoData.
        assert np.all(src.read(4) == 1)  # Existing union mask semantics are retained.
        assert np.all(src.read(1)[:32] == 200)
        assert np.all(src.read(1)[32:] == 100)  # first valid source wins.


def test_s2_noninteger_source_rejected(tmp_path):
    from stac.sentinel2_packager import _write_streamed_sentinel2_mosaic
    source = make_tif(tmp_path / "float.tif", np.full((128, 128), .123, dtype=np.float32), nodata=-9999)
    with pytest.raises(Exception, match="non-integer"):
        _write_streamed_sentinel2_mosaic(tmp_path / "bad.tif",
            [dict(output_name="B02", source_band="B02", source_files=[source])], target(), {},
            add_valid_data_mask=False, overwrite=False)
    assert source.exists()
    assert not (tmp_path / "bad.tif").exists()


def make_s1_products(tmp_path):
    base = tmp_path / "downloads" / "sentinel-1-grd" / "2026-07-27"
    for i in range(2):
        for pol in ("vv", "vh"):
            data = np.full((128, 128), 100 * (i + 1), dtype=np.uint16)
            if i == 0:
                data[:35] = 0
            make_tif(base / f"S1_IW_GRD_{i:02d}" / "measurement" / f"s1a-iw-grd-{pol}_clipped.tiff", data)
    return tmp_path / "downloads"


@pytest.mark.parametrize("workers", [1, 2])
def test_s1_package_matches_legacy(tmp_path, monkeypatch, workers):
    from stac.sentinel1_packager import package_sentinel1_grd_date
    downloads = make_s1_products(tmp_path)
    monkeypatch.setenv("STAC_PIPELINE_MODE", "legacy")
    a = package_sentinel1_grd_date(downloads, "2026-07-27", output_dir=tmp_path / "legacy", target_grid=target())
    monkeypatch.setenv("STAC_PIPELINE_MODE", "optimized")
    monkeypatch.setenv("STAC_PACKAGE_WORKERS", str(workers))
    b = package_sentinel1_grd_date(downloads, "2026-07-27", output_dir=tmp_path / "optimized", target_grid=target())
    assert_same_raster(a["packages"][0]["output_tif"], b["packages"][0]["output_tif"])
    assert b["packages"][0]["valid_coverage_percent"] == 100
    assert b["packages"][0]["vv_sources_used"] == 2


def test_s1_coverage_failure_keeps_source(tmp_path):
    from stac.sentinel1_packager import package_sentinel1_grd_date, Sentinel1PackagingError
    downloads = make_s1_products(tmp_path)
    with pytest.raises(Sentinel1PackagingError):
        package_sentinel1_grd_date(downloads, "2026-07-27", output_dir=tmp_path / "out",
                                  target_grid=target(256, 256), minimum_valid_coverage_percent=95,
                                  cleanup_source=True)
    assert list(downloads.rglob("*_clipped.tiff"))
    assert not list((tmp_path / "out").rglob("vv_vh_stacked_clipped.tif"))


def fake_download(*, bucket, key, output_path, **kwargs):
    time.sleep(.03)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(key, output_path)
    return {"status": "downloaded", "output_path": str(output_path)}


def test_pipeline_bounded_and_deterministic(tmp_path):
    from stac.pipeline import run_manifest_pipeline
    source = make_tif(tmp_path / "source.tif", np.full((256, 256), 34, dtype=np.uint16))
    manifest = [dict(bucket="mock", key=str(source), output_path=str(tmp_path / "downloads" / f"tile{i}" / "band.tif"),
                     collection="sentinel-2-l2a", date="2026-07-27", item_id=f"item{i}", asset_name="B02", size_bytes=1024*1024)
                for i in range(5)]
    cfg = dataclasses.replace(PipelineSettings.from_env(), max_in_flight=2, pending_download_mb=1)
    result = run_manifest_pipeline(manifest, box_for_grid(target()), settings=cfg, download_function=fake_download)
    assert [r["item_id"] for r in result.download_results] == [f"item{i}" for i in range(5)]
    assert len(result.clip_results) == 5
    assert all(r["status"] == "clipped" for r in result.clip_results)
    assert result.metrics["peak_in_flight_files"] <= 2
    assert result.metrics["peak_estimated_unprocessed_source_bytes"] <= 1024*1024
    assert all(Path(r["output_path"]).is_file() for r in result.clip_results)


def test_duplicate_download_destination_rejected(tmp_path):
    from stac.pipeline import run_manifest_pipeline
    row = dict(output_path=str(tmp_path / "same.tif"), key="x", bucket="x")
    with pytest.raises(ValueError, match="duplicate"):
        run_manifest_pipeline([row, row], [0, 0, 1, 1], download_function=fake_download)


def test_profile_is_reported_without_changing_result(monkeypatch):
    from stac.pipeline_runtime import profiled, stage
    @profiled("test_job")
    def operation():
        with stage("sample_work"):
            return {"status": "completed", "answer": 42}
    result = operation()
    assert result["answer"] == 42
    assert result["performance"]["wall_seconds"] >= 0
    assert "sample_work" in result["performance"]["stage_task_seconds"]


def make_olci_product(root, *, second=False):
    netCDF4 = pytest.importorskip("netCDF4")
    root.mkdir(parents=True, exist_ok=True)
    rr, cc = np.mgrid[:48, :48]
    with netCDF4.Dataset(root / "geo_coordinates.nc", "w") as ds:
        ds.createDimension("rows", 48)
        ds.createDimension("columns", 48)
        ds.createVariable("latitude", "f8", ("rows", "columns"))[:] = 35.25 - rr*.0001 + cc*1e-6
        ds.createVariable("longitude", "f8", ("rows", "columns"))[:] = 25.4 + cc*.0001 + rr*1e-6
    for band in range(1, 22):
        name = f"Oa{band:02d}_radiance"
        with netCDF4.Dataset(root / f"{name}.nc", "w") as ds:
            ds.createDimension("rows", 48)
            ds.createDimension("columns", 48)
            variable = ds.createVariable(name, "u2", ("rows", "columns"), fill_value=65535, zlib=True)
            variable.scale_factor = .01
            variable.add_offset = 0.
            values = np.full((48, 48), (band + 1) * (2 if second else 1), dtype=np.float32)
            values[:5] = np.nan
            variable[:] = np.ma.masked_invalid(values)
    return root


def test_olci_clipping_dependency_scheduler(tmp_path):
    pytest.importorskip("netCDF4")
    from stac.pipeline import run_manifest_pipeline
    source = make_olci_product(tmp_path / "source")
    manifest = [dict(bucket="mock", key=str(p), output_path=str(tmp_path / "download" / p.name),
                     collection="sentinel-3-olci-1-efr-ntc", date="2026-07-27", item_id="S3", asset_name=p.name,
                     size_bytes=p.stat().st_size) for p in sorted(source.glob("*.nc"))]
    result = run_manifest_pipeline(manifest, [25.4005, 35.246, 25.404, 35.2495],
                                   convert_to_geotiff=False, olci_clipping=True,
                                   download_function=fake_download)
    assert len(result.netcdf_clip_results) == 22
    assert all(r["status"] == "clipped" for r in result.netcdf_clip_results)
    windows = [r["bbox_window"] for r in result.netcdf_clip_results]
    assert all(w == windows[0] for w in windows)
    assert not list((tmp_path / "download").glob("*.tif"))


@pytest.mark.parametrize("workers", [1, 2])
def test_olci_21band_package_matches_legacy(tmp_path, monkeypatch, workers):
    pytest.importorskip("netCDF4")
    from stac.sentinel3_packager import package_olci_l1_mosaic
    from stac.netcdf_clipper import clip_olci_product_folder
    source = make_olci_product(tmp_path / "S3_00")
    bbox = [25.4005, 35.246, 25.404, 35.2495]
    clip_olci_product_folder(source, bbox, delete_source=True)
    args = dict(product_dirs_value=[source], collection="sentinel-3-olci-1-efr-ntc",
                date="2026-07-27", bbox=bbox, target_resolution_m=10, cleanup_source_netcdfs=False)
    monkeypatch.setenv("STAC_PIPELINE_MODE", "legacy")
    a = package_olci_l1_mosaic(output_dir=tmp_path / "legacy", **args)
    monkeypatch.setenv("STAC_PIPELINE_MODE", "optimized")
    monkeypatch.setenv("STAC_PACKAGE_WORKERS", str(workers))
    b = package_olci_l1_mosaic(output_dir=tmp_path / "optimized", **args)
    assert_same_raster(a["output_tif"], b["output_tif"])
    assert a["valid_coverage_percent"] == b["valid_coverage_percent"]
    assert b["band_count"] == 21


def test_full_single_product_s2_package(tmp_path, monkeypatch):
    from stac.sentinel2_packager import SENTINEL2_COMBINED_BAND_SOURCES, package_sentinel2_combined_product
    l2a = tmp_path / "S2_T35SLV_L2A_00"
    l1c = tmp_path / "S2_T35SLV_L1C_00"
    for number, spec in enumerate(SENTINEL2_COMBINED_BAND_SOURCES, 1):
        root = l2a if spec["source_collection"] == "sentinel-2-l2a" else l1c
        name = spec["source_band"]
        filename = f"{name}_clipped.tif" if name != "CLOUD_PROBABILITY" else "MSK_CLDPRB_20m_clipped.tif"
        values = np.full((128, 128), number * 7, dtype=np.uint16)
        if name == "CLOUD_PROBABILITY":
            values[:] = 0
        make_tif(root / filename, values, nodata=None if name == "CLOUD_PROBABILITY" else 0)
    kwargs = dict(l2a_product_dir=l2a, l1c_product_dir=l1c, date="2026-07-27",
                  bbox=box_for_grid(target()), target_grid=target())
    monkeypatch.setenv("STAC_PIPELINE_MODE", "legacy")
    a = package_sentinel2_combined_product(output_dir=tmp_path / "legacy", **kwargs)
    monkeypatch.setenv("STAC_PIPELINE_MODE", "optimized")
    b = package_sentinel2_combined_product(output_dir=tmp_path / "optimized", **kwargs)
    assert_same_raster(a["output_tif"], b["output_tif"])
    assert not b["missing_bands"]
    assert Path(b["output_merged_metadata_xml"]).exists()


def test_s2_cross_crs_window_equivalence(tmp_path, monkeypatch):
    from stac.sentinel2_packager import _write_streamed_sentinel2_mosaic, build_target_grid
    src_transform = from_origin(730000, 3920000, 10, 10)
    data = np.random.default_rng(2).integers(1, 30000, size=(300, 300), dtype=np.uint16)
    source = make_tif(tmp_path / "utm34.tif", data, crs="EPSG:32634", transform=src_transform)
    bbox = list(transform_bounds("EPSG:32634", "EPSG:4326", 730100, 3917100, 732900, 3919900))
    grid = build_target_grid(bbox, 10, target_epsg=32635)
    specs = [dict(output_name="B02", source_band="B02", source_files=[source])]
    monkeypatch.setenv("STAC_PIPELINE_MODE", "legacy")
    _write_streamed_sentinel2_mosaic(tmp_path / "legacy.tif", specs, grid, {},
                                     add_valid_data_mask=True, overwrite=False)
    monkeypatch.setenv("STAC_PIPELINE_MODE", "optimized")
    _write_streamed_sentinel2_mosaic(tmp_path / "optimized.tif", specs, grid, {},
                                     add_valid_data_mask=True, overwrite=False)
    assert_same_raster(tmp_path / "legacy.tif", tmp_path / "optimized.tif")
