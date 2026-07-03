from pathlib import Path

import pytest
import rasterio
from rasterio.warp import transform_bounds

from stac.raster_clipper import open_raster_with_gcp_warp_if_needed


SENTINEL_1_FOLDER = Path(
    "output/downloads/sentinel-1-grd/2026-03-02"
    "/S1A_IW_GRDH_1SDV_20260302T161448_20260302T161513_063451_07F8AF_EF83_COG"
)

# Requested bbox in EPSG:4326 format:
# min_lon, min_lat, max_lon, max_lat
REQUESTED_BBOX = (24.90, 35.15, 25.40, 35.50)


def bounds_intersect(a, b):
    """
    Check whether two bounding boxes intersect.

    Both boxes must be in this format:
    (min_x, min_y, max_x, max_y)
    """
    return not (
        a[2] < b[0] or  # a is left of b
        a[0] > b[2] or  # a is right of b
        a[3] < b[1] or  # a is below b
        a[1] > b[3]     # a is above b
    )


@pytest.mark.parametrize("polarization", ["vv", "vh"])
def test_sentinel_1_tiff_has_geospatial_metadata(polarization):
    """
    Check that downloaded Sentinel-1 TIFF/COG files are real geospatial rasters.

    This verifies:
    - the file exists
    - rasterio can open it
    - CRS exists
    - affine transform exists
    - bounds exist
    - raster size is valid
    - raster bounds intersect the requested bbox
    """

    candidates = list(SENTINEL_1_FOLDER.rglob(f"*{polarization}*.tif")) + list(
        SENTINEL_1_FOLDER.rglob(f"*{polarization}*.tiff")
    )

    assert candidates, (
        f"No {polarization.upper()} TIFF file found in {SENTINEL_1_FOLDER}"
    )

    raster_path = candidates[0]

    # Sentinel-1 GRD TIFFs store geolocation as GCPs (no embedded CRS).
    # Warp to EPSG:4326 in memory before checking geospatial metadata.
    memory_file = open_raster_with_gcp_warp_if_needed(raster_path)

    try:
        if memory_file is not None:
            src_context = memory_file.open()
        else:
            src_context = rasterio.open(raster_path)

        with src_context as src:
            assert src.crs is not None, "Raster has no CRS (even after GCP warp)"
            assert src.transform is not None, "Raster has no affine transform"

            assert src.width > 0, "Raster width is invalid"
            assert src.height > 0, "Raster height is invalid"
            assert src.count >= 1, "Raster has no bands"

            assert src.bounds is not None, "Raster has no bounds"

            raster_bounds_4326 = transform_bounds(
                src.crs,
                "EPSG:4326",
                src.bounds.left,
                src.bounds.bottom,
                src.bounds.right,
                src.bounds.top,
                densify_pts=21,
            )

            assert bounds_intersect(
                raster_bounds_4326,
                REQUESTED_BBOX,
            ), (
                "Raster bounds do not intersect requested bbox.\n"
                f"Raster path: {raster_path}\n"
                f"Raster CRS: {src.crs}\n"
                f"Raster bounds EPSG:4326: {raster_bounds_4326}\n"
                f"Requested bbox EPSG:4326: {REQUESTED_BBOX}"
            )

            print("\nRaster check passed")
            print("File:", raster_path)
            print("CRS:", src.crs)
            print("Native bounds:", src.bounds)
            print("Bounds EPSG:4326:", raster_bounds_4326)
            print("Width:", src.width)
            print("Height:", src.height)
            print("Bands:", src.count)
            print("Dtypes:", src.dtypes)

    finally:
        if memory_file is not None:
            memory_file.close()