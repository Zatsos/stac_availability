STAC_API_URL = "https://stac.dataspace.copernicus.eu/v1/search"

DEFAULT_LIMIT = 100

SUPPORTED_COLLECTIONS = {
    "sentinel-1-grd": {
        "mission": "Sentinel-1",
        "product": "GRD",
        "asset_type": "polarization",
    },
    "sentinel-1-slc": {
        "mission": "Sentinel-1",
        "product": "SLC",
        "asset_type": "polarization",
    },
    "sentinel-2-l1c": {
        "mission": "Sentinel-2",
        "product": "L1C",
        "asset_type": "spectral_band",
    },
        "sentinel-2-l2a": {
        "mission": "Sentinel-2",
        "product": "L2A",
        "asset_type": "spectral_band_and_scene_classification",
    },
    "sentinel-3-olci-1-efr-nrt": {
        "mission": "Sentinel-3",
        "product": "OLCI_L1_EFR_NRT",
        "asset_type": "olci_radiance_band",
    },
    "sentinel-3-olci-1-efr-ntc": {
        "mission": "Sentinel-3",
        "product": "OLCI_L1_EFR_NTC",
        "asset_type": "olci_radiance_band",
    },
    "sentinel-3-olci-2-lfr-nrt": {
        "mission": "Sentinel-3",
        "product": "OLCI_L2_LFR_NRT",
        "asset_type": "olci_geophysical_variable",
    },
    "sentinel-3-olci-2-lfr-ntc": {
        "mission": "Sentinel-3",
        "product": "OLCI_L2_LFR_NTC",
        "asset_type": "olci_geophysical_variable",
    },
    "sentinel-3-olci-2-wfr-nrt": {
        "mission": "Sentinel-3",
        "product": "OLCI_L2_WFR_NRT",
        "asset_type": "olci_geophysical_variable",
    },
    "sentinel-3-olci-2-wfr-ntc": {
        "mission": "Sentinel-3",
        "product": "OLCI_L2_WFR_NTC",
        "asset_type": "olci_geophysical_variable",
    },
    "sentinel-3-sl-1-rbt-nrt": {
        "mission": "Sentinel-3",
        "product": "SLSTR_L1_RBT_NRT",
        "asset_type": "slstr_radiance_bt_band",
    },
    "sentinel-3-sl-1-rbt-ntc": {
        "mission": "Sentinel-3",
        "product": "SLSTR_L1_RBT_NTC",
        "asset_type": "slstr_radiance_bt_band",
    },
}

COLLECTION_ALIASES = {
    "olci": "sentinel-3-olci-1-efr-ntc",
    "olci-efr": "sentinel-3-olci-1-efr-ntc",
    "olci-l1": "sentinel-3-olci-1-efr-ntc",
    "olci-l1-efr-nrt": "sentinel-3-olci-1-efr-nrt",
    "olci-l1-efr-ntc": "sentinel-3-olci-1-efr-ntc",

    "olci-l2": "sentinel-3-olci-2-lfr-ntc",
    "olci-l2-land": "sentinel-3-olci-2-lfr-ntc",
    "olci-l2-land-nrt": "sentinel-3-olci-2-lfr-nrt",
    "olci-l2-land-ntc": "sentinel-3-olci-2-lfr-ntc",
    "olci-l2-water": "sentinel-3-olci-2-wfr-ntc",
    "olci-l2-water-nrt": "sentinel-3-olci-2-wfr-nrt",
    "olci-l2-water-ntc": "sentinel-3-olci-2-wfr-ntc",

    "slstr": "sentinel-3-sl-1-rbt-ntc",
    "slstr-l1b": "sentinel-3-sl-1-rbt-ntc",
    "slstr-l1b-nrt": "sentinel-3-sl-1-rbt-nrt",
    "slstr-l1b-ntc": "sentinel-3-sl-1-rbt-ntc",

}

SENTINEL_2_BANDS = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
]

SENTINEL_2_L2A_CLASSIFICATION_ASSETS = [
    "SCL",  # Scene Classification Layer
    "AOT",  # Aerosol Optical Thickness
    "WVP",  # Water Vapour
]

SENTINEL_2_PROCESSING_ASSETS = [
    "DATAMASK",
]

SENTINEL_2_VALID_ASSETS = (
    SENTINEL_2_BANDS
    + SENTINEL_2_L2A_CLASSIFICATION_ASSETS
    + SENTINEL_2_PROCESSING_ASSETS
)


# Minimal source assets required by the virtual/COMBINED Sentinel-2 package.
#
# Keep:
#   - all spectral bands that physically exist in L2A,
#   - SCL for quality/persistence monitoring,
#   - B10 separately from L1C (handled in service.py),
#   - one per-pixel cloud-probability raster from L2A QI_DATA.
#
# AOT/WVP are intentionally not part of the minimal COMBINED download because
# the current packaged/index/persistence workflows do not consume them.
SENTINEL_2_COMBINED_L2A_ASSETS = [
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B11",
    "B12",
    "SCL",
]

# Highest-resolution cloud-probability layer retained from L2A QI_DATA.
# The 60 m copy is intentionally not downloaded.
SENTINEL_2_CLOUD_PROBABILITY_TOKEN = "MSK_CLDPRB_20M"
SENTINEL_2_CLOUD_PROBABILITY_OUTPUT_NAME = "CLOUD_PROBABILITY"

# Which bands/assets are native (not upscaled copies) at each S2 resolution folder.
# Each band appears only once — in its native folder. The other resolution folders
# contain ESA-resampled duplicates that we skip to avoid downloading 3x the data.
SENTINEL_2_NATIVE_10M_BANDS = frozenset({
    "B02", "B03", "B04", "B08",
    "AOT", "WVP",
})
SENTINEL_2_NATIVE_20M_BANDS = frozenset({
    "B05", "B06", "B07", "B8A", "B11", "B12",
    "SCL",
})
SENTINEL_2_NATIVE_60M_BANDS = frozenset({
    "B01", "B09", "B10",
})

SENTINEL_1_POLARIZATIONS = [
    "VV",
    "VH",
    "HH",
    "HV",
]

# Sentinel-3 OLCI Level-1 EFR radiance bands.
SENTINEL_3_OLCI_L1_BANDS = [
    "OA01_RADIANCEDATA",
    "OA02_RADIANCEDATA",
    "OA03_RADIANCEDATA",
    "OA04_RADIANCEDATA",
    "OA05_RADIANCEDATA",
    "OA06_RADIANCEDATA",
    "OA07_RADIANCEDATA",
    "OA08_RADIANCEDATA",
    "OA09_RADIANCEDATA",
    "OA10_RADIANCEDATA",
    "OA11_RADIANCEDATA",
    "OA12_RADIANCEDATA",
    "OA13_RADIANCEDATA",
    "OA14_RADIANCEDATA",
    "OA15_RADIANCEDATA",
    "OA16_RADIANCEDATA",
    "OA17_RADIANCEDATA",
    "OA18_RADIANCEDATA",
    "OA19_RADIANCEDATA",
    "OA20_RADIANCEDATA",
    "OA21_RADIANCEDATA",
]

# Sentinel-3 OLCI Level-2 variables.
# Keep this permissive and extend it once you inspect actual STAC asset keys.
SENTINEL_3_OLCI_L2_ASSETS = [
    "CHL",
    "TSM",
    "OGVI",
    "IWV",
    "RC681",
    "RC709",
    "PAR",
    "WQSF",
]

# Sentinel-3 SLSTR Level-1B bands/channels.
# Exact STAC asset names may vary; parser will also inspect href/title/description.
SENTINEL_3_SLSTR_L1B_ASSETS = [
    "S1",
    "S2",
    "S3",
    "S4",
    "S5",
    "S6",
    "S7",
    "S8",
    "S9",
    "F1",
    "F2",
]