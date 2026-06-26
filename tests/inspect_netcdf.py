from __future__ import annotations

from pathlib import Path
import sys

import xarray as xr


def inspect_file(path: Path) -> None:
    print("=" * 120)
    print(path)
    print("-" * 120)

    try:
        ds = xr.open_dataset(path)
    except Exception as exc:
        print(f"FAILED TO OPEN: {exc}")
        return

    print("Dimensions:")
    for name, size in ds.sizes.items():
        print(f"  {name}: {size}")

    print("\nCoordinates:")
    for name in ds.coords:
        var = ds[name]
        print(
            f"  {name}: dims={var.dims}, "
            f"shape={var.shape}, dtype={var.dtype}"
        )

    print("\nData variables:")
    for name in ds.data_vars:
        var = ds[name]
        print(
            f"  {name}: dims={var.dims}, "
            f"shape={var.shape}, dtype={var.dtype}"
        )

    print("\nAttributes:")
    for key, value in ds.attrs.items():
        print(f"  {key}: {value}")

    ds.close()


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python scripts/inspect_netcdf.py <folder>")
        raise SystemExit(1)

    root = Path(sys.argv[1])
    files = sorted(root.rglob("*.nc"))

    if not files:
        print(f"No .nc files found under {root}")
        return

    print(f"Found {len(files)} NetCDF files under {root}")

    for path in files:
        inspect_file(path)


if __name__ == "__main__":
    main()