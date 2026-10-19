"""Offline S3 TIFF writer benchmark and exact package comparison.

Examples (from the repository root):
    python tools/benchmark_s3_writer.py --output-dir output/s3_writer_benchmark
    python tools/benchmark_s3_writer.py --source "path/to/measurements.tif"
    python tools/benchmark_s3_writer.py --compare "old.tif" "new.tif"

Benchmarking uses only a bounded, in-memory 21-band sample. It does not query
CDSE, reproject, or overwrite the input package. Timings include close/flush.
--compare streams every pixel of two complete packages without reprojection.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from stac.s3_tiff_writer import make_s3_writer_profile


@contextmanager
def environment(values: dict[str, str]) -> Iterator[None]:
    before = {name: os.environ.get(name) for name in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def windows(width: int, height: int, size: int = 512):
    for row in range(0, height, size):
        for col in range(0, width, size):
            yield Window(col, row, min(size,width-col), min(size,height-row))


def compare_packages(left: Path, right: Path) -> dict[str, Any]:
    """Compare decoded values/masks exactly. Different storage bytes are OK."""
    if not left.is_file() or not right.is_file():
        raise FileNotFoundError("Both --compare paths must be existing TIFF files.")
    started=time.perf_counter()
    with rasterio.open(left) as a, rasterio.open(right) as b:
        attrs=("crs","transform","width","height","count","dtypes","nodata","descriptions","scales","offsets","units")
        checks={name: getattr(a,name)==getattr(b,name) for name in attrs}
        result: dict[str,Any]={
            "left":str(left.resolve()),"right":str(right.resolve()),
            "header_checks":checks,"header_match":all(checks.values()),
            "left_bytes":left.stat().st_size,"right_bytes":right.stat().st_size,
            "storage":{"left":a.profile.get("interleave"),"right":b.profile.get("interleave")},
        }
        if not result["header_match"]:
            result.update(pixel_comparison="not run: header mismatch",exact_match=False)
            return result
        rows=[]
        for band in a.indexes:
            mismatched_values=0; mismatched_masks=0; max_diff=0.0
            for window in windows(a.width,a.height):
                x=a.read(band,window=window); y=b.read(band,window=window)
                # Float32 bit comparison also catches signed-zero differences.
                if x.dtype==np.dtype("float32"):
                    bad=x.view("uint32")!=y.view("uint32")
                else:
                    bad=~((x==y) | (np.isnan(x)&np.isnan(y))) if np.issubdtype(x.dtype,np.floating) else x!=y
                mismatched_values+=int(np.count_nonzero(bad))
                mx=a.read_masks(band,window=window);my=b.read_masks(band,window=window)
                mismatched_masks+=int(np.count_nonzero(mx!=my))
                finite=np.isfinite(x)&np.isfinite(y)&(mx!=0)&(my!=0)
                if np.any(finite):
                    max_diff=max(max_diff,float(np.max(np.abs(x[finite].astype("float64")-y[finite].astype("float64")))))
            row={"band":band,"name":a.descriptions[band-1],"mismatched_value_pixels":mismatched_values,
                 "mismatched_mask_pixels":mismatched_masks,"max_abs_valid_difference":max_diff}
            rows.append(row)
            print(f"Band {band:02d}/{a.count}: values differ={mismatched_values}, masks differ={mismatched_masks}",flush=True)
        result.update(bands=rows,exact_match=all(r["mismatched_value_pixels"]==0 and r["mismatched_mask_pixels"]==0 for r in rows))
    result["wall_seconds"]=time.perf_counter()-started
    return result


def load_sample(args):
    if args.size<32 or args.size>1536:
        raise ValueError("--size must be 32..1536 (bounded sample memory).")
    names=[f"Oa{i:02d}_radiance" for i in range(1,22)]
    if args.source:
        with rasterio.open(args.source) as src:
            if src.count!=21 or any(v!="float32" for v in src.dtypes) or src.nodata!=-9999.0:
                raise ValueError("--source must be a 21-band float32 OLCI package with NoData=-9999.")
            width=min(args.size,src.width);height=min(args.size,src.height)
            col=(src.width-width)//2 if args.col is None else args.col
            row=(src.height-height)//2 if args.row is None else args.row
            if row<0 or col<0 or row+height>src.height or col+width>src.width:
                raise ValueError("Requested sample window is outside the source.")
            window=Window(col,row,width,height)
            data=src.read(window=window)
            grid={"width":width,"height":height,"crs":src.crs,"transform":src.window_transform(window)}
            names=[name or names[i] for i,name in enumerate(src.descriptions)]
            source={"kind":"existing_tiff_window","path":str(Path(args.source).resolve()),
                    "window":[col,row,width,height]}
    else:
        size=args.size
        rng=np.random.default_rng(391)
        coarse=(size+31)//32
        data=np.empty((21,size,size),dtype="float32")
        for index in range(21):
            native=rng.uniform(0,100,(coarse,coarse)).astype("float32")
            data[index]=native.repeat(32,axis=0).repeat(32,axis=1)[:size,:size]
        data[:,:32,:32]=-9999.0
        grid={"width":size,"height":size,"crs":rasterio.crs.CRS.from_epsg(32635),
              "transform":rasterio.transform.from_origin(200003.25,3912345.75,10,10)}
        source={"kind":"synthetic_repeated_float32","seed":391}
    source["sample_bytes"]=data.nbytes
    source["band1_valid_fraction"]=float(np.mean(np.isfinite(data[0])&(data[0]!=-9999.0)))
    if source["band1_valid_fraction"]<0.01:
        print("WARNING: sample is almost entirely NoData; choose another --row / --col.",flush=True)
    return data,grid,names,source


def run_write(path, data, grid, names, mode, threads, cache_mb):
    with environment({"STAC_S3_WRITER_MODE":mode,"STAC_S3_COMPRESSION_THREADS":str(threads),
                      "STAC_S3_TILE_SIZE":"256","STAC_S3_DEFLATE_LEVEL":"6"}):
        profile,storage=make_s3_writer_profile(grid)
    opened=0.0; write_times=[]; closed=0.0
    started=time.perf_counter()
    with rasterio.Env(GDAL_CACHEMAX=cache_mb*1024**2,GDAL_NUM_THREADS="1"):
        t=time.perf_counter();dst=rasterio.open(path,"w",**profile);opened=time.perf_counter()-t
        try:
            for index in range(21):
                t=time.perf_counter();dst.write(data[index],index+1);write_times.append(time.perf_counter()-t)
                dst.set_band_description(index+1,names[index])
        finally:
            t=time.perf_counter();dst.close();closed=time.perf_counter()-t
    total=time.perf_counter()-started
    # Validation is outside the timed region. The source is already in memory.
    with rasterio.open(path) as check:
        assert check.crs==grid["crs"] and check.transform==grid["transform"]
        assert check.descriptions==tuple(names) and check.count==21
        for index in range(21):
            got=check.read(index+1)
            if not np.array_equal(got.view("uint32"),data[index].view("uint32")):
                raise AssertionError(f"Decoded values differ in {path}, band {index+1}.")
            expected_mask=np.where(data[index]==-9999.0,0,255).astype("uint8")
            if not np.array_equal(check.read_masks(index+1),expected_mask):
                raise AssertionError(f"NoData mask differs in {path}, band {index+1}.")
    return {"mode":mode,"storage":storage,"open_seconds":opened,"write_seconds":sum(write_times),
            "close_seconds":closed,"total_writer_seconds":total,"bytes":path.stat().st_size,
            "exact_sample_values_and_masks":True,"output":str(path),"band_write_seconds":write_times}


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source",type=Path,help="Read a window from an existing OLCI TIFF; no downloads.")
    p.add_argument("--compare",nargs=2,type=Path,metavar=("OLD_TIF","NEW_TIF"))
    p.add_argument("--output-dir",type=Path,default=Path("output/s3_writer_benchmark"))
    p.add_argument("--size",type=int,default=1024,help="Square sample size, maximum 1536.")
    p.add_argument("--row",type=int);p.add_argument("--col",type=int)
    p.add_argument("--cache-mb",type=int,default=8,help="Controlled GDAL cache, default 8 MiB; use 64 for another trial.")
    p.add_argument("--repeat",type=int,default=2)
    p.add_argument("--threads",type=int,default=2,help="GDAL compression workers for the third case.")
    p.add_argument("--keep-files",action="store_true",help="Retain benchmark TIFFs after checking; default deletes only generated TIFFs.")
    args=p.parse_args()
    if args.cache_mb<1 or not 1<=args.repeat<=10 or not 1<=args.threads<=64:
        p.error("--cache-mb >=1, --repeat 1..10, --threads 1..64 required.")
    if args.compare and args.source:
        p.error("Use --source or --compare, not both.")
    run=args.output_dir/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8])
    run.mkdir(parents=True,exist_ok=False)
    if args.compare:
        result=compare_packages(*args.compare)
        report=run/"comparison.json";report.write_text(json.dumps(result,indent=2),encoding="utf-8")
        print("Exact decoded match:",result["exact_match"])
        print("Report:",report.resolve())
        return 0 if result["exact_match"] else 2
    data,grid,names,source=load_sample(args)
    cases=[("old_pixel","legacy",1),("band_only","band",1),("band_threads","band",args.threads)]
    results=[]
    for repeat in range(args.repeat):
        for label,mode,threads in (cases if repeat%2==0 else list(reversed(cases))):
            target=run/f"{label}_{repeat+1}.tif"
            print(f"Writing {label}, repeat {repeat+1}/{args.repeat}...",flush=True)
            result=run_write(target,data,grid,names,mode,threads,args.cache_mb)
            result.update(case=label,repeat=repeat+1);results.append(result)
            print(f"  open + write + close: {result['total_writer_seconds']:.3f} s | "
                  f"{result['bytes']/1024**2:.2f} MiB | exact sample: True",flush=True)
            if not args.keep_files:
                target.unlink()
    medians={label:statistics.median(r["total_writer_seconds"] for r in results if r["case"]==label) for label,_,_ in cases}
    report={"environment":{"python":sys.version,"platform":platform.platform(),"rasterio":rasterio.__version__,
                           "gdal":rasterio.__gdal_version__,"numpy":np.__version__},
            "source":source,"cache_mb":args.cache_mb,"tile_size":256,"compression":"DEFLATE", "level":6,
            "sample_shape":list(data.shape),"results":results,"median_seconds":medians,
            "tiffs_retained":args.keep_files,
            "note":"Bounded writer-only benchmark, includes close; excludes sample preparation and validation. "
                   "Not a CDSE acquisition or a prediction of full-Crete runtime. Low-cache conditions intentionally expose layout mismatch."}
    dest=run/"benchmark.json";dest.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("\nMedian writer times (open + write + close):")
    for label,value in medians.items():
        print(f"  {label:16s}: {value:.3f} s")
    print("Report:",dest.resolve())
    return 0


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (OSError,ValueError,AssertionError) as exc:
        print(f"ERROR: {exc}",file=sys.stderr)
        raise SystemExit(1)
