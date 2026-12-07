"""Reproduce a fixed, paired holdout on three published Vesuvius Challenge meshes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from surface_mend import np, ndimage, interpolate_patch, read_mesh, repair, valid_points

BASE = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
SAMPLES = [
    "PHerc0139/segments/20260317000000-w035_2026031718/mesh/20260317000000-on-20250728140407-9.362um.tifxyz/",
    "PHerc1667/segments/20240304141531-w013_20240304141531_flatboi/mesh/20240304141531-on-20231117161658-7.91um.tifxyz/",
    "PHerc0172/segments/20250917143559-w062_20250917143559205_flatboi/mesh/20250917143559-on-20241024131839-7.91um.tifxyz/",
]

def evaluate(root):
    records, scanned = [], []
    for index, sample in enumerate(SAMPLES,1):
        folder = root / f"segment{index}"
        folder.mkdir(parents=True,exist_ok=True)
        checksums = {}
        for name in ["x.tif","y.tif","z.tif","meta.json"]:
            path = folder / name
            if not path.exists():
                path.write_bytes(urlopen(BASE + sample + name, timeout=40).read())
            checksums[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        mesh = read_mesh(folder)
        valid = valid_points(mesh)
        interior = ndimage.minimum_filter(valid.astype(np.uint8),size=19,mode="constant") > 0
        points = np.argwhere(interior)
        rng = np.random.default_rng(20261208 + index)
        rng.shuffle(points)
        reserved = np.zeros(valid.shape,bool)
        picks = []
        for r,c in points:
            box = (slice(r-8,r+9), slice(c-8,c+9))
            if not reserved[box].any():
                picks.append((r,c))
                reserved[box]=True
            if len(picks) == 36:
                break
        for number,(r,c) in enumerate(picks):
            tile = mesh[r-8:r+9,c-8:c+9].copy()
            y,x = np.mgrid[-8:9,-8:9]
            radius = (2,3,4)[number%3]
            hole = (x*x+y*y <= radius**2)
            target = tile[hole].copy()
            tile[hole] = -1
            record = dict(scroll=sample.split("/")[0],row=int(r),column=int(c),radius=radius,cells=int(hole.sum()))
            for method in ["harmonic","thin"]:
                predicted = interpolate_patch(tile,hole,method)
                errors = np.linalg.norm(predicted-target,axis=1)
                record[method] = round(float(np.sqrt(np.mean(errors**2))),6)
            records.append(record)
        fixed, mask, holes = repair(mesh)
        assert np.array_equal(fixed[valid],mesh[valid])
        scanned.append(dict(scroll=sample.split("/")[0],url=BASE+sample,
                            source_sha256=checksums,shape=list(valid.shape),
                            observed_vertices=int(valid.sum()),filled_native_vertices=int(np.count_nonzero(mask)),
                            native_holes_filled=sum(h["decision"]=="filled" for h in holes)))
    return records, scanned

def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("cache",type=Path)
    arg.add_argument("output",type=Path)
    args=arg.parse_args()
    records, scanned = evaluate(args.cache)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"holdout.csv").open("w",newline="") as out:
        wr=csv.DictWriter(out,fieldnames=list(records[0])); wr.writeheader(); wr.writerows(records)
    for sample in scanned:
        group=[r for r in records if r["scroll"]==sample["scroll"]]
        sample["patch_count"]=len(group)
        sample["thin_wins"]=sum(r["thin"]<r["harmonic"] for r in group)
        sample["median_rmse"]={m:float(np.median([r[m] for r in group])) for m in ["thin","harmonic"]}
    (args.output/"summary.json").write_text(json.dumps(scanned,indent=2)+"\n")
    for sample in scanned:
        print(sample["scroll"],sample["patch_count"],sample["thin_wins"],sample["median_rmse"],
              sample["filled_native_vertices"],sample["native_holes_filled"])

if __name__ == "__main__":
    main()
