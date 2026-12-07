"""Conservative hole filling for a TIFXYZ papyrus surface."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu

AXES = ("x", "y", "z")
FOUR = ndimage.generate_binary_structure(2, 1)
EIGHT = ndimage.generate_binary_structure(2, 2)


def read_mesh(folder):
    images = [tifffile.imread(folder / f"{axis}.tif") for axis in AXES]
    if any(im.ndim != 2 or im.shape != images[0].shape for im in images):
        raise ValueError("x, y and z must be equally sized two-dimensional arrays")
    if any(not np.issubdtype(im.dtype, np.floating) for im in images):
        raise ValueError("Expected floating-point surface coordinates")
    return np.stack(images, axis=-1)


def valid_points(mesh):
    return np.isfinite(mesh).all(axis=-1) & (mesh >= 0).all(axis=-1)


def interpolate_patch(mesh, hole, method="thin"):
    """Minimize discrete bending energy, holding the whole collar fixed."""
    valid = valid_points(mesh) & ~hole
    ndi = ndimage.binary_dilation
    ring = ndi(hole, EIGHT, iterations=2) & ~hole
    if not np.all(valid[ring]) or np.any((hole | ring)[[0, -1], :]) or np.any((hole | ring)[:, [0, -1]]):
        raise ValueError("incomplete two-cell collar")
    points = np.argwhere(hole)
    ids = np.full(hole.shape, -1, dtype=int)
    ids[hole] = np.arange(len(points))
    directions = [((0, -1), 1), ((0, 1), 1), ((-1, 0), 1), ((1, 0), 1)]
    if method == "harmonic":
        stencils = [[((0, 0), -4), *directions]]
    elif method == "thin":
        stencils = [[((0,-1),1),((0,0),-2),((0,1),1)],
                    [((-1,0),1),((0,0),-2),((1,0),1)],
                    [((0,0),1),((1,0),-1),((0,1),-1),((1,1),1)]]
    else:
        raise ValueError("unknown interpolant")
    rows, cols, weights, rhs = [], [], [], []
    centers = np.argwhere(ndi(hole, EIGHT)) if method == "thin" else points
    for r, c in centers:
        for k, stencil in enumerate(stencils):
            active = [(r+dr,c+dc,w) for (dr,dc),w in stencil]
            if not any(hole[y,x] for y,x,_ in active):
                continue
            factor = np.sqrt(2.0) if k == 2 else 1.0
            value = np.zeros(3)
            for y,x,w in active:
                if hole[y,x]:
                    rows.append(len(rhs)); cols.append(ids[y,x]); weights.append(w*factor)
                else:
                    value -= mesh[y,x].astype(float)*w*factor
            rhs.append(value)
    a = sparse.csr_matrix((weights, (rows, cols)), shape=(len(rhs), len(points)))
    return splu((a.T @ a).tocsc()).solve(a.T @ np.array(rhs))


def repair(mesh, maximum=81):
    if not 1 <= maximum <= 1024:
        raise ValueError("max-cells must be between 1 and 1024")
    original = valid_points(mesh)
    labeled, _ = ndimage.label(~original, structure=EIGHT)
    repaired = mesh.copy()
    mask = np.zeros(original.shape, np.uint8)
    records = []
    for index, limits in enumerate(ndimage.find_objects(labeled), start=1):
        if limits is None:
            continue
        r,c = limits
        window = (slice(max(0,r.start-3), min(mesh.shape[0],r.stop+3)),
                  slice(max(0,c.start-3), min(mesh.shape[1],c.stop+3)))
        hole = labeled[window] == index
        size = int(hole.sum())
        row = dict(id=index, row=r.start, column=c.start, cells=size, decision="retained")
        if size > maximum:
            row["decision"] = "over size limit"
        else:
            try:
                fitted = interpolate_patch(mesh[window],hole)
                repaired[window][hole] = fitted
                mask[window][hole] = 255
                row["decision"] = "filled"
            except ValueError as error:
                row["decision"] = str(error)
        records.append(row)
    return repaired, mask, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--max-cells", type=int, default=81)
    args = parser.parse_args()
    metadata = json.loads((args.source/"meta.json").read_text())
    mesh = read_mesh(args.source)
    output, mask, records = repair(mesh, args.max_cells)
    args.destination.mkdir(parents=True, exist_ok=False)
    for k,axis in enumerate(AXES):
        tifffile.imwrite(args.destination/f"{axis}.tif",output[:,:,k])
    # The input's area and bounding-box statistics describe its original vertices.
    for key in ("area_vx2","area_cm2","bbox"):
        metadata.pop(key,None)
    coords = output[valid_points(output)]
    if coords.size:
        metadata["bbox"] = [coords.min(axis=0).tolist(),coords.max(axis=0).tolist()]
    metadata["uuid"] = args.destination.name.removesuffix(".tifxyz")
    (args.destination/"meta.json").write_text(json.dumps(metadata,indent=2)+"\n")
    tifffile.imwrite(args.destination/"estimated-mask.tif",mask)
    with (args.destination/"holes.csv").open("w",newline="") as out:
        wr = csv.DictWriter(out,fieldnames=["id","row","column","cells","decision"])
        wr.writeheader()
        wr.writerows(records)
    print(f"Filled {int(np.count_nonzero(mask))} vertices in {sum(x['decision']=='filled' for x in records)} holes")

if __name__ == "__main__":
    main()
