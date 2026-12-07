# Surface Mend

Surface Mend restores small, fully enclosed gaps in the coordinate mesh of a virtually unwrapped papyrus sheet. It writes a separate TIFXYZ segment and a mask identifying every estimated vertex. A rendering pipeline can use the repaired geometry to sample CT voxels where the original mesh had no sampling positions.

![Paired errors on 108 withheld regions across three Vesuvius Challenge scrolls](results/paired-errors.png)

## Try it

Use Python 3.12 and a new output folder. The input needs same-sized floating-point `x.tif`, `y.tif` and `z.tif` coordinate maps and a `meta.json`. Install the dependencies and run:

```sh
python -m pip install -r requirements.txt
python surface_mend.py my-segment.tifxyz my-segment-mended.tifxyz --max-cells 81
```

The output's three coordinate maps retain the input grid spacing and measured vertices. Inspect `estimated-mask.tif` (255 = estimated, 0 = untouched) alongside the original CT before using a fill. `holes.csv` records the upper-left grid index, size and decision for each missing component. The CLI requires a new destination and never writes into the source. It does not propagate auxiliary labels or render layers.

## How it works

A missing vertex has a non-finite or negative scan coordinate. Each 8-connected missing component is inspected independently. Fitting requires two complete rows of measured neighbors all around the hole. Open boundaries and nearby missing components stay untouched. The default size limit is 81 grid samples, **not** 81 scan voxels. The coordinates are measured in scan voxels, and the physical spacing between grid samples depends on the original segment.

For each accepted patch, a sparse least-squares solver fits three coordinate channels at once by minimizing squared horizontal and vertical second differences plus twice the squared mixed difference. The neighboring positions stay fixed. A harmonic fill smooths slope changes by averaging neighbors; on a bent sheet this can flatten the missing section. The second-difference objective continues the slope from both sides. The method requires no model training.

## Accuracy on published meshes

| Source scroll | Withheld patches | Median harmonic RMSE | Median Surface Mend RMSE | Patches improved |
| --- | ---: | ---: | ---: | ---: |
| PHerc. 139 | 36 | 1.88 | 1.03 | 33 |
| PHerc. 1667 | 36 | 3.53 | 1.96 | 29 |
| PHerc. 172 | 36 | 2.10 | 1.01 | 33 |

RMSE is the root mean square 3D Euclidean displacement in scan voxels, computed separately for each patch. A fixed seed selected 36 nonoverlapping regions per mesh with a complete 19×19 neighborhood. Discs with radii 2, 3 and 4 grid samples were withheld in rotation. Both methods received the same coordinates and missing masks. The reference is the published mesh rather than an independent tracing of the physical sheet. The solver improved 95 of 108 patches. Inspect the other 13 in the [per-patch results](results/holdout.csv).

On the three unmodified meshes, the default gate filled two native holes on PHerc. 1667 (five vertices), one on PHerc. 172 (one vertex), and none on PHerc. 139. Those six vertices have no measured reference. Local curvature alone cannot establish that an estimate follows the physical sheet at a tear, fold, or tracing error. Inspect the matching CT cross-sections and mask every estimate in downstream analyses that require observed geometry. No ink recovery or previously unread text is claimed.

## Reproduce

```sh
python -m unittest -v
python benchmark.py cache results-reproduced
python surface_mend.py cache/segment2 example-mended.tifxyz
```

The benchmark fetches three small published meshes directly from the [Vesuvius Challenge data repository](https://scrollprize.org/data). It produces a CSV plus a JSON manifest recording exact source URLs, dimensions and SHA-256 hashes. The [reference manifest](results/summary.json) ties each measurement to its source. The MIT license covers the software. The upstream scan and mesh data retain their [own terms](https://dl.ash2txt.org/LICENSE.txt). Raw meshes are downloaded only when reproducing the benchmark.

This independent project was commissioned by Daegyeom Hwang. OpenAI Codex designed and implemented the tool, ran the experiments, and prepared the documentation. It has no affiliation with the Vesuvius Challenge team.
