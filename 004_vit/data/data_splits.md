# Data splits

Counts after removing every image that might have been in two sets. Percentages are of the images kept. Removed images are still in the raw folders.

| Use | Dataset | Original | Left out | Train | Val | Test |
|---|---|--:|--:|--:|--:|--:|
| Pretraining | EuroSAT RGB | 27,000 | 1,971 | 20,269 | 2,380 | 2,380 |
| Fine-tuning | Mars Landmarks | 10,815 | 139 | 8,545 | 1,069 | 1,062 |

Every `.pt` file holds `images` (uint8, `[N, 3, 64, 64]`), `labels` (int64, `[N]`), `classes` (label ID to name) and `files` (source paths). Images are not normalized yet.

## Pretraining: EuroSAT

- The split files are `pretraining/data_sets/train.pt`, `pretraining/data_sets/val.pt` and `pretraining/data_sets/test.pt`.
- The removal log is `pretraining/data_sets/removed.csv`.
- Method: random 80/10/10 per label with known overlapping images kept together, then both sides of every unsure cross-set pair removed.
- Source and license: [citation_pretrain.md](../docs/citation_pretrain.md)

### Final split

| ID | Label | Train | Val | Test | Kept | Train % | Val % | Test % |
|--:|---|--:|--:|--:|--:|--:|--:|--:|
| 0 | AnnualCrop | 2,054 | 202 | 197 | 2,453 | 83.73 | 8.23 | 8.03 |
| 1 | Forest | 2,387 | 296 | 297 | 2,980 | 80.10 | 9.93 | 9.97 |
| 2 | HerbaceousVegetation | 2,400 | 298 | 298 | 2,996 | 80.11 | 9.95 | 9.95 |
| 3 | Highway | 1,912 | 231 | 227 | 2,370 | 80.68 | 9.75 | 9.58 |
| 4 | Industrial | 1,989 | 243 | 246 | 2,478 | 80.27 | 9.81 | 9.93 |
| 5 | Pasture | 1,578 | 195 | 194 | 1,967 | 80.22 | 9.91 | 9.86 |
| 6 | PermanentCrop | 1,979 | 238 | 237 | 2,454 | 80.64 | 9.70 | 9.66 |
| 7 | Residential | 2,394 | 296 | 297 | 2,987 | 80.15 | 9.91 | 9.94 |
| 8 | River | 1,910 | 227 | 208 | 2,345 | 81.45 | 9.68 | 8.87 |
| 9 | SeaLake | 1,666 | 154 | 179 | 1,999 | 83.34 | 7.70 | 8.95 |
| | **Total** | **20,269** | **2,380** | **2,380** | **25,029** | **80.98** | **9.51** | **9.51** |

### Left out

| ID | Label | Original | From train | From val | From test | Total out | % out |
|--:|---|--:|--:|--:|--:|--:|--:|
| 0 | AnnualCrop | 3,000 | 346 | 98 | 103 | 547 | 18.23 |
| 1 | Forest | 3,000 | 13 | 4 | 3 | 20 | 0.67 |
| 2 | HerbaceousVegetation | 3,000 | 0 | 2 | 2 | 4 | 0.13 |
| 3 | Highway | 2,500 | 88 | 19 | 23 | 130 | 5.20 |
| 4 | Industrial | 2,500 | 11 | 7 | 4 | 22 | 0.88 |
| 5 | Pasture | 2,000 | 22 | 5 | 6 | 33 | 1.65 |
| 6 | PermanentCrop | 2,500 | 21 | 12 | 13 | 46 | 1.84 |
| 7 | Residential | 3,000 | 6 | 4 | 3 | 13 | 0.43 |
| 8 | River | 2,500 | 90 | 23 | 42 | 155 | 6.20 |
| 9 | SeaLake | 3,000 | 734 | 146 | 121 | 1,001 | 33.37 |
| | **Total** | **27,000** | **1,331** | **320** | **320** | **1,971** | **7.30** |

## Fine-tuning: Mars Landmarks

- Files: `fine_tuning/data_sets/train.pt`, `fine_tuning/data_sets/val.pt`, `fine_tuning/data_sets/test.pt`
- Removal log: `fine_tuning/data_sets/removed.csv`
- Method: whole sites (photos with footprints within 10 km) assigned as close to 80/10/10 per label as possible, then both sides of every unsure cross-set pair removed. Sites cannot be cut, so rare labels are further from 80/10/10.
- The published split is not used, because it has photos of the same ground in different sets. The `train/`, `val/` and `test/` folders in `fine_tuning/raw` are that published split, so do not train from them.
- Processing: resized from 227x227 to 64x64, gray channel repeated 3 times.
- Source and license: [citation.md](../docs/citation.md)

### Final split

| ID | Label | Train | Val | Test | Kept | Train % | Val % | Test % |
|--:|---|--:|--:|--:|--:|--:|--:|--:|
| 0 | Other | 6,957 | 864 | 878 | 8,699 | 79.97 | 9.93 | 10.09 |
| 1 | Crater | 622 | 78 | 79 | 779 | 79.85 | 10.01 | 10.14 |
| 2 | Dark Dune | 132 | 15 | 16 | 163 | 80.98 | 9.20 | 9.82 |
| 3 | Slope Streak | 211 | 27 | 25 | 263 | 80.23 | 10.27 | 9.51 |
| 4 | Bright Dune | 198 | 36 | 15 | 249 | 79.52 | 14.46 | 6.02 |
| 5 | Impact Ejecta | 58 | 7 | 8 | 73 | 79.45 | 9.59 | 10.96 |
| 6 | Swiss Cheese | 230 | 29 | 29 | 288 | 79.86 | 10.07 | 10.07 |
| 7 | Spider | 137 | 13 | 12 | 162 | 84.57 | 8.02 | 7.41 |
| | **Total** | **8,545** | **1,069** | **1,062** | **10,676** | **80.04** | **10.01** | **9.95** |

### Left out

| ID | Label | Original | From train | From val | From test | Total out | % out |
|--:|---|--:|--:|--:|--:|--:|--:|
| 0 | Other | 8,802 | 74 | 17 | 12 | 103 | 1.17 |
| 1 | Crater | 794 | 13 | 1 | 1 | 15 | 1.89 |
| 2 | Dark Dune | 166 | 1 | 1 | 1 | 3 | 1.81 |
| 3 | Slope Streak | 267 | 2 | 1 | 1 | 4 | 1.50 |
| 4 | Bright Dune | 250 | 0 | 1 | 0 | 1 | 0.40 |
| 5 | Impact Ejecta | 74 | 1 | 0 | 0 | 1 | 1.35 |
| 6 | Swiss Cheese | 298 | 8 | 1 | 1 | 10 | 3.36 |
| 7 | Spider | 164 | 1 | 0 | 1 | 2 | 1.22 |
| | **Total** | **10,815** | **100** | **22** | **17** | **139** | **1.29** |

## Proof of separation

| Check (train/val, train/test, val/test) | EuroSAT | Mars |
|---|--:|--:|
| Shared files | 0, 0, 0 | 0, 0, 0 |
| Shared identical images | 0, 0, 0 | 0, 0, 0 |
| Unsure pairs found by `compare_splits.py --check` | 0, 0, 0 | 0, 0, 0 |

| Known same-ground pairs | Pairs | Crossing sets |
|---|--:|--:|
| EuroSAT overlapping images | 260 | 0 |
| Mars photos within 10 km | 57 | 0 |

To repeat the check from the project root (needs the GPU, changes nothing):

```powershell
python scripts/setup/compare_splits.py --check --folder data/pretraining/data_sets
python scripts/setup/compare_splits.py --check --folder data/fine_tuning/data_sets
```

Limit: these checks cover detectable overlap. EuroSAT has no coordinates in its RGB files, so neighboring ground that does not overlap can still be in different sets.
