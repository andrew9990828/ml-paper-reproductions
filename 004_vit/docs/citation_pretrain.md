# Data citation: pretraining

## EuroSAT (RGB)

This project uses EuroSAT, a land use and land cover dataset of 27,000 labeled Sentinel-2 satellite images (64x64 RGB, 10 classes).

| | |
|---|---|
| Authors | Patrick Helber, Benjamin Bischke, Andreas Dengel, Damian Borth |
| Official release | <https://zenodo.org/records/7711810> |
| Dataset DOI | <https://doi.org/10.5281/zenodo.7711810> |
| Authors' repository | <https://github.com/phelber/EuroSAT> |
| File | `EuroSAT_RGB.zip` (94,658,721 bytes) |
| MD5 | `f46e308c4d50d4bf32fedad2d3d62f3b` |
| Retrieved | 2026-12-15 |
| License | MIT, plus the Copernicus Sentinel data terms |

## Papers

The authors ask that users of the dataset cite both papers.

> P. Helber, B. Bischke, A. Dengel and D. Borth, "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification," *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, vol. 12, no. 7, pp. 2217-2226, 2019. <https://doi.org/10.1109/JSTARS.2019.2918242>

> P. Helber, B. Bischke, A. Dengel and D. Borth, "Introducing EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification," *IGARSS 2018 - 2018 IEEE International Geoscience and Remote Sensing Symposium*, pp. 204-207, 2018. <https://doi.org/10.1109/IGARSS.2018.8519248>

```bibtex
@article{helber2019eurosat,
  title     = {{EuroSAT}: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification},
  author    = {Helber, Patrick and Bischke, Benjamin and Dengel, Andreas and Borth, Damian},
  journal   = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume    = {12},
  number    = {7},
  pages     = {2217--2226},
  year      = {2019},
  doi       = {10.1109/JSTARS.2019.2918242}
}

@inproceedings{helber2018introducing,
  title     = {Introducing {EuroSAT}: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification},
  author    = {Helber, Patrick and Bischke, Benjamin and Dengel, Andreas and Borth, Damian},
  booktitle = {IGARSS 2018 - 2018 IEEE International Geoscience and Remote Sensing Symposium},
  pages     = {204--207},
  year      = {2018},
  doi       = {10.1109/IGARSS.2018.8519248}
}
```

## Permitted use

| Use | Allowed | Condition |
|---|---|---|
| Download and train models | Yes | None beyond the terms below |
| Modify (resize, augment, split) | Yes | Use the "modified" Copernicus notice |
| Commercial use | Yes | Same terms |
| Redistribute the data | Yes | Include the MIT notice and the Copernicus notice |

Both sets of terms provide the data without warranty. The Copernicus terms also waive damage claims against the EU and the data providers, and allow access to be limited in rare cases of security concerns, third-party rights or service disruption.

This table summarizes the licenses and is not legal advice.

## Required notices

### Copernicus

> Contains modified Copernicus Sentinel data [2015-2017]

The terms require a year in this notice. EuroSAT does not publish acquisition dates, so the range is inferred from the launch of Sentinel-2A (June 2015) and the first release of the paper (2017).

Terms: [Legal notice on the use of Copernicus Sentinel Data and Service Information](https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice). The EuroSAT pages link to the same document at `sentinel.esa.int`, which did not resolve on the retrieval date.

### MIT License

Source: <https://raw.githubusercontent.com/phelber/EuroSAT/master/LICENSE>

```text
MIT License

Copyright (c) 2023 Patrick Helber

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
