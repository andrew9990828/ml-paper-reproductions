# Data citation: fine-tuning

## Mars Landmarks (Mars-Bench `mb-landmark_cls`)

This project fine-tunes on Mars-Bench `mb-landmark_cls`, a dataset of 10,815 labeled landmarks cropped from HiRISE orbital photos of Mars (227x227 grayscale, 8 classes). The pretraining data is cited in [citation_pretrain.md](citation_pretrain.md).

| | |
|---|---|
| Authors | Mirali Purohit, Bimal Gajera, Vatsal Malaviya, Irish Mehta, Kunal Kasodekar, Jacob Adler, Steven Lu, Umaa Rebbapragada, Hannah Kerner |
| Official release | <https://zenodo.org/records/15494633> |
| Dataset DOI | <https://doi.org/10.5281/zenodo.15494633> |
| File | `data.zip` (145,417,483 bytes) |
| MD5 | `92264261812ef785c456c21797fe4690` |
| Original data | HiRISE labeled data set v3.2 by Gary Doran, Emily Dunkel, Steven Lu and Kiri Wagstaff, <https://doi.org/10.5281/zenodo.4002935> |
| Retrieved | 2026-12-15 |
| License | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), for both this release and the original |

## Contents

These are the counts in the published `annotation.csv`. This project makes its own split, listed in [data/data_splits.md](../data/data_splits.md).

| Class | Train | Val | Test | Total |
|---|--:|--:|--:|--:|
| Other | 5,717 | 1,603 | 1,482 | 8,802 |
| Crater | 514 | 191 | 89 | 794 |
| Swiss cheese | 183 | 73 | 42 | 298 |
| Slope streak | 132 | 86 | 49 | 267 |
| Bright dune | 223 | 11 | 16 | 250 |
| Dark dune | 88 | 12 | 66 | 166 |
| Spider | 91 | 31 | 42 | 164 |
| Impact ejecta | 49 | 18 | 7 | 74 |
| **Total** | **6,997** | **2,025** | **1,793** | **10,815** |

The published split keeps each of the 232 source photos in a single set, but 12 pairs of photos with overlapping footprints are in different sets, so this project does not use it.

## Changes made

- Split again, keeping photos within 10 km of each other in the same set.
- Removed images with unsure matches across sets.
- Resized to 64x64 and repeated the gray channel 3 times.

Photo footprints come from the official HiRISE index, NASA/JPL/University of Arizona: <https://hirise-pds.lpl.arizona.edu/PDS/INDEX/RDRCUMINDEX.TAB>

## Papers and data

> M. Purohit, B. Gajera, V. Malaviya, I. Mehta, K. Kasodekar, J. Adler, S. Lu, U. Rebbapragada and H. Kerner, "Mars-Bench: A Benchmark for Evaluating Foundation Models for Mars Science Tasks," NeurIPS, 2025. <https://arxiv.org/abs/2510.24010>

> G. Doran, E. Dunkel, S. Lu and K. Wagstaff, "Mars orbital image (HiRISE) labeled data set version 3.2," Zenodo, 2020. <https://doi.org/10.5281/zenodo.4002935>

```bibtex
@inproceedings{purohit2025marsbench,
  title     = {Mars-Bench: A Benchmark for Evaluating Foundation Models for Mars Science Tasks},
  author    = {Purohit, Mirali and Gajera, Bimal and Malaviya, Vatsal and Mehta, Irish and Kasodekar, Kunal and Adler, Jacob and Lu, Steven and Rebbapragada, Umaa and Kerner, Hannah},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025},
  url       = {https://arxiv.org/abs/2510.24010}
}

@misc{doran2020hirise,
  title     = {Mars orbital image ({HiRISE}) labeled data set version 3.2},
  author    = {Doran, Gary and Dunkel, Emily and Lu, Steven and Wagstaff, Kiri},
  publisher = {Zenodo},
  year      = {2020},
  doi       = {10.5281/zenodo.4002935}
}
```

## Permitted use

| Use | Allowed | Condition |
|---|---|---|
| Download and train models | Yes | Attribution when shared |
| Modify (resize, augment, split) | Yes | State the changes when shared |
| Commercial use | Yes | Same terms |
| Redistribute the data | Yes | Include the notice below |

The license provides the data without warranty. This table summarizes the license and is not legal advice.

## Required notice

> Mars-Bench mb-landmark_cls by Purohit et al., derived from the HiRISE labeled data set v3.2 by Doran et al., licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). State any changes made.
