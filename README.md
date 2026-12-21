# GBRS-MGFS

**Granular Bubble Rough Set-based Multigranularity Group Feature Selection** for hybrid time series classification.

Changchun He, Xin Huo, Baohan Mi, and Chentao Liu. *IEEE Transactions on Industrial Informatics*, 2026, Early Access. [Paper](https://doi.org/10.1109/TII.2026.3729953)

## Method

1. Multidomain dilation mapping generates time, frequency and time–frequency representations. The default extractors combine MultiRocket convolution features and RDST shapelet features.
2. Correlation-based feature grouping and granular bubble rough set purity produce reduced feature views at three granularities.
3. The Stable Mountains ensemble exchanges features between views. Six ridge classifiers fit on the views before and after exchange and combine their predictions by hard voting.

This repository provides an accelerated implementation of GBRS-MGFS.

## Repository files

| File | Purpose |
| --- | --- |
| [GBRS-MGFS.ipynb](GBRS-MGFS.ipynb) | `GBRSMGFSClassifier` and an ArrowHead classification example. |
| [GBRS-MGFS_Feature_Selection.ipynb](GBRS-MGFS_Feature_Selection.ipynb) | Standalone feature selection example on the Wine dataset. |
| [feature_selection.py](feature_selection.py) | `GranularFeatureSelector` shared by both notebooks. |
| [_dilated_shapelet_transform_hcc.py](_dilated_shapelet_transform_hcc.py) | Local RDST adapter for the external dilation mappings. |
| [requirements.txt](requirements.txt) | Pinned dependencies. |

## Quick start

Clone the repository and install the dependencies in the Python 3.10 environment used by Jupyter. Keep the Python modules beside the notebooks.

~~~bash
git clone https://github.com/CCHe64/GBRS-MGFS.git
cd GBRS-MGFS
python -m pip install notebook -r requirements.txt
jupyter notebook GBRS-MGFS.ipynb
~~~

- **Classification.** Run the notebook in order to fit on the predefined ArrowHead training split with `random_state=0` and print test accuracy. The defaults use a 40,000-feature budget, maximum granular bubble sizes of `(2, 5, 8)`, and six rounds of feature exchange. Supply finite, equal-length univariate input as `(n_cases, 1, n_timepoints)` or `(n_cases, n_timepoints)` for another dataset.
- **Feature selection.** Open `GBRS-MGFS_Feature_Selection.ipynb` for the stratified Wine example. The selector fits on training rows and applies the learned columns to both splits. `selected_indices_` gives the original column indices at each granularity, and `transform_views()` returns the reduced matrices.

## Benchmark results

The figure compares GBRS-MGFS with statistical learning-based classifiers on 85 UCR datasets.

![Critical difference diagram comparing GBRS-MGFS with statistical learning-based classifiers on 85 UCR datasets](https://github.com/user-attachments/assets/851a0400-27c6-4aa9-805e-f2aa49da1a0a)

## Citation

~~~bibtex
@article{he2026gbrsmgfs,
  author  = {He, Changchun and Huo, Xin and Mi, Baohan and Liu, Chentao},
  title   = {Multigranularity Group Feature Selection via Granular Bubble Rough Set for Time Series Classification},
  journal = {IEEE Transactions on Industrial Informatics},
  year    = {2026},
  note    = {Early Access},
  doi     = {10.1109/TII.2026.3729953}
}
~~~

## Attribution

The local RDST adapter is based on the aeon v0.8.1 implementation. Its default branch fixes the internal dilation to one so the classifier can supply its own external dilation mappings. [Upstream source](https://github.com/aeon-toolkit/aeon/blob/v0.8.1/aeon/transformations/collection/shapelet_based/_dilated_shapelet_transform.py) · [Upstream BSD 3-Clause license](LICENSES/aeon-BSD-3-Clause.txt)
