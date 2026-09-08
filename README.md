

# Unified Representation Learning for Spatial Multi-omics

This repository includes scripts and Jupyter notebooks for SpaAlign, which are necessary to reproduce the benchmarking results presented in the paper. Each notebook contains the corresponding experimental data, and all results can be regenerated using the provided scripts for the different methods. For more details, refer to the original repository: [SpaAlign tutorial](https://github.com/Yhaokaf/SpaAlign/tree/master/tutorial)

![SpaAlign](/SpaAlign.png)

**Table of Contents**

* [Datasets](#Datasets)
* [Installation](#Installation)
* [Tutorials](#Tutorials)

## Datasets


We provide easy access to the used datasets in the [Zenodo](https://zenodo.org/records/20250508).



## Installation

To reproduce **SpaAlign**, we suggest first creating a conda environment by:

~~~shell
conda create -n SpaAlign python=3.8
conda activate SpaAlign
~~~

Then clone the SpaAlign repository:

```shell
git clone https://github.com/VitaIntelli-CQU/SpaAlign.git
cd SpaAlign
```

and then install the required packages below:

```shell
pip install -r requirements.txt
```

## Tutorials

We provide tutorials for SpaAlign applications.

### Tutorial 1: Simulation data

[simulation.ipynb.](https://github.com/VitaIntelli-CQU/SpaAlign/blob/master/tutorial/Tutorial1_simulation.ipynb)

### Tutorial 2: Human lymph node data

[HLN.ipynb](https://github.com/VitaIntelli-CQU/SpaAlign/blob/master/tutorial/Tutorial2_HLN.ipynb).

### Tutorial 3: Mouse Brain data 

[Mouse_brain.ipynb](https://github.com/VitaIntelli-CQU/SpaAlign/blob/master/tutorial/Tutorial3_Mouse_brain.ipynb).

### Tutorial 4: Human tonsil data

[Tonsil.ipynb](https://github.com/VitaIntelli-CQU/SpaAlign/blob/master/tutorial/Tutorial4_Tonsil.ipynb).

## Citation

If you find our code useful, please consider citing our work:

```bibtex
@article{li2026unified,
  title={Unified representation learning for spatial multi-omics},
  author={Li, Haoxuan and Wan, Sijie and Zhang, Hongyu and Wang, Zheng and Zeng, Yuansong},
  journal={Bioinformatics},
  volume={42},
  number={9},
  pages={btag629},
  year={2026},
  publisher={Oxford University Press}
}
```
