<div align="center">

# E-M3RF: An Equivariant Multimodal 3D Re-assembly Framework

### ✨ ECCV 2026 ✨

**Adeela Islam¹ ², Stefano Fiorini¹, Manuel Lecha¹ ², Theodore Tsesmelis¹,**<br>
**Stuart James³, Pietro Morerio¹, Alessio Del Bue¹**

*¹ Istituto Italiano di Tecnologia · ² University of Genoa · ³ Durham University*

[![ECCV](https://img.shields.io/badge/ECCV-2026-purple.svg)](https://eccv.ecva.net/virtual/2026/poster/4467)
[![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://em3rf.github.io/)
[![Paper](https://img.shields.io/badge/Paper-Springer-blue.svg)](https://link.springer.com/chapter/10.1007/978-3-032-37092-1_38)
[![arXiv](https://img.shields.io/badge/arXiv-2511.21422-b31b1b.svg)](https://arxiv.org/abs/2511.21422)
[![Code](https://img.shields.io/badge/Code-Released-orange.svg)](https://github.com/em3rf/em3rf)

**Official implementation of E-M3RF**

<p align="center">
  <a href="#installation"><img src="https://img.shields.io/badge/🛠️_Installation-DCE8F5?style=flat-square&labelColor=DCE8F5" alt="Installation"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/⚡_Quick_Start-FCE8B2?style=flat-square" alt="Quick Start"></a>
  <a href="#downloads"><img src="https://img.shields.io/badge/📥_Downloads-D5EDDA?style=flat-square" alt="Downloads"></a>
  <a href="#data-preparation"><img src="https://img.shields.io/badge/📦_Data-F5DFCC?style=flat-square" alt="Data"></a>
  <a href="#evaluation"><img src="https://img.shields.io/badge/🚀_Evaluation-DCD6F7?style=flat-square" alt="Evaluation"></a>
  <a href="#training"><img src="https://img.shields.io/badge/🧠_Training-F5D5E0?style=flat-square" alt="Training"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/📜_Citation-E5E7EB?style=flat-square" alt="Citation"></a>
</p>

<br>

<img src="assets/pipeline.png" alt="E-M3RF Method Overview" width="95%"/>

<p><em>E-M3RF combines a rotation-equivariant geometry encoder with a color encoder to predict spatial transformations via SE(3) flow matching.</em></p>

</div>

---

## 📢 News

- 🎉 Official E-M3RF code released!
- 🤗 Pretrained RePAIR checkpoint and preprocessed dataset available on Hugging Face.
- 📄 Published at **ECCV 2026** — [Springer](https://link.springer.com/chapter/10.1007/978-3-032-37092-1_38) · [arXiv](https://arxiv.org/abs/2511.21422).

## 📖 Overview

**E-M3RF** is an equivariant multimodal framework for 3D object re-assembly that integrates geometric and appearance information to reconstruct fragmented objects. Our approach combines rotation-equivariant geometric representations with color-aware features and flow matching on SE(3) to predict the rigid transformations required to reassemble individual fragments.

| Component | Role |
| :--- | :--- |
| Rotation-equivariant geometry encoder | Learns rotation-aware geometric representations |
| Color encoder | Extracts complementary appearance information |
| Multimodal feature learning | Integrates geometry and color |
| SE(3) flow matching | Predicts rigid transformations |

Visit our [project page](https://em3rf.github.io/) or read the [paper](https://link.springer.com/chapter/10.1007/978-3-032-37092-1_38) for more details.

<a name="installation"></a>
## 🛠️ Installation

**Prerequisites:** [uv](https://docs.astral.sh/uv/getting-started/installation/), Python 3.11.13, and a CUDA-capable NVIDIA GPU with compatible drivers.

From the repository root, set up and activate the environment:

```bash
uv python install 3.11.13
bash scripts/setup.sh
source .venv/bin/activate
```

### Verify PyTorch and CUDA installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Not available')"
```

> [!NOTE]
> Run all subsequent commands from the repository root with the virtual environment activated.

<a name="quick-start"></a>
## ⚡ Quick Start

Evaluate E-M3RF on RePAIR using the released checkpoint and preprocessed dataset — no training or manual data preparation required.

<a name="downloads"></a>
### 📥 Pretrained Model & Data

| Resource | Filename | Download |
| :--- | :--- | :---: |
| Pretrained RePAIR model | `em3rf_repair.pth` | [🤗 Hugging Face](https://huggingface.co/adeeislam/E-M3RF/blob/main/em3rf_repair.pth) |
| Preprocessed RePAIR dataset | `repair.hdf5` | [🤗 Hugging Face](https://huggingface.co/datasets/adeeislam/E-M3RF-data/blob/main/repair.hdf5) |

**1. Download the checkpoint and dataset**

```bash
mkdir -p checkpoints datasets

wget -O checkpoints/em3rf_repair.pth \
    https://huggingface.co/adeeislam/E-M3RF/resolve/main/em3rf_repair.pth

wget -O datasets/repair.hdf5 \
    https://huggingface.co/datasets/adeeislam/E-M3RF-data/resolve/main/repair.hdf5
```

**2. Run evaluation**

```bash
bash scripts/run.sh eval repair \
    datasets/repair.hdf5 \
    checkpoints/em3rf_repair.pth \
    experiment_name=em3rf_repair
```

### Expected directory structure

```text
E-M3RF/
├── assets/
│   └── pipeline.png
├── checkpoints/
│   └── em3rf_repair.pth
├── datasets/
│   └── repair.hdf5
├── em3rf/
├── scripts/
│   ├── setup.sh
│   └── run.sh
├── prepare_repair.py
├── prepare_data.py
├── app.py
├── checkpoint.py
├── eval.py
├── requirements.txt
├── train.py
└── README.md
```
<a name="data-preparation"></a>
## 📦 Data Preparation

Skip RePAIR preparation if you downloaded the preprocessed dataset in Quick Start.

```bash
mkdir -p datasets
```

### RePAIR

Prepare the fragment meshes and corresponding textures:

```bash
python prepare_repair.py \
    /path/to/repair_meshes \
    datasets/repair.hdf5 \
    --textures /path/to/repair_texture
```

### Breaking Bad — Everyday

```bash
python prepare_data.py \
    /path/to/BreakingBad/everyday \
    datasets/breaking_bad_vol.hdf5 \
    --category everyday --extension ply
```

Replace the placeholder paths with the actual locations of your raw data.

<a name="evaluation"></a>
## 🚀 Evaluation

### RePAIR

```bash
DATA="/full/path/to/repair.hdf5"

bash scripts/run.sh eval repair \
    "$DATA" \
    checkpoints/em3rf_repair.pth \
    experiment_name=em3rf_repair
```

### Breaking Bad — Everyday

```bash
BB_DATA="/full/path/to/breaking_bad_vol.hdf5"

bash scripts/run.sh eval breaking_bad \
    "$BB_DATA" \
    checkpoints/everyday.pth \
    experiment_name=breaking_bad_everyday
```

<a name="training"></a>
## 🧠 Training

Training consists of two stages: **pretraining → training**. Both stages use the unified `scripts/run.sh` interface.

### RePAIR

**Stage 1 — Pretraining**

```bash
DATA="/full/path/to/repair.hdf5"
bash scripts/run.sh pretrain repair "$DATA"
```

**Stage 2 — Training**

```bash
DATA="/full/path/to/repair.hdf5"
bash scripts/run.sh train repair \
    "$DATA" \
    output/repair_pretrain/last.ckpt
```

### Breaking Bad — Everyday

**Stage 1 — Pretraining**

```bash
BB_DATA="/full/path/to/breaking_bad_vol.hdf5"
bash scripts/run.sh pretrain breaking_bad "$BB_DATA"
```

**Stage 2 — Training**

```bash
BB_DATA="/full/path/to/breaking_bad_vol.hdf5"
bash scripts/run.sh train breaking_bad \
    "$BB_DATA" \
    output/breaking_bad_pretrain/last.ckpt
```
---

<a name="citation"></a>
## 📜 Citation

If you find E-M3RF useful in your research, please consider citing our paper:

```bibtex
@inproceedings{islam2026m3rf,
  title        = {E-M3RF: An Equivariant Multimodal 3D Re-assembly Framework},
  author       = {Islam, Adeela and Fiorini, Stefano and Lecha, Manuel
                  and Tsesmelis, Theodore and James, Stuart
                  and Morerio, Pietro and Del Bue, Alessio},
  booktitle    = {European Conference on Computer Vision},
  pages        = {683--700},
  year         = {2026},
  organization = {Springer},
  doi          = {10.1007/978-3-032-37092-1_38}
}
```

## 🙏 Acknowledgements

We gratefully acknowledge the [RePAIR Project](https://www.repairproject.eu/) (Reconstructing the Past: Artificial Intelligence and Robotics meet Cultural Heritage), the [dataset](https://repairproject.github.io/RePAIR_dataset/) authors, and the open-source community for their valuable contributions.

---

<div align="center">

**If you find our work useful, please consider giving this repository a ⭐!**


</div>
