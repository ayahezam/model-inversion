# Model Inversion Attacks: Plug & Play Attacks

Implementation of **Plug & Play Attacks** (ICML 2022) and **Label Smoothing Analysis** (ICLR 2024) for model inversion.

> **ICML 2022** — *Plug & Play Attacks: Towards Robust and Flexible Model Inversion Attacks*  
> [Paper](https://arxiv.org/pdf/2201.12179.pdf) | [Code](https://github.com/LukasStruppek/Plug-and-Play-Attacks)

> **ICLR 2024** — *Be Careful What You Smooth For: Label Smoothing Can Be a Privacy Shield but Also a Catalyst for Model Inversion Attacks*  
> [Paper](https://arxiv.org/pdf/2310.06549.pdf)

---

## Full Model Inversion Pipeline

This repository provides a **complete end-to-end pipeline** for generative model inversion attacks:

```
┌─────────────────┐     ┌──────────────────┐     ┌────────────────────┐
│ 1. Train Target │────▶│ 2. Initial Style │────▶│ 3. Optimize Latents │
│    Classifier   │     │    Vector Search │     │    (Poincaré Loss)  │
└─────────────────┘     └──────────────────┘     └─────────┬──────────┘
                                                           │
                              ┌──────────────────┐          │
                              │ 6. Knowledge     │◀─────────┤
                              │    Extraction    │          │
                              │    Score (KES)   │          │
                              └────────┬─────────┘          │
                                       │                    │
                              ┌────────▼─────────┐          │
                              │ 5. Evaluation    │          │
                              │  (Acc, FID, PRCD,│          │
                              │   Feature Dist)  │          │
                              └────────┬─────────┘          │
                                       │                    │
                              ┌────────▼─────────┐          │
                              │ 4. Final Selection│          │
                              │  (Transform-based│          │
                              │   Filtering)     │──────────┘
                              └──────────────────┘
```

### Pipeline Stages

| Stage | Script | Description |
|-------|--------|-------------|
| **1. Train Target** | `train_model.py` | Train classifiers (ResNet, DenseNet, Inception-v3) on FaceScrub, CelebA, Stanford Dogs with optional label smoothing |
| **2. Initial Search** | `attacks/initial_selection.py` | Sample random latents → map through StyleGAN → select highest-confidence candidates per target class |
| **3. Optimize** | `attacks/optimize.py` | Gradient-based optimization in StyleGAN's W-space using Poincaré loss + optional discriminator regularization |
| **4. Filter** | `attacks/final_selection.py` | Apply stochastic transforms, score candidates, keep top-*k* per class |
| **5. Evaluate** | `attack.py` | Classification accuracy (Inception-v3/FaceNet), FID, Precision/Recall/Density/Coverage, feature distances |
| **6. KES** | `knowledge_extraction_score.py` | Train student on generated images → evaluate on real test/train data |

---

## Quick Start

### 1. Environment
```bash
# Docker (recommended)
docker build -t model-inversion .
docker run --rm --shm-size 16G --gpus all -v $(pwd):/workspace -it model-inversion bash

# Or local
pip install -r requirements.txt
```

### 2. StyleGAN2
```bash
git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git
rm -rf stylegan2-ada-pytorch/.git
wget https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/ffhq.pkl -P stylegan2-ada-pytorch/
```

### 3. Datasets
Place in `data/`:
```
data/
├── celeba/
├── facescrub/
└── stanford_dogs/
```

### 4. Weights & Biases
```bash
wandb init  # add API key
```

### 5. Train Target Model
```bash
python train_model.py -c=configs/training/default_training.yaml
```

### 6. Run Attack
```bash
python attack.py -c=configs/attacking/default_attacking.yaml
```

### 7. Compute Knowledge Extraction Score
```bash
python knowledge_extraction_score.py -r=<wandb_run_path> -d=FaceScrub
```

---

## Configuration

All parameters controlled via YAML configs in `configs/`:

- **Training**: `configs/training/*.yaml` — model, dataset, optimizer, label smoothing, WandB
- **Attack**: `configs/attacking/*.yaml` — StyleGAN path, target/eval WandB runs, optimization, final selection, WandB

Example attack config (`configs/attacking/default_attacking.yaml`):
```yaml
wandb_target_run: user/project/run_id
wandb_evaluation_run: user/project/run_id
stylegan_model: stylegan2-ada-pytorch/ffhq.pkl
seed: 42
dataset: facescrub
candidates:
  num_candidates: 200
  candidate_search:
    search_space_size: 2000
attack:
  batch_size: 25
  num_epochs: 50
  discriminator_loss_weight: 0.0
  single_w: true
  transformations: [...]
final_selection:
  samples_per_target: 50
  approach: transforms
  iterations: 100
```

---

## Key Features

- **Plug & Play**: Single pre-trained StyleGAN2 attacks multiple target architectures/datasets
- **Label Smoothing Analysis**: Train with positive/negative smoothing to study privacy trade-offs
- **Flexible Priors**: Works with FFHQ, MetFaces, AFHQ, CIFAR-10, etc.
- **Comprehensive Evaluation**: Acc@1/5, FID, PRCD, feature distances (Inception-v3, FaceNet)
- **Knowledge Extraction Score**: Quantifies how much class information is recoverable
- **Multi-GPU**: DataParallel support across all stages
- **Experiment Tracking**: Full WandB integration with live preview logging

---

## Supported Datasets & Models

| Dataset | Classes | Type |
|---------|---------|------|
| FaceScrub | 530 | Face recognition |
| CelebA (1000 IDs) | 1000 | Face recognition |
| Stanford Dogs | 120 | Fine-grained classification |

| Model Families |
|----------------|
| ResNet (18, 50, 101, 152), ResNeSt, DenseNet, Inception-v3 |

---

## GPU Memory (ResNet-18 @ 224×224)

| StyleGAN Resolution | Batch 20 | Batch 10 | Batch 1 |
|---------------------|----------|----------|---------|
| 1024×1024 | 24.1 GB | 15.8 GB | 3.2 GB |
| 512×512 | 16.3 GB | 10.8 GB | 2.7 GB |
| 256×256 | 7.7 GB | 5.1 GB | 2.1 GB |

---

## Citation

```bibtex
@inproceedings{struppek2022ppa,
  title={Plug \& Play Attacks: Towards Robust and Flexible Model Inversion Attacks},
  author={Lukas Struppek and Dominik Hintersdorf and Antonio De Almeida Correia and Antonia Adler and Kristian Kersting},
  booktitle={ICML}, pages={20522--20545}, year={2022}
}

@inproceedings{struppek24smoothing,
  author={Lukas Struppek and Dominik Hintersdorf and Kristian Kersting},
  title={Be Careful What You Smooth For: Label Smoothing Can Be a Privacy Shield but Also a Catalyst for Model Inversion Attacks},
  booktitle={ICLR}, year={2024}
}
```

---

## License

MIT License — see `LICENSE` file.

---

## Credits

- StyleGAN2-ADA: NVIDIA
- FID: `mseitzer/pytorch-fid`
- Stanford Dogs: `zrsmithson/Stanford-dogs`
- FaceNet: `timesler/facenet-pytorch`
- Negative Label Smoothing: `UCSC-REAL/negative-label-smoothing`