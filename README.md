# CycleGAN for MRI-to-CT Synthesis in Radiotherapy

A TensorFlow implementation of a patch-based CycleGAN framework for unpaired MRI-to-CT image synthesis, developed for MR-guided adaptive radiotherapy research at MD Anderson Cancer Center.

## Overview

This repository contains the core training code for a CycleGAN-based synthetic CT (sCT) generation model that translates MRI images into CT-equivalent images for radiation therapy dose calculation. The model is designed to handle the unpaired nature of clinical MRI and CT datasets, using cycle-consistency loss to enforce anatomical fidelity without requiring pixel-level paired training data.

This work forms part of the research underlying:

> Zhao Y, Wang H, Yu C, Court LE, Wang X, Wang Q, Pan T, Ding Y, Phan J, Yang J. **Compensation cycle consistent generative adversarial networks (Comp-GAN) for synthetic CT generation from MR scans with truncated anatomy.** *Medical Physics.* 2023 Jul; 50(7):4399–4414. PMID: 36698291. https://doi.org/10.1002/mp.16246

## Background

MR-guided adaptive radiotherapy (MR-IGRT) offers superior soft-tissue contrast compared to CT-guided approaches but requires accurate CT-equivalent images for dose calculation. Conventional workflows require separate MRI and CT acquisitions, increasing patient burden and introducing registration uncertainty. Synthetic CT generation from MRI eliminates the need for a separate CT scan.

This model uses a U-Net generator with instance normalization and a PatchGAN discriminator, trained with:
- **Adversarial loss** — drives realistic CT appearance
- **Cycle-consistency loss** — enforces anatomical structure preservation in the MRI→CT→MRI round trip
- **Identity loss** — stabilizes training

## Architecture

| Component | Details |
|---|---|
| Generator | U-Net with 4 downsampling + 3 upsampling blocks, instance normalization |
| Discriminator | PatchGAN (70×70 receptive field), instance normalization |
| Loss functions | Adversarial (binary cross-entropy) + Cycle-consistency (L1) + Identity (L1) |
| Input/output | 256×256 single-channel (grayscale) images |
| Data format | `.mat` files (MATLAB format) containing paired MRI/CT slices |

## Requirements

```
tensorflow >= 2.x
numpy
scipy
matplotlib
absl-py
```

## Usage

```bash
python cyclegan_patch.py \
  --path /path/to/data/ \
  --epochs 300 \
  --batch_size 16 \
  --buffer_size 10000
```

**Data folder structure:**
```
data/
  train/  *.mat files — each file contains paired MRI and CT slices (concatenated along width)
  test/   *.mat files — held-out cases for evaluation
```

**Input `.mat` format:** Each file contains a `data` variable of shape `[256, 512]` where the left half `[:, :256]` is CT (clipped to [–1000, 3000] HU) and the right half `[:, 256:]` is MRI (normalized to [0, 3500]).

## Outputs

- Training checkpoints saved every 20 epochs to `./training_checkpoints_cycleGAN_patch4/`
- Visual predictions saved per epoch to `./result/predictioncycleGAN_patch4/`

## Clinical Context

This code was developed as part of research into MR-only radiotherapy workflows at MD Anderson Cancer Center. The Comp-GAN paper (Zhao et al., 2023) — which builds on this CycleGAN foundation by adding a compensation mechanism for truncated MRI anatomy — has been cited by independent research groups at institutions including Paul Scherrer Institut (ETH Zürich, Switzerland) as addressing a key practical barrier to clinical MR-only radiotherapy.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{zhao2023compgan,
  title={Compensation cycle consistent generative adversarial networks (Comp-GAN) for synthetic CT generation from MR scans with truncated anatomy},
  author={Zhao, Yao and Wang, He and Yu, Cenji and Court, Laurence E and Wang, Xin and Wang, Qian and Pan, Tinsu and Ding, Yao and Phan, Jack and Yang, Jinzhong},
  journal={Medical Physics},
  volume={50},
  number={7},
  pages={4399--4414},
  year={2023},
  publisher={Wiley},
  doi={10.1002/mp.16246}
}
```

## Author

**Yao Zhao, PhD**
Assistant Professor, Department of Radiation Physics
The University of Texas MD Anderson Cancer Center
YZhao15@mdanderson.org

## License

MIT License — see [LICENSE](LICENSE) for details.
