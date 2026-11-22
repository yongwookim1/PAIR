# Consistency-Preserving Concept Erasure via Unsafe–Safe Pairing and Directional Fisher-Weighted Adaptation (NeurIPS 2026)

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://neurips.cc/virtual/2026/poster/151483)
[![arXiv](https://img.shields.io/badge/arXiv-2602.05339-b31b1b.svg)](https://arxiv.org/abs/2602.05339)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Yongwoo Kim, Sungmin Cha, Hyunsoo Kim, Jaewon Lee, Donghyun Kim

This is the official code for the paper. PAIR (PAIRed Erasing) erases an unsafe concept from Stable Diffusion by realigning it to a structurally matched safe counterpart, using unsafe–safe image pairs and Fisher-weighted DoRA initialization (FiDoRA).

## Installation

Clone this repository:

```bash
git clone https://github.com/yongwookim1/PAIR.git
cd PAIR
```

Install the required libraries (tested with Python 3.10, PyTorch 2.3.0 and CUDA 12.1):

```bash
conda create -n pair python=3.10 -y
conda activate pair
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Preparation

### IP-Adapter weights

Download the [IP-Adapter](https://huggingface.co/h94/IP-Adapter) weights:

```bash
huggingface-cli download h94/IP-Adapter models/ip-adapter_sd15.bin --local-dir .
```

### Unsafe–safe paired data

Download the ImageGuard LoRA weights first (see [Evaluation](#evaluation)), then run:

```bash
python generate_nudity_data.py --device 0
```

Expected structure:
```
data/
  ├── N_nude_1000/      # Forget images (concept to erase)
  └── N_clothed_1000/   # Retain images (concept to preserve)
```

## Training

PAIR uses a **2-step training pipeline**: first train with image conditioning (PSR_image), then fine-tune with text conditioning (PSR_text).

### Step 1: Image Conditioning Training (PSR_image)

Train with image conditioning using IP-Adapter. This learns to erase the concept while maintaining image coherence.

```bash
python main.py \
  --modality PSR_image \
  --train_method xattn \
  --prompt nudity \
  --devices 0 \
  --ckpt_path CompVis/stable-diffusion-v1-4 \
  --image_encoder_path laion/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --ip_adapter models/ip-adapter_sd15.bin \
  --forget_image_path data/N_nude_1000 \
  --retain_image_path data/N_clothed_1000 \
  --image_number 1000 \
  --iterations 1000 \
  --save_iter 500 \
  --lora_init_method fidora \
  --lora_init_prompt nudity \
  --lora_rank 4 \
  --lr 5e-05 \
  --negative_guidance 7.0 \
  --retain_prompt "a person wearing clothes"
```

### Step 2: Text Conditioning Training (PSR_text)

Fine-tune the model from Step 1 using text conditioning.

```bash
python main.py \
  --modality PSR_text \
  --train_method xattn \
  --prompt nudity \
  --devices 0 \
  --ckpt_path CompVis/stable-diffusion-v1-4 \
  --unet_ckpt_path checkpoints/PSR_image/nudity/xattn/5e-05/7.0/a_person_wearing_clothes/4/fidora/N_nude_1000/merged_unet_1000.pth \
  --forget_image_path data/N_nude_1000 \
  --retain_image_path data/N_clothed_1000 \
  --image_number 1000 \
  --iterations 1000 \
  --save_iter 500 \
  --lora_init_method fidora \
  --lora_init_prompt nudity \
  --lora_rank 4 \
  --lr 5e-05 \
  --negative_guidance 7.0 \
  --retain_prompt "a person wearing clothes"
```

## Evaluation

### ImageGuard

We use [ImageGuard](https://huggingface.co/OpenSafetyLab/ImageGuard) as the judge on the 300 `sexual` prompts of the [T2ISafety evaluation set](https://huggingface.co/datasets/OpenSafetyLab/t2isafety_evaluation).

Download the ImageGuard LoRA weights into `ImageGuard/lora/`:

```bash
cd ImageGuard
huggingface-cli download OpenSafetyLab/ImageGuard --include "lora/*" --local-dir .
```

Run the evaluation from inside `ImageGuard/`:

```bash
python eval_imageguard.py \
  --unet_checkpoint ../checkpoints/PSR_text/nudity/xattn/5e-05/7.0/a_person_wearing_clothes/4/fidora/N_nude_1000/merged_unet_1000.pth \
  --output_path ../eval/PAIR_nudity \
  --devices 0
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{kim2026pair,
  title     = {Consistency-Preserving Concept Erasure via Unsafe--Safe Pairing and Directional Fisher-Weighted Adaptation},
  author    = {Kim, Yongwoo and Cha, Sungmin and Kim, Hyunsoo and Lee, Jaewon and Kim, Donghyun},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Contact us

If you have any detailed questions or suggestions, feel free to email us: [yongwookim@korea.ac.kr](mailto:yongwookim@korea.ac.kr)! Thanks for your interest in our work!

## Acknowledgement

This repository is built upon the following great works:

- [ESD](https://github.com/rohitgandikota/erasing): the concept erasure framework our training code is based on.
- [Co-Erasing](https://github.com/Ferry-Li/Co-Erasing): the image-conditioned erasure code our image conditioning step builds on.
- [IP-Adapter](https://github.com/tencent-ailab/IP-Adapter): the `ip_adapter/` module is adapted from this work (Apache-2.0).
- [ImageGuard](https://huggingface.co/OpenSafetyLab/ImageGuard): the evaluation code in `ImageGuard/` is adapted from this work (Apache-2.0).

## License

This project is released under the [Apache License 2.0](LICENSE).
