# Lightweight Finger Vein Recognition via Channel-Spatial Fusion and Multi-Level Attention

Research code accompanying the manuscript **Lightweight Finger Vein Recognition via Channel-Spatial Fusion and Multi-Level Attention**.

**Peifeng Li, Xianjing Meng\*, Zhixian Peng, Chi Zhang, and Qian Wang**  
School of Computing and Artificial Intelligence, Shandong University of Finance and Economics, China  
\* Corresponding author: [20166018@sdufe.edu.cn](mailto:20166018@sdufe.edu.cn)

## Overview

This work presents a lightweight finger vein recognition network that combines channel-spatial feature reconstruction with hierarchical attention. The architecture is designed to capture fine-grained local vascular structures and long-range dependencies among vascular regions while maintaining a compact parameter count.

The network achieves recognition accuracies of **99.68%** and **99.37%** on HKPU and SDUMLA, respectively, with corresponding equal error rates (EERs) of **0.35%** and **0.62%** under a closed-set protocol using five training images per finger class. The model contains approximately 1.47–1.80 million parameters, depending on the number of output classes.

## Method

The architecture consists of three initial convolutional layers, a channel-spatial fusion module (CSF), a multi-level attention module, and a multi-class classification head.

- **Channel-Spatial Fusion (CSF):** integrates complementary features through channel weighting, hard gating, and cross-channel reconstruction without adding convolutional parameters. The gating threshold is 0.5.
- **Grouped Multi-Head Attention (G-MHA):** performs self-attention independently within non-overlapping spatial groups to capture local vascular structures. A 16 × 16 feature map is partitioned into 64 groups, each containing four spatial tokens.
- **Inter-Group Fusion Attention (IGFA):** aggregates representative features from spatial groups, models cross-group dependencies, and redistributes the updated representations to their original spatial positions.
- **Classification:** two convolutional layers reduce the spatial dimensions, followed by flattening and a fully connected classifier.

```mermaid
flowchart TD
    A[Preprocessed finger vein image] --> B[Initial feature extraction]
    B --> C[Channel-spatial fusion]
    subgraph MLA[Multi-level attention]
        D[Grouped multi-head attention] --> E[Inter-group fusion attention]
    end
    C --> D
    E --> F[Multi-class classification]
    F --> G[Finger-class logits]
```

| Stage | Output shape (channels × height × width) |
| :--- | :--- |
| Input | 3 × 128 × 128 |
| Initial feature extraction | 128 × 16 × 16 |
| Channel-spatial fusion | 128 × 16 × 16 |
| Grouped multi-head attention | 128 × 16 × 16 |
| Inter-group fusion attention | 128 × 16 × 16 |
| Final convolutional features | 256 × 2 × 2 |
| Classifier | 312 or 636 logits |

## Experimental Results

The following results are reported in the accompanying manuscript, rather than independently reproduced from this repository snapshot.

| Dataset | Finger classes | Training images | Test images | ACC (%) ↑ | EER (%) ↓ | Parameters ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| HKPU | 312 | 1,560 | 312 | **99.68** | **0.35** | ~1.47M |
| SDUMLA | 636 | 3,180 | 636 | **99.37** | **0.62** | ~1.80M |

<details>
<summary>Results with different numbers of training images per class</summary>

| Training images per class | HKPU ACC (%) | HKPU EER (%) | SDUMLA ACC (%) | SDUMLA EER (%) |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 99.25 | 0.45 | 95.23 | 2.30 |
| 4 | 99.52 | 0.32 | 97.80 | 1.49 |
| 5 | 99.68 | 0.35 | 99.37 | 0.62 |

The remaining images are used for testing in each configuration. Consequently, the test partitions also differ between these settings.

</details>

ACC measures closed-set identification accuracy. EER measures verification performance using class probabilities under the same closed-set protocol. These results should not be interpreted as performance on previously unseen identities or as directly comparable to results obtained using different evaluation protocols.

## Repository Structure

```text
MobileViTResnxt/
├── modules/              # Supporting network modules
├── model.py              # Model variants and feature reconstruction components
├── model_config.py       # MobileViT configuration definitions
├── transformer.py        # Transformer components
├── rrt.py                # Regional and cross-regional attention encoder
├── scc.py                # Spatial-channel correlation components
├── resnxt.py             # ResNeXt implementation
├── my_dataset.py         # Custom PyTorch dataset and collation
├── split.py              # Dataset partitioning utility
├── train.py              # Training entry point
├── resnxt_predict.py     # Evaluation and logit export
├── demo_ROC.py           # ROC and EER analysis
├── cam.py                # Visualization script
├── cam_gpt.py            # Additional visualization script
├── sum_p.py              # Model complexity profiling (ptflops)
├── sum_new.py            # Model complexity profiling (THOP)
└── utils.py              # Data loading and training utilities
```

> **Reproduction status:** The training, prediction, and profiling scripts currently import `Resnext_gai` from `pzx_gai`. The corresponding top-level `pzx_gai.py` was not present in the inspected public repository listing. The manuscript-specific model implementation must be made available at that import path before the following training and evaluation commands can be executed. The alternative architectures in `model.py` and `resnxt.py` should not be assumed to reproduce the reported results.

## Installation

Clone the repository:

```bash
git clone https://github.com/lipeifeng1101/MobileViTResnxt.git
cd MobileViTResnxt
```

The experiments in the manuscript were conducted using PyTorch on Windows 11 with an NVIDIA GeForce RTX 3080 GPU and 64 GB RAM. Install a Python environment and a PyTorch/torchvision combination appropriate for your platform and CUDA version using the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

The following are dependencies identified in the available scripts; exact tested versions and any additional dependencies of the missing model entry point are not yet specified.

```bash
pip install numpy pillow matplotlib scipy scikit-learn tqdm tensorboard torchsummary timm
```

Optional profiling dependencies:

```bash
pip install ptflops thop
```

The existing ROC script uses a legacy SciPy import (`from scipy import interp`). With newer SciPy versions, replace it with `from numpy import interp` before running that script.

## Dataset Preparation

Experiments use the finger vein modality of two publicly available biometric databases:

- **HKPU:** 312 finger classes from 156 subjects; 1,872 images used in this study.
- **SDUMLA-HMT:** 636 finger classes from 106 subjects; 3,816 finger vein images.

Obtain the datasets from their respective providers and comply with their access, usage, and redistribution terms. Dataset images are not included in the public repository listing.

The manuscript uses ROI extraction followed by bias field correction. Prepare the preprocessed images before training; the data-loading scripts do not implement the complete ROI extraction and bias correction pipeline. Training images are converted to three-channel grayscale, resized to 128 × 128, converted to tensors, and normalized using ImageNet mean and standard deviation.

Organize each dataset as follows (illustrative paths):

```text
data/
├── HKPU/
│   ├── train/
│   │   ├── finger_0001/  # 5 images
│   │   └── ...
│   └── val/             # Held-out test partition
│       ├── finger_0001/  # 1 image
│       └── ...
└── SDUMLA/
    ├── train/
    │   ├── finger_0001/  # 5 images
    │   └── ...
    └── val/
        ├── finger_0001/  # 1 image
        └── ...
```

Each directory corresponds to a distinct finger identity (not necessarily a distinct person). Use identical class-directory names in the training and test partitions. Use supported image formats such as PNG, JPEG, or BMP.

Randomly select exactly five of the six images per class for training and reserve the remaining image for final testing. Save the split manifest and keep the held-out test images separate from model selection. The `val/` directory name is retained for compatibility with the prediction script; it denotes the held-out test set in this example.

**Important:** `split.py` currently uses a 0.4 split rate and hard-coded paths. It does not produce the manuscript's five-training/one-test partition by default. Adapt the script to select exactly one held-out image per class, and note that it deletes and recreates existing output directories. A random split prepared independently may not match the original experimental partition.

## Training

The manuscript uses the following training settings:

| Setting | Value |
| :--- | :--- |
| Input size | 128 × 128 |
| Optimizer | Adam |
| Initial learning rate | 0.0005 |
| Batch size | 50 |
| Training epochs | 400 |
| Training images per class | 5 |
| Test images per class | 1 |

The current code additionally uses cross-entropy with label smoothing (0.1) and a cosine annealing learning-rate scheduler (`T_max=300`). The script defaults to 200 epochs and a batch size of 2; override them explicitly as shown below.

After restoring the manuscript-specific model entry point, train on HKPU:

```bash
python train.py --data-path ./data/HKPU/train --num_classes 312 --epochs 400 --batch-size 50 --lr 0.0005 --device cuda:0
```

Or train on SDUMLA:

```bash
python train.py --data-path ./data/SDUMLA/train --num_classes 636 --epochs 400 --batch-size 50 --lr 0.0005 --device cuda:0
```

The script writes `class_indices.json`, TensorBoard logs, and model checkpoints to `weights/best_model.pth` and `weights/latest_model.pth`. Archive the class mapping and checkpoints separately for each experiment because subsequent runs reuse these paths.

In the current script, validation is disabled and `best_model.pth` is selected using training accuracy. To reproduce the manuscript's training-only validation policy, enable validation using a subset of training data and document the checkpoint-selection procedure. Never select checkpoints using the held-out test partition.

Training logs can be inspected with:

```bash
tensorboard --logdir runs
```

## Evaluation

After training, configure `resnxt_predict.py` with the dataset root (`image_path`), the correct number of classes, and the corresponding checkpoint path. Retain the class-index mapping generated during training. Ensure the evaluation transform matches the transform used in training (in particular, the 128 × 128 resize).

```bash
python resnxt_predict.py
```

The script reports identification accuracy as a fraction and exports raw classification logits and ground-truth labels as `tensor.pt` and `tensor_liable.pt`, respectively. The latter spelling follows the existing script. For verification, normalize logits across the **class dimension** (`dim=1`), not across the batch dimension. The intermediate probability arrays produced by the current prediction script should not be used as manuscript verification scores without correcting their normalization.

### ROC and EER

The manuscript treats the probability of the ground-truth class as a genuine score and the probabilities of all other classes as impostor scores. EER is computed at the intersection of FAR and FRR.

The existing `demo_ROC.py` contains hard-coded tensor filenames and sample counts for other training/test configurations. Update those settings to match the current experiment before using it, or compute the pooled ROC and EER directly from the exported logits and labels as follows:

```python
import numpy as np
import torch
from sklearn.metrics import roc_curve

logits = torch.load('tensor.pt', map_location='cpu')
labels = torch.load('tensor_liable.pt', map_location='cpu').long().reshape(-1)
scores = torch.softmax(logits, dim=1).numpy()
targets = np.zeros_like(scores, dtype=np.uint8)
targets[np.arange(len(labels)), labels.numpy()] = 1

fpr, tpr, _ = roc_curve(targets.ravel(), scores.ravel(), drop_intermediate=False)
frr = 1.0 - tpr
diff = fpr - frr
j = np.flatnonzero(diff >= 0)[0]
if j == 0 or diff[j] == 0:
    eer = fpr[j]
else:
    w = -diff[j - 1] / (diff[j] - diff[j - 1])
    eer = fpr[j - 1] + w * (fpr[j] - fpr[j - 1])

acc = (logits.argmax(dim=1) == labels).float().mean().item()
print(f'ACC: {acc * 100:.2f}%')
print(f'EER: {eer * 100:.2f}%')
```

This example follows the manuscript's pooled genuine/impostor score definition and uses linear interpolation at the crossing. It is an illustrative evaluation snippet, not a claim that the archived manuscript results have been reproduced.

### Model Complexity

After restoring the model entry point, set the output class count in the profiling scripts and run either:

```bash
python sum_new.py
# or, for the CUDA-based profiling script:
python sum_p.py
```

Parameter counts depend on the number of output classes. The reported parameter counts quantify model size and should not be interpreted as measured inference latency on a mobile device.

## Reproducibility and Availability

The published repository snapshot is a research code release in progress. Exact dependency versions, original split manifests, the manuscript-specific model entry point, the full preprocessing pipeline, and trained checkpoints should be provided or documented for complete reproduction of the reported numbers. No pretrained checkpoint or formal software license is visible in the inspected repository root. Please contact the authors for questions about availability and permitted reuse.

## Citation

If this work is useful to your research, please cite the accompanying manuscript. The following provisional BibTeX entry deliberately omits publication details until a verified journal reference is available.

```bibtex
@misc{li_lightweight_finger_vein,
  title  = {Lightweight Finger Vein Recognition via Channel-Spatial Fusion and Multi-Level Attention},
  author = {Li, Peifeng and Meng, Xianjing and Peng, Zhixian and Zhang, Chi and Wang, Qian},
  url    = {https://github.com/lipeifeng1101/MobileViTResnxt}
}
```

## Acknowledgements

This work was supported by the General Natural Science Foundation of Shandong Province (ZR2023MF075, ZR2023MF039), the Youth Natural Science Foundation of Shandong Province (ZR2018BF012), and the National Natural Science Foundation of China (60903098).

The repository contains components derived from existing implementations, including MobileViT and regional attention-related code. Retain the original attribution notices and comply with the applicable upstream licenses when using or redistributing these components.

## Contact

For questions concerning the manuscript, implementation, or reproducibility, please contact:

- Peifeng Li: [242115012@mail.sdufe.edu.cn](mailto:242115012@mail.sdufe.edu.cn)
- Xianjing Meng (corresponding author): [20166018@sdufe.edu.cn](mailto:20166018@sdufe.edu.cn)

Implementation issues may also be reported via [GitHub Issues](https://github.com/lipeifeng1101/MobileViTResnxt/issues).
