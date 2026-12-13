<div align="center">

# Domain-Agnostic Stroke Lesion Segmentation Using Physics-Constrained Synthetic Data

[![Paper](https://img.shields.io/badge/MICCAI-2025-blue.svg)](https://doi.org/10.1007/978-3-032-04965-0_16)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

*A framework for robust stroke lesion segmentation across heterogeneous MRI domains using physics-based synthetic data generation*

[Overview](#overview) | [Installation](#installation) | [Usage](#usage) | [Results](#results)

</div>

---

## Overview

We present two novel methods for domain-agnostic stroke lesion segmentation:
1. **qATLAS**: A neural network that estimates qMRI maps from standard MPRAGE images
2. **qSynth**: A direct synthesis approach for qMRI maps using label-conditioned Gaussian mixture models

Both methods use physics-based forward models to ensure physical plausibility in the simulated images.

<details>
<summary><b>🔍 Key Features</b></summary>

- Physics-constrained synthetic data generation
- Robust performance across multiple MRI modalities
- Domain-agnostic segmentation capabilities
- Extensive validation on clinical datasets
</details>

## Examples

<div align="center">
  <img src="assets/sample-data.png" alt="Sample Training Data (qATLAS & qSynth)" width="80%" />
</div>

## Installation

To set up the required environment, run:

```bash
pip install -r requirements.txt
```

## Usage

After installing dependencies, you can explore the available scripts:

```bash
python src/train_seg.py --help
python src/train_mprage.py --help
```

## Results

For detailed results and qualitative examples, please refer to our [MICCAI 2025 paper](https://doi.org/10.1007/978-3-032-04965-0_16).

## Pretrained Models

Pretrained stroke segmentation models trained with each method are available on the Hugging Face Hub:

| Model | Output classes | Hugging Face |
|-------|----------------|--------------|
| qSynth | Background, grey matter, white matter, grey/white partial volume, CSF, stroke | [liamchalcroft/synthstroke-qsynth](https://huggingface.co/liamchalcroft/synthstroke-qsynth) |
| qATLAS | Background, stroke | [liamchalcroft/synthstroke-qatlas](https://huggingface.co/liamchalcroft/synthstroke-qatlas) |

The weights are stored as `safetensors` and load with the `SynthStrokeModel` class from the [SynthStroke repository](https://github.com/liamchalcroft/SynthStroke), which also handles test-time augmentation:

```python
from synthstroke_model import SynthStrokeModel

model = SynthStrokeModel.from_pretrained("liamchalcroft/synthstroke-qsynth")
```

These are the segmentation networks. They are not in the checkpoint format that `src/infer_seg.py --weights` expects. See each model card for input requirements and usage.

## Citation

If you use this code, please cite our work:

```bibtex
@inproceedings{chalcroft2026domainagnostic,
  title     = {Domain-Agnostic Stroke Lesion Segmentation Using Physics-Constrained Synthetic Data},
  author    = {Chalcroft, Liam and Crinion, Jenny and Price, Cathy J. and Ashburner, John},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025},
  series    = {Lecture Notes in Computer Science},
  volume    = {15963},
  pages     = {163--173},
  publisher = {Springer},
  address   = {Cham},
  year      = {2026},
  doi       = {10.1007/978-3-032-04965-0_16}
}
```
