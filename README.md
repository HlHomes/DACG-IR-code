# 🎉 Degradation-Aware Adaptive Context Gating for Unified Image Restoration (DACG-IR)

**Authors:** Lei He, Jielei Chu*, Fengmao Lv, Weide Liu, Tianrui Li, Jun Cheng, Yuming Fang  
**\* Corresponding Author**

🎉 **本论文已被 IEEE Transactions on Image Processing (TIP) 录用！**

[![arXiv](https://img.shields.io/badge/arXiv-2605.01236-b31b1b.svg)](https://arxiv.org/abs/2605.01236)
[![IEEE TIP](https://img.shields.io/badge/IEEE%20TIP-11844444-00629B.svg)](https://ieeexplore.ieee.org/document/11844444)

📄 **Paper:** [arXiv](https://arxiv.org/abs/2605.01236) | [IEEE TIP](https://ieeexplore.ieee.org/document/11844444)

<details open>
  <summary>
  <font size="+1">Abstract</font>
  </summary>
Unified image restoration aims to handle diverse degradation types using a single model. However, the significant variability across different degradations often leads to severe task interference and suboptimal performance. Existing methods often struggle to balance task-specific discriminability with inter-task generalization, leading to either negative interference in complex environments or suboptimal performance on specific degradations. To overcome these challenges, we propose a Degradation-Aware Adaptive Context Gating (DACG-IR), which enables the restoration model to explicitly perceive degradation characteristics and dynamically modulate feature representations conditioned on the input image. The core idea is to construct degradation-aware contextual representations directly from the input image and utilize them to modulate attention distribution, frequency-domain modulation, and feature aggregation throughout the model. This design enables the model to suppress degradation-induced noise and interference while preserving informative image structures. Specifically, we design a lightweight multi-scale degradation-aware module to extract coarse degradation information and generate layer-wise degradation prompts, which guide the attention temperature and attention output gating in different blocks of the encoder and decoder, enabling adaptive feature extraction and fusion across scales. The generated global feature prompts is further used to dynamically modulate high-dimensional latent features. Furthermore, a spatial-channel dual-gated adaptive fusion mechanism is designed to refine encoder features and suppress the propagation of noise or irrelevant background information from shallow layers to deeper representations, thereby promoting high-fidelity reconstruction in the decoder. Extensive experiments on multiple benchmark datasets show that DACG-IR consistently outperforms state-of-the-art image restoration methods under single-task, all-in-one, adverse weather removal, and composite degradation settings. 
</details>



# 🏗️DACG-IR Architecture 

![](fig/arch.png)

# 🛠️Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/HlHomes/DACG-IR-code.git
    cd DACG-IR-code
    ```

2.  **Create a Conda environment:**
    ```bash
    ENV_NAME="DACG-IR"
    conda create -n $ENV_NAME python==3.10
    conda activate $ENV_NAME
    ```

3.  **Install dependencies:**
    ```bash
    bash install.sh
    ```

# ⚙️Data Preparation

## All-in-One Dataset

All the datasets for 5 tasks used in the paper can be downloaded from the following locations:

Denoising: [BSD400](https://drive.google.com/file/d/1idKFDkAHJGAFDn1OyXZxsTbOSBx9GS8N/view?usp=sharing), [WED](https://drive.google.com/file/d/1e62XGdi5c6IbvkZ70LFq0KLRhFvih7US/view?usp=sharing), [Urban100](https://drive.google.com/drive/folders/1B3DJGQKB6eNdwuQIhdskA64qUuVKLZ9u), [Kodak24](https://r0k.us/graphics/kodak/), [BSD68](https://github.com/clausmichele/CBSD68-dataset/tree/master/CBSD68/original)

Deraining: [Train100L&Rain100L](https://drive.google.com/drive/folders/1-_Tw-LHJF4vh8fpogKgZx1EQ9MhsJI_f?usp=sharing)

Dehazing: Train[ RESIDE](https://sites.google.com/view/reside-dehaze-datasets/reside-%CE%B2), Test [SOTS-Outdoor](https://sites.google.com/view/reside-dehaze-datasets/reside-v0)

Deblur: [GoPro](https://drive.google.com/file/d/1y_wQ5G5B65HS_mdIjxKYTcnRys_AGh5v/view?usp=sharing)

Low-light Enhancement: [LOL-V1](https://daooshee.github.io/BMVC2018website/)

The training data should be placed in ``` data/Train/{task_name}``` directory where ```task_name``` can be Denoise, Derain, Dehaze, Deblur, or Enhance.

## Single-Degradation Dataset

Deraining:  [Train100L&Rain100L](https://drive.google.com/drive/folders/1-_Tw-LHJF4vh8fpogKgZx1EQ9MhsJI_f?usp=sharing) , [SPAData](https://pan.baidu.com/s/1lPn3MWckHxh1uBYYucoWVQ?pwd=4fwo)

Dehazing: [ RESIDE](https://sites.google.com/view/reside-dehaze-datasets/reside-%CE%B2)

Desnowing: [ Snow100K]( https://sites.google.com/view/yunfuliu/desnownet), [SRRS](https://drive.google.com/file/d/1GX3e0ziUzBXnDtgeB5sHkgeWP1wUg5td/view?usp=sharing)

Deblur: [GoPro](https://drive.google.com/file/d/1y_wQ5G5B65HS_mdIjxKYTcnRys_AGh5v/view?usp=sharing)

Denoising: [BSD400](https://drive.google.com/file/d/1idKFDkAHJGAFDn1OyXZxsTbOSBx9GS8N/view?usp=sharing), [WED](https://drive.google.com/file/d/1e62XGdi5c6IbvkZ70LFq0KLRhFvih7US/view?usp=sharing), [Urban100](https://drive.google.com/drive/folders/1B3DJGQKB6eNdwuQIhdskA64qUuVKLZ9u), [Kodak24](https://r0k.us/graphics/kodak/), [BSD68](https://github.com/clausmichele/CBSD68-dataset/tree/master/CBSD68/original)

Low-light Enhancement: [LOL-V1](https://daooshee.github.io/BMVC2018website/), [LOL-V2](https://drive.google.com/file/d/1dzuLCk9_gE2bFF222n3-7GVUlSVHpMYC/view), [LOL-Blur](https://github.com/sczhou/LEDNet)

## Multi-Weather Dataset

Train: [Allweather](https://github.com/jeya-maria-jose/TransWeather)

Test: [Rain+fog](https://github.com/liruoteng/HeavyRainRemoval), [Snow100K-L]( https://sites.google.com/view/yunfuliu/desnownet), [Raindrop](https://github.com/rui1996/DeRaindrop)

## Composite Degradations

[CDD11](https://1drv.ms/f/s!As3rCDROnrbLgqpezG4sao-u9ddDhw?e=A0REHx)

# 🔍 Results

### Three-task All-in-One Restoration.
<p align="center">
  <img src="fig/result_task_3.png" alt="Three-task All-in-One Restoration">
</p>

### Five-task All-in-One Restoration.
<p align="center">
  <img src="fig/result_task_5.png" alt="Five-task All-in-One Restoration">
</p>

### Mul-Weather Restoration.
<p align="center">
  <img src="fig/result_mul_weather.png" alt="Mul-Weather Restoration">
</p>

### Composite Restoration.
<p align="center">
  <img src="fig/result_composite.png" alt="Composite Restoration">
</p>

# 🧪Testing

Performance results are generated using the `src/test.py` script. 
*   `--model`: Set to `DACG-IR` or `DACG-IR-S`.
*   `--benchmarks`: Accepts a list of strings to iterate over defined test sets.
*   `--checkpoint_id`: Path to the pre-trained model.
*   `--de_type`: Denotes degradation type.
*   `--data_file_dir`: Your dataset directory.

## All-in-One Testing

**Three Tasks:**
```bash
python src/test.py --model "model" --benchmarks benchmarks --checkpoint_id "checkpoint_id" --de_type denoise_15 denoise_25 denoise_50 dehaze derain --data_file_dir "data_file_dir"
```

**Five Tasks:**
```bash
python src/test.py --model "$model" --benchmarks $benchmarks --checkpoint_id "${checkpoint_id}" --de_type denoise_15 denoise_25 denoise_50 dehaze derain deblur synllie --data_file_dir "data_file_dir"
```

## Multi-Weather and Signal Degradation
```bash
python src/test.py --dataset "dataset"
```
*(For specific settings, please refer to `./test.py`)*

## CDD11: Composited Degradations
Replace `[DEG_CONFIG]` with the desired configuration:
*   **Single:** `low`, `haze`, `rain`, `snow`
*   **Double:** `low_haze`, `low_rain`, `low_snow`, `haze_rain`, `haze_snow`
*   **Triple:** `low_haze_rain`, `low_haze_snow`

```bash
python src/test.py --model [MODEL] --checkpoint_id [MODEL]_CDD11 --trainset CDD11_[DEG_CONFIG] --benchmarks cdd11 --de_type denoise_15 denoise_25 denoise_50 dehaze derain deblur synllie --data_file_dir "data_file_dir"
```

# 🚀 Training

You can train the lightweight (`DACG-IR-S`) or heavy (`DACG-IR`) versions on three or five degradations.
*   `--gpus`: Specify number of GPUs (`1` for single, `>1` for multiple).
*   `--batch_size`: Defines batch size **per GPU**.

All-in-One Training

```bash
python src/train.py --model model --batch_size 8 --de_type synllie --trainset standard --num_gpus 4 --data_file_dir data_file_dir
```

### Multi-Weather or Signal Degradation Training
```bash
python src/train.py --dataset allweather --batch_size 8 --num_gpus 4 --data_file_dir data_file_dir
```

### CDD11: Composited Degradations Training
Train from scratch on the [CDD11](https://github.com/gy65896/OneRestore) dataset:
*   `CDD_single`: Low light (L), Haze (H), Rain (R), Snow (S)
*   `CDD_double`: L+H, L+R, L+S, H+R, H+S
*   `CDD_triple`: L+H+R, L+H+S
*   `--trainset CDD_all`: Combines Single + Double + Triple

```bash
python src/train.py --model model_s --batch_size 8 --de_type denoise_15 denoise_25 denoise_50 dehaze derain --trainset CDD11_all --num_gpus 4 --data_file_dir data_file_dir
```

# 📋Acknowledgements

This code is built upon:

*   [PromptIR](https://github.com/va1shn9v/PromptIR)
*   [AirNet](https://github.com/XLearning-SCU/2022-CVPR-AirNet)
*   [MoCE-IR](https://github.com/eduardzamfir/MoCE-IR)
*   [Restormer](https://github.com/swz30/Restormer)

# 📖 Citation

```bibtex
@article{he2026dacgir,
  title={Degradation-Aware Adaptive Context Gating for Unified Image Restoration},
  author={He, Lei and Chu, Jielei and Lv, Fengmao and Liu, Weide and Li, Tianrui and Cheng, Jun and Fang, Yuming},
  journal={IEEE Transactions on Image Processing},
  year={2026},
  volume={},
  number={},
  pages={1--1},
  doi={10.1109/TIP.2026.3761544}
}

```
