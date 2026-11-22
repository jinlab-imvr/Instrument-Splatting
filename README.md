# Instrument-Splatting: Controllable Photorealistic Reconstruction of Surgical Instruments Using Gaussian Splatting

Official code implementation for [Instrument-Splatting](https://arxiv.org/abs/2503.04082), a Real2Sim framework for controllable and photorealistic surgical instrument reconstruction.

> **Instrument-Splatting++:** The extended [paper](https://arxiv.org/abs/2603.22792) and its code are available in the [`instrument-splatting++` branch](https://github.com/jinlab-imvr/Instrument-Splatting/tree/instrument-splatting%2B%2B).

<!--### [Project Page]() -->

> [Instrument-Splatting: Controllable Photorealistic Reconstruction of Surgical Instruments Using Gaussian Splatting](https://papers.miccai.org/miccai-2025/0453-Paper3069.html)\
> Shuojue Yang*, Zijian Wu*, Mingxuan Hong, Qian Li, Daiyun Shen, Septimiu E. Salcudean, Yueming Jin\
> MICCAI 2025

> [Instrument-Splatting++: Towards Controllable Surgical Instrument Digital Twin Using Gaussian Splatting](https://arxiv.org/abs/2603.22792)\
> Shuojue Yang, Zijian Wu, Chengjiaao Liao, Qian Li, Daiyun Shen, Chang Han Low, Septimiu E. Salcudean, Yueming Jin\
> arXiv:2603.22792, 2026

## Demo

### MIA_demo.mp4

https://github.com/user-attachments/assets/53ac2999-31dd-43e1-b96f-ece10b5778a1

## Environment setup

Tested with NVIDIA RTX A5000 GPU.

```bash
# Clone the repository with submodules
git clone --recursive https://github.com/jinlab-imvr/Instrument-Splatting.git
cd Instrument-Splatting

# If you already cloned without --recursive, initialize submodules
git submodule update --init --recursive

# Create conda environment
conda create -n instrument_splatting python=3.7 
conda activate instrument_splatting

# Install dependencies
pip install -r requirements.txt

# Install submodules
pip install -e submodules/depth-diff-gaussian-rasterization
pip install -e submodules/simple-knn

# Install ml_aspanformer dependencies
cd submodules/ml_aspanformer
pip install -r requirements.txt

cd ../..
```
## Dataset
Our customized datasets follow the structure in surgpose_sample(https://drive.google.com/file/d/1qAv-YpouDOFbf7a4epeeuXkx5GW5sCFo/view?usp=sharing), containing
1) `color`: left RGB images after stereo rectification;
2) `mask_all`: mask for overall instruments (not used);
3) `depth`: depth GT with unit of mm. Estimated by stereo matching with [MonSter](https://github.com/Junda24/MonSter);
4) `l_masks`: part-wise mask labeled with [SAM2](https://github.com/facebookresearch/sam2);
5) `mappings.json`: color scalars to part (not used);
6) `testing_iterations.txt`: iterations for testing phase;
7) `training_iterations.txt`: iterations for training phase;
8) `transforms.json`: initialized 6D wrist pose for the first frame given by PnP;

The data structure is as follows:

```
data
| - surgpose_sample
|   | - mask_all/
|   | - depth/
|   | - color/
|   | - l_masks/
|   | - mappings.json
|   | - testing_iterations.txt
|   | - training_iterations.txt  
|   | - transforms.json  
```
## Training

To train Instrument-Splatting with customized hyper-parameters, please make changes in `arguments/__init__.py`

### Pretrained GS model
We have uploaded our pretrained GS models to `pretrained_models`. Now we have released two options: `pretrain_3dgs_dense_param` and `pretrain_param_3dgs` with various gaussian numbers. Please choose per your `arguments/__init__.py`.

### Pose Tracking & Estimation
To estimate per-frame instrument poses, run the following example command:

```
python pose_tracking.py --source_path data/surgpose_sample --exp_name exp1
```

### Texture Learning
The current `texture_learning.py` implements the fixed-pose texture-learning baseline after pose tracking. It optimizes the instrument appearance while keeping the estimated poses fixed. Run it with:
```
python texture_learning.py --source_path data/surgpose_sample --exp_name exp1
```

#### TODO

The RTL versions will be released upon acceptance.

- [x] Fixed-pose texture-learning baseline (`texture_learning.py`)
- [ ] RTL for the in-house dataset
- [ ] RTL for EndoVis
- [ ] RTL for the SA-RARP subset

## Evaluation

To obtain the final image quality estimation, run:

```
python infer.py --source_path data/surgpose_sample --exp_name exp1
```

## Citation

If you find this code useful for your research, please use the following BibTeX entries:

```bibtex
@InProceedings{Yang_InstrumentSplatting_MICCAI2025,
        author = { Yang, Shuojue AND Wu, Zijian AND Hong, Mingxuan AND Li, Qian AND Shen, Daiyun AND Salcudean, Septimiu E. AND Jin, Yueming},
        title = { { Instrument-Splatting: Controllable Photorealistic Reconstruction of Surgical Instruments Using Gaussian Splatting } },
        booktitle = {proceedings of Medical Image Computing and Computer Assisted Intervention -- MICCAI 2025},
        year = {2025},
        publisher = {Springer Nature Switzerland},
        volume = {LNCS 15962},
        month = {September},
        page = {301 -- 311}
}

@misc{yang2026instrumentsplattingcontrollablesurgicalinstrument,
        title = {Instrument-Splatting++: Towards Controllable Surgical Instrument Digital Twin Using Gaussian Splatting},
        author = {Shuojue Yang and Zijian Wu and Chengjiaao Liao and Qian Li and Daiyun Shen and Chang Han Low and Septimiu E. Salcudean and Yueming Jin},
        year = {2026},
        eprint = {2603.22792},
        archivePrefix = {arXiv},
        primaryClass = {cs.RO},
        url = {https://arxiv.org/abs/2603.22792}
}
```

### Questions

For further question about the code or paper, welcome to create an issue, or contact 's.yang@u.nus.edu'
