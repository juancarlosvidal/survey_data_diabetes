# Setup Instructions - Diabi Project

## Mac ARM (M1/M2/M3)

### 1. Create the conda environment

```bash
# Option A: Create environment and install everything at once (RECOMMENDED)
conda create -n diabi python=3.10 pytorch torchvision torchaudio numpy pandas scipy scikit-learn matplotlib seaborn jupyter jupyterlab notebook imbalanced-learn statsmodels -c pytorch -y

# Option B: Step by step
conda create -n diabi python=3.10 -y
conda activate diabi
conda install pytorch torchvision torchaudio -c pytorch -y
conda install numpy pandas scipy scikit-learn matplotlib seaborn -y
conda install jupyter jupyterlab notebook -y
conda install imbalanced-learn statsmodels -y
```

### 2. Activate the environment

```bash
conda activate diabi
```

### 3. Verify the installation

```bash
# Verify that everything is installed correctly
python check_device.py
```

This script will show:
- PyTorch version
- Whether MPS (Apple GPU) is available
- Which device is being used (MPS, CUDA or CPU)
- A quick tensor operations test

### 4. Quick package verification

```bash
python -c "import torch; import numpy; import pandas; import sklearn; print('✓ All packages installed correctly')"
```

## GPU Support on Mac ARM

The code has been modified to automatically support:
- **MPS** (Metal Performance Shaders) - Apple GPU on Mac ARM
- **CUDA** - NVIDIA GPU
- **CPU** - As fallback

The `get_device()` function in [utils.py](utils.py) automatically detects the best available device.

## Modified files

The following files have been updated to use automatic device detection:
- [utils.py](utils.py) - `get_device()` function added
- [train.py](train.py)
- [test_sim.py](test_sim.py)
- [test_real.py](test_real.py)
- [models.py](models.py)

## Usage

Once the environment is set up:

```bash
# Activate environment
conda activate diabi

# Run tests
python test_sim.py
python test_real.py

# Or use Jupyter notebooks
jupyter notebook
```

## Deactivate the environment

```bash
conda deactivate
```

## Remove the environment (if needed)

```bash
conda env remove -n diabi
```
