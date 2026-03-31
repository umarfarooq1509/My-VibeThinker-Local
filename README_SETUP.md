# VibeThinker - Local setup notes (Windows, bash)

This file contains step-by-step instructions the automated helper will run to set up a Python environment and perform a quick inference smoke test using your GTX 1660 Super (6GB VRAM).

Conda-first plan (preferred)

1) Create and activate a conda environment with Python 3.11

```bash
conda create -n vibethinker python=3.11 -y
conda activate vibethinker
```

2) Install PyTorch with CUDA 13.0 and other packages

```bash
conda install -c pytorch -c nvidia pytorch torchvision torchaudio pytorch-cuda=13.0 -y
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

3) Optional: download model weights (Hugging Face)

```bash
mkdir -p models
cd models
git lfs install
git clone https://huggingface.co/WeiboAI/VibeThinker-1.5B
```

4) Run quick smoke test

```bash
cd E:/UMAR/VibeThinker/VibeThinker
python run_infer.py
```

Pip fallback (if conda not available)

1) Create a venv with the system Python 3.11

```bash
py -3.11 -m venv venv
source ./venv/Scripts/activate
```

2) Install PyTorch - use the official selector if this command fails

```bash
# Try to install CUDA 13 wheel (may need adjustment):
pip install --upgrade pip setuptools wheel
pip install --index-url https://download.pytorch.org/whl/cu13 torch torchvision torchaudio
pip install -r requirements.txt
```

3) Then run the same `python run_infer.py` smoke test.

If you prefer, the assistant will run the conda flow automatically and fall back to pip if needed. Respond with 'yes' to proceed or 'no' to stop.