# Weather-ML (PyTorch LSTM) — Quick Start

## Prereqs
- Python (any supported version). If you used a venv, activate it.
- Recommended: create & activate a venv before installing packages.

### Windows (PowerShell) example:
```powershell
cd C:\Users\Dell\weather-ml

# If you don't have a venv:
py -3 -m venv venv
venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip setuptools wheel

# Install packages
pip install -r requirements.txt

# If pip install torch fails, try the CPU wheels:
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
