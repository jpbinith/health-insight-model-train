Health-Insight: Skin Disease Classifier (Training + ONNX Export)

Transfer-learning pipeline for classifying skin conditions using EfficientNet-B0 (or MobileNetV3).
Includes training, evaluation, metrics export, and conversion of the best PyTorch checkpoint to ONNX for Node/edge inference.

Repo structure

.
├─ train/
│  ├─ train.py               # main training/eval script (saves best_model.pt + metrics.json+ confusion_matrix.csv)
│  └─ export_onnx.py         # convert best_model.pt → ONNX 
├─ models/                   # outputs: best_model.pt, classes.json, metrics.json, confusion_matrix.csv, *.onnx.
        
Requirements

Python 3.10+

PyTorch + TorchVision

scikit-learn, numpy, pillow

(for export) onnx and onnxruntime (optional but recommended)

# Windows PowerShell (recommended to use a venv)
python -m venv .venv
. .venv/Scripts/Activate.ps1

pip install --upgrade pip
pip install torch torchvision scikit-learn numpy pillow
# export tools
pip install onnx onnxruntime

data layout
data/SkinDisease/
├─ train/
│  ├─ Acne/
│  ├─ Actinic_Keratosis/
│  └─ ...
└─ test/
   ├─ Acne/
   ├─ Actinic_Keratosis/
   └─ ...
download the data from the kaggle - https://www.kaggle.com/datasets/pacificrm/skindiseasedataset/data    and put it in local folder.

Train & evaluate

Configuration is set inside train/train.py (top of the file). Defaults used for the reported run:

MODEL_NAME = "efficientnet_b0"

IMG_SIZE = 256

BATCH_SIZE = 16

EPOCHS = 20

Warm-up: freeze backbone for 2 epochs (LR_HEAD = 3e-4)

Fine-tune: unfreeze all, LR_FULL = 1e-4 with ReduceLROnPlateau

Val split: 15% of the training set (rest for training)

Loss: Cross-Entropy + class weights + label smoothing 0.05

Run:

# from repo root
python train/train.py


Outputs (saved to models/):

best_model.pt (weights + meta)

classes.json

metrics.json (includes per-class precision/recall/F1, macro/weighted)

confusion_matrix.csv

Convert to ONNX
python train/export_onnx.py ^
  --ckpt models/best_model.pt ^
  --out  models/model.onnx ^
  --model efficientnet_b0 ^
  --num-classes 20 ^
  --img-size 256