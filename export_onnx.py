# train/export_onnx.py
from pathlib import Path
import json, torch, torch.nn as nn
from torchvision import models

# Paths
ROOT = Path(__file__).resolve().parents[1]     # -> .../skin-app/skin-app
SAVE = ROOT / "models"
CKPT_PATH = SAVE / "best_model.pt"
CLASSES_PATH = SAVE / "classes.json"
ONNX_PATH = SAVE / "best_model.onnx"

# Load checkpoint + classes
ckpt = torch.load(CKPT_PATH, map_location="cpu")
classes = json.loads(CLASSES_PATH.read_text())
num_classes = len(classes)
model_name = ckpt.get("name", "efficientnet_b0")

# Rebuild the exact architecture
if model_name == "efficientnet_b0":
    m = models.efficientnet_b0(weights=None)
    in_features = m.classifier[1].in_features
    m.classifier[1] = nn.Linear(in_features, num_classes)
elif model_name == "mobilenet_v3_large":
    m = models.mobilenet_v3_large(weights=None)
    in_features = m.classifier[-1].in_features
    m.classifier[-1] = nn.Linear(in_features, num_classes)
else:
    raise ValueError(f"Unsupported model_name in ckpt: {model_name}")

m.load_state_dict(ckpt["model"])
m.eval()

# Dummy input size must match your inference preprocess (3x256x256)
dummy = torch.randn(1, 3, 256, 256)

torch.onnx.export(
    m, dummy, ONNX_PATH,
    input_names=["input"], output_names=["logits"],
    opset_version=12,
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}
)

print(f"Exported ONNX to: {ONNX_PATH}")
