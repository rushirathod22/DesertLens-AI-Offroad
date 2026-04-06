# DesertLens AI: Offroad Semantic Segmentation 🏜️🦾

A high-performance semantic segmentation system fine-tuned for offroad and desert environments. Powered by an upgraded **NVIDIA Segformer (mit-b1)** architecture, this project targets challenging terrains and achieves high Mean IoU accuracy (> 0.54) on custom offroad classes. It features both a headless Python inference pipeline and a full-stack, real-time React visualization dashboard.

**Hackathon Submission Ready:** Features dynamic metrics tracking, GPU-accelerated inference, and an elegant dark-glass UI.

---

## 🚀 Features

*   **State-of-the-art AI:** Segformer `mit-b1` trained on 10 explicit desert/offroad classes (Sky, Landscape, Rocks, Logs, Lush Bushes, Dry Grass, etc.).
*   **Real-time Visualization:** Fast inference overlaying blending segmentation maps directly on raw images.
*   **Dual-Use Interface:** Use it programmatically or via the intuitive beautiful React web app.
*   **Actionable Metrics:** Interactive charts monitoring live confidence, system latency, and benchmark IoU performance.

---

## 🛠️ Prerequisites

Before you begin, ensure you have the following installed on your machine:
*   **Python 3.9+**
*   **Node.js (v16+)** & npm
*   A CUDA-compatible GPU (Highly recommended for optimal inference speed, but CPU is supported)

---

## 📥 1. Installation

**Clone the repository:**
```bash
git clone https://github.com/rushirathod22/DesertLens-AI-Offroad.git
cd DesertLens-AI-Offroad
```

---

## 🖥️ 2. Testing WITH the Website (Recommended)

The easiest way to visual the model's capabilities is through the provided web dashboard. This requires running both a backend model API and a frontend React server.

### Step 2a: Start the Backend (FastAPI Model Server)
Open a terminal and navigate to the backend directory:
```bash
cd desertlens-ai-main/backend

# Install required Python packages
pip install fastapi uvicorn torch torchvision transformers pillow opencv-python python-multipart numpy

# Start the inference server
python server.py
```
*The server will load the Segformer model into memory and bind to `http://localhost:8000`.*

### Step 2b: Start the Frontend (React UI)
Open a **new** terminal and navigate to the frontend directory:
```bash
cd desertlens-ai-main

# Install Node dependencies
npm install

# Start the development server
npm run dev
```

### Step 2c: View the App
Open your browser and navigate to: **http://localhost:8080**
Upload any offroad image (a sample is provided in the UI) and watch the AI instantly segment the terrain.

---

## ⚙️ 3. Testing WITHOUT the Website (Headless Python)

If you prefer to integrate the model directly into another pipeline or run terminal inference, you can load the fine-tuned weights using the `transformers` library.

**1. Install Dependencies:**
```bash
pip install torch torchvision transformers pillow numpy
```

**2. Python Inference Snippet:**
Create a Python script (e.g., `test_model.py`) in the root directory and use the following code:

```python
import torch
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation
from torchvision import transforms
from PIL import Image
import numpy as np

# 1. Setup device and Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/mit-b1",
    num_labels=10,
    ignore_mismatched_sizes=True
)

# 2. Load the Best Weights (Hero Run)
model_path = "Offroad_Segmentation_Scripts/runs_segformer_hero/best_segformer_model.pth"
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# 3. Prepare Image
image_path = "path_to_your_test_image.jpg" # Replace with your image!
image = Image.open(image_path).convert("RGB")

transform = transforms.Compose([
    transforms.Resize((256, 480)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
input_tensor = transform(image).unsqueeze(0).to(device)

# 4. Inference
with torch.no_grad():
    outputs = model(pixel_values=input_tensor)
    logits = outputs.logits
    # Upsample logic back to original image size
    upsampled_logits = F.interpolate(
        logits,
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False
    )
    prediction = torch.argmax(upsampled_logits, dim=1).squeeze().cpu().numpy()

# prediction is a 2D numpy array where each value (0-9) represents a specific class.
print("Inference Complete!")
print(f"Prediction Shape: {prediction.shape}")
print(f"Unique classes found in image: {np.unique(prediction)}")
```

---

## 📊 Class Mapping Glossary

If interacting with the model output directly, pixels are marked 0 through 9 representing:

| ID | Class Name      | Hex/Color Reference (UI) |
|----|-----------------|--------------------------|
| 0  | Background      | Black                    |
| 1  | Trees           | Forest Green             |
| 2  | Lush Bushes     | Spring Green             |
| 3  | Dry Grass       | Khaki                    |
| 4  | Dry Bushes      | Dark Goldenrod           |
| 5  | Ground Clutter  | Sienna                   |
| 6  | Logs            | Dark Brown               |
| 7  | Rocks           | Gray                     |
| 8  | Landscape       | Tan                      |
| 9  | Sky             | Sky Blue                 |

---

*Built for the Offroad AI Hackathon*
