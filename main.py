from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
import cloudinary
import cloudinary.uploader
from PIL import Image
import io
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="AgroScan Disease Detection API", version="1.0.0")

# ── CORS ───────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Cloudinary Config ──────────────────────────────────────────────────────
cloudinary.config(
    cloud_name="ddbsxs0bg",
    api_key="125691741986398",
    api_secret="c2SSJDyV2izvVxVUFk5pxdM3_Rw",
)

# ── Class Names (same as training) ────────────────────────────────────────
CLASS_NAMES = [
    'Citrus_Canker',
    'Citrus_Melanose',
    'Healthy',
    'blackspot',
    'greening',
]

# ── Recommendations ────────────────────────────────────────────────────────
RECOMMENDATIONS = {
    'Citrus_Canker':   'Apply copper-based bactericide. Remove infected leaves immediately. Avoid overhead irrigation.',
    'Citrus_Melanose': 'Spray with copper fungicide after rain. Prune dead wood. Improve air circulation.',
    'Healthy':         'Your crop looks healthy! Keep monitoring regularly.',
    'blackspot':       'Apply approved fungicide. Remove fallen infected fruit. Ensure good drainage.',
    'greening':        'No cure available. Remove infected tree to protect others. Control psyllid insects.',
}

# ── Image Transform (same as training) ────────────────────────────────────
eval_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

# ── Load EfficientNet-B0 Model ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(CLASS_NAMES))
    checkpoint = torch.load("model/best_model.pth", map_location=device)
    m.load_state_dict(checkpoint)
    m.to(device)
    m.eval()
    return m

print("Loading model...")
model = load_model()
print(f"Model loaded ✅  (device: {device})")

# ── Health Check ───────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "AgroScan API is running ✅", "version": "1.0.0"}

# ── Predict Endpoint ───────────────────────────────────────────────────────
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # 1️⃣ Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # 2️⃣ Upload to Cloudinary
        upload_result = cloudinary.uploader.upload(
            contents,
            folder="agroscan/",
            resource_type="image",
        )
        image_url = upload_result["secure_url"]

        # 3️⃣ Predict
        tensor = eval_transforms(image).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.nn.functional.softmax(logits, dim=1)
            confidence, predicted_idx = torch.max(probs, 1)

        disease        = CLASS_NAMES[predicted_idx.item()]
        confidence_pct = round(confidence.item() * 100, 2)

        # Top 3 predictions
        top3_probs, top3_idx = torch.topk(probs, 3)
        top3 = [
            {"class": CLASS_NAMES[idx.item()], "confidence": round(float(p.item() * 100), 2)}
            for p, idx in zip(top3_probs[0], top3_idx[0])
        ]

        return {
            "success":        True,
            "disease":        disease,
            "confidence":     confidence_pct,
            "recommendation": RECOMMENDATIONS.get(disease, "Consult an expert."),
            "image_url":      image_url,
            "is_healthy":     disease == "Healthy",
            "top3":           top3,
        }

    except Exception as e:
        return {"success": False, "error": str(e)}
