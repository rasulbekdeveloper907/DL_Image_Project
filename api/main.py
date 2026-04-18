import sys
from pathlib import Path

# root path qo‘shamiz
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from fastapi import FastAPI, UploadFile, File
import torch
from PIL import Image
import io
from torchvision import transforms

from src.model import SimpleCNN
from src.utils import load_json, IMAGE_SIZE, MEAN, STD, MODELS_DIR

app = FastAPI()

device = "cpu"

class_names = load_json(MODELS_DIR / "class_names.json")

model = SimpleCNN(num_classes=len(class_names))
model.load_state_dict(
    torch.load(MODELS_DIR / "best_cnn_model.pth", map_location=device)
)
model.eval()

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

@app.get("/")
def home():
    return {"message": "Dog vs Frog API is running 🚀"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        pred = torch.argmax(output, dim=1).item()

    return {"class": class_names[pred]}