import argparse
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import transforms

from model import SimpleCNN
from utils import (
    IMAGE_SIZE,
    MEAN,
    STD,
    MODELS_DIR,
    PREDICTIONS_DIR,
    TEST_DIR,
    get_device,
    load_json,
)



def build_prediction_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def load_model(device, class_names):
    """Load trained model once."""
    model = SimpleCNN(num_classes=len(class_names)).to(device)

    model_path = MODELS_DIR / "best_cnn_model.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    return model


def predict_single_image(image_path: Path):
    device = get_device()

    class_names = load_json(MODELS_DIR / "class_names.json")
    model = load_model(device, class_names)

   
    bgr_image = cv2.imread(str(image_path))
    if bgr_image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_image)

    transform = build_prediction_transform()
    image_tensor = transform(pil_image).unsqueeze(0).to(device)

    
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted_index = torch.max(probs, dim=1)

    predicted_class = class_names[predicted_index.item()]
    confidence_value = confidence.item()

    print("\n🧠 Prediction Result")
    print(f"Class: {predicted_class}")
    print(f"Confidence: {confidence_value:.4f}")

    # 🖼 Save result image
    output_image = bgr_image.copy()
    label_text = f"{predicted_class} ({confidence_value:.2f})"

    cv2.putText(
        output_image,
        label_text,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    save_path = PREDICTIONS_DIR / f"prediction_{image_path.stem}.jpg"
    cv2.imwrite(str(save_path), output_image)

    print("💾 Saved:", save_path)


def get_default_test_image():
    image_paths = sorted(TEST_DIR.glob("*/*.*"))
    if not image_paths:
        raise FileNotFoundError("No test images found. Run dataset pipeline first.")
    return image_paths[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_path", type=str, default=None)

    args = parser.parse_args()

    image_path = Path(args.image_path) if args.image_path else get_default_test_image()

    print("📷 Using image:", image_path)
    predict_single_image(image_path)


if __name__ == "__main__":
    main()