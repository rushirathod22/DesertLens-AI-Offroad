import os
import argparse
import torch
import cv2
import numpy as np
from PIL import Image
from transformers import SegformerForSemanticSegmentation
from torchvision import transforms

def predict_single_image(image_path, model_path, output_dir, device="cuda" if torch.cuda.is_available() else "cpu"):
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    print(f"Using device: {device}")
    w, h = 480, 256
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("Loading model...")
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b0", 
        num_labels=10, 
        ignore_mismatched_sizes=True
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    print(f"Processing image: {image_path}")
    image = Image.open(image_path).convert("RGB")
    original_size = image.size 

    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(pixel_values=input_tensor)
        logits = outputs.logits
        upsampled_logits = torch.nn.functional.interpolate(
            logits,
            size=original_size[::-1], 
            mode="bilinear",
            align_corners=False
        )
        prediction = upsampled_logits.argmax(dim=1).squeeze().cpu().numpy()

    # Generate colored mask
    color_map = np.array([
        [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128],
        [128, 0, 128], [0, 128, 128], [128, 128, 128], [64, 0, 0], [192, 0, 0]
    ])
    color_mask = color_map[prediction % 10].astype(np.uint8)

    # Save outputs
    base_name = os.path.basename(image_path)
    pred_path = os.path.join(output_dir, f"custom_pred_{base_name}")
    blend_path = os.path.join(output_dir, f"custom_blend_{base_name}")

    cv2.imwrite(pred_path, cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR))

    # Blend
    original_cv2 = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    blended = cv2.addWeighted(original_cv2, 0.6, cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR), 0.4, 0)
    cv2.imwrite(blend_path, blended)

    print(f"Success! Saved to {output_dir}")
    print(f"- Prediction Map: {pred_path}")
    print(f"- Alpha Blend:    {blend_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Segformer on a custom image")
    parser.add_argument("--image", type=str, required=True, help="Path to the custom test image")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "runs_segformer", "best_segformer_model.pth")
    output_dir = os.path.join(script_dir, "custom_results")

    predict_single_image(args.image, model_path, output_dir)
