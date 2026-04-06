"""
Segformer Inference & Testing Script
Loads the trained Segformer model and runs inference on testing images.
"""

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
import cv2
from transformers import SegformerForSemanticSegmentation

# ============================================================================
# Mapping from new class IDs back to color maps (for visualization)
# ============================================================================
class_colors = {
    0: (0, 0, 0),          # Background - Black
    1: (0, 128, 0),        # Trees - Dark Green
    2: (0, 255, 0),        # Lush Bushes - Light Green
    3: (255, 255, 0),      # Dry Grass - Yellow
    4: (184, 134, 11),     # Dry Bushes - Dark Goldenrod
    5: (160, 82, 45),      # Ground Clutter - Sienna
    6: (139, 69, 19),      # Logs - Saddle Brown
    7: (128, 128, 128),    # Rocks - Gray
    8: (210, 180, 140),    # Landscape - Tan
    9: (135, 206, 235)     # Sky - Sky Blue
}

def decode_segmentation(mask):
    """Convert class IDs to RGB image."""
    r = np.zeros_like(mask).astype(np.uint8)
    g = np.zeros_like(mask).astype(np.uint8)
    b = np.zeros_like(mask).astype(np.uint8)

    for class_id, color in class_colors.items():
        idx = mask == class_id
        r[idx] = color[0]
        g[idx] = color[1]
        b[idx] = color[2]

    rgb_mask = np.stack([r, g, b], axis=2)
    return Image.fromarray(rgb_mask)

# ============================================================================
# Main Inference Function
# ============================================================================
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Configuration mapped to our training dimensions
    w = 480
    h = 256

    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "runs_segformer_finetuned", "best_segformer_model.pth")
    test_dir = os.path.join(script_dir, '..', 'Offroad_Segmentation_testImages', 'Offroad_Segmentation_testImages', 'Color_Images')
    output_dir = os.path.join(script_dir, 'test_results_segformer')
    
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(test_dir):
        print(f"Error: Could not find testing directory at '{test_dir}'")
        return

    if not os.path.exists(model_path):
        print(f"Error: Could not find trained model at '{model_path}'. Ensure training is complete.")
        return

    # Transforms (Must match training sequence)
    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("Loading Segformer model...")
    id2label = {str(i): str(i) for i in range(10)}
    label2id = {str(i): i for i in range(10)}
    
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b0",
        num_labels=10,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True
    )
    
    # Load trained weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print("Model loaded successfully.")

    # Process testing images
    test_images = [f for f in os.listdir(test_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    print(f"Found {len(test_images)} images for testing.")

    with torch.no_grad():
        for filename in test_images:
            img_path = os.path.join(test_dir, filename)
            
            # Load and preprocess
            original_image = Image.open(img_path).convert("RGB")
            orig_w, orig_h = original_image.size
            
            input_tensor = transform(original_image).unsqueeze(0).to(device)
            
            # Inference
            outputs = model(input_tensor)
            logits = outputs.logits
            
            # Interpolate to original resolution
            logits_upsampled = torch.nn.functional.interpolate(
                logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False
            )
            
            preds = torch.argmax(logits_upsampled, dim=1).squeeze(0).cpu().numpy()
            
            # Color decoding
            pred_rgb = decode_segmentation(preds)
            
            # Save base output
            out_path = os.path.join(output_dir, f"pred_{filename}")
            pred_rgb.save(out_path)
            
            # Optional: Create blended image
            blend = Image.blend(original_image, pred_rgb, alpha=0.5)
            blend_out_path = os.path.join(output_dir, f"blend_{filename}")
            blend.save(blend_out_path)
            
            print(f"Processed: {filename}")

    print(f"\nInference complete! Results saved to: {output_dir}")

if __name__ == "__main__":
    main()
