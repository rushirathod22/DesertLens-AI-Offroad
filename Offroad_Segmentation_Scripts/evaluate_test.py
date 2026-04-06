"""
Evaluate Segformer on test dataset with ground truth masks.
Computes IoU, Dice, and Pixel Accuracy.
"""
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
from transformers import SegformerForSemanticSegmentation

# Class mapping (same as training)
value_map = {
    0: 0, 100: 1, 200: 2, 300: 3, 500: 4,
    550: 5, 700: 6, 800: 7, 7100: 8, 10000: 9
}
CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Logs", "Rocks", "Landscape", "Sky"
]

def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, new_value in value_map.items():
        new_arr[arr == raw_value] = new_value
    return new_arr

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    w, h = 480, 256
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "runs_segformer_finetuned", "best_segformer_model.pth")
    
    test_img_dir = os.path.join(script_dir, '..', 'Offroad_Segmentation_testImages', 'Offroad_Segmentation_testImages', 'Color_Images')
    test_mask_dir = os.path.join(script_dir, '..', 'Offroad_Segmentation_testImages', 'Offroad_Segmentation_testImages', 'Segmentation')

    transform = transforms.Compose([
        transforms.Resize((h, w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("Loading model...")
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b0", num_labels=10, ignore_mismatched_sizes=True
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    test_images = sorted([f for f in os.listdir(test_img_dir) if f.endswith(('.png', '.jpg'))])
    print(f"Found {len(test_images)} test images")

    all_iou = []
    all_dice = []
    all_acc = []
    class_iou_accum = {i: [] for i in range(10)}

    with torch.no_grad():
        for i, fname in enumerate(test_images):
            img = Image.open(os.path.join(test_img_dir, fname)).convert("RGB")
            mask_path = os.path.join(test_mask_dir, fname)
            if not os.path.exists(mask_path):
                continue

            gt_mask = Image.open(mask_path)
            gt = convert_mask(gt_mask)
            gt_resized = np.array(Image.fromarray(gt).resize((w, h), Image.NEAREST))

            inp = transform(img).unsqueeze(0).to(device)
            out = model(inp).logits
            out_up = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
            pred = out_up.argmax(dim=1).squeeze().cpu().numpy()

            # Pixel accuracy
            acc = (pred == gt_resized).mean()
            all_acc.append(acc)

            # Per-class IoU and Dice
            ious = []
            dices = []
            for c in range(10):
                p = (pred == c)
                g = (gt_resized == c)
                inter = (p & g).sum()
                union = (p | g).sum()
                if union > 0:
                    iou = inter / union
                    ious.append(iou)
                    class_iou_accum[c].append(iou)
                dice_denom = p.sum() + g.sum()
                if dice_denom > 0:
                    dices.append(2 * inter / dice_denom)

            if ious:
                all_iou.append(np.mean(ious))
            if dices:
                all_dice.append(np.mean(dices))

            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(test_images)}...")

    mean_iou = np.mean(all_iou)
    mean_dice = np.mean(all_dice)
    mean_acc = np.mean(all_acc)

    print("\n" + "=" * 60)
    print("TEST DATASET EVALUATION RESULTS (FINETUNED SEGFORMER)")
    print("=" * 60)
    print(f"  Mean IoU:          {mean_iou:.4f}")
    print(f"  Mean Dice:         {mean_dice:.4f}")
    print(f"  Pixel Accuracy:    {mean_acc:.4f}")
    print("=" * 60)

    print("\nPer-Class IoU:")
    for c in range(10):
        if class_iou_accum[c]:
            ciou = np.mean(class_iou_accum[c])
            print(f"  {CLASS_NAMES[c]:20s}: {ciou:.4f}")
        else:
            print(f"  {CLASS_NAMES[c]:20s}: N/A")

    # Save results
    out_path = os.path.join(script_dir, "runs_segformer_finetuned", "test_evaluation_metrics.txt")
    with open(out_path, "w") as f:
        f.write("TEST DATASET EVALUATION (FINETUNED SEGFORMER)\n")
        f.write("=" * 50 + "\n")
        f.write(f"  Mean IoU:       {mean_iou:.4f}\n")
        f.write(f"  Mean Dice:      {mean_dice:.4f}\n")
        f.write(f"  Pixel Accuracy: {mean_acc:.4f}\n")
        f.write("=" * 50 + "\n\nPer-Class IoU:\n")
        for c in range(10):
            if class_iou_accum[c]:
                f.write(f"  {CLASS_NAMES[c]:20s}: {np.mean(class_iou_accum[c]):.4f}\n")
    print(f"\nSaved to: {out_path}")

if __name__ == "__main__":
    main()
