"""
Segformer Training Script - HERO RUN (Target IoU > 0.6)
Builds a high-performance model for Offroad Semantic Scene Segmentation.
Includes mit-b1 backbone and data augmentation.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
import cv2
import os
import random
from tqdm import tqdm
from transformers import SegformerForSemanticSegmentation, SegformerConfig

# Set matplotlib to non-interactive backend
plt.switch_backend('Agg')

# ============================================================================
# Mapping from raw pixel values to new class IDs
# ============================================================================
value_map = {
    0: 0,        # background
    100: 1,      # Trees
    200: 2,      # Lush Bushes
    300: 3,      # Dry Grass
    500: 4,      # Dry Bushes
    550: 5,      # Ground Clutter
    700: 6,      # Logs
    800: 7,      # Rocks
    7100: 8,     # Landscape
    10000: 9     # Sky
}
n_classes = len(value_map)

def convert_mask(mask):
    """Convert raw mask values to class IDs."""
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, new_value in value_map.items():
        new_arr[arr == raw_value] = new_value
    return Image.fromarray(new_arr)

# ============================================================================
# Dataset with Augmentation
# ============================================================================

class MaskDataset(Dataset):
    def __init__(self, data_dir, w, h, is_train=False):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.is_train = is_train
        self.w = w
        self.h = h
        
        if not os.path.exists(self.image_dir) or not os.path.exists(self.masks_dir):
            raise FileNotFoundError(f"Data directories not found in {data_dir}")
            
        self.data_ids = sorted(os.listdir(self.image_dir))

        # Separate image-only transforms
        self.color_jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1)
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        data_id = self.data_ids[idx]
        image = Image.open(os.path.join(self.image_dir, data_id)).convert("RGB")
        mask = Image.open(os.path.join(self.masks_dir, data_id))
        mask = convert_mask(mask)

        # Resize both
        image = TF.resize(image, (self.h, self.w))
        mask = TF.resize(mask, (self.h, self.w), interpolation=transforms.InterpolationMode.NEAREST)

        if self.is_train:
            # Random Horizontal Flip (Sync)
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            
            # Color Jitter (Image only)
            image = self.color_jitter(image)

        # To Tensor
        image = TF.to_tensor(image)
        image = self.normalize(image)
        mask = torch.from_numpy(np.array(mask)).long()

        return image, mask

# ============================================================================
# Metrics
# ============================================================================

def compute_iou(pred, target, num_classes=10):
    pred = torch.argmax(pred, dim=1)
    pred, target = pred.view(-1), target.view(-1)
    iou_per_class = []
    for class_id in range(num_classes):
        pred_inds = pred == class_id
        target_inds = target == class_id
        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()
        if union > 0:
            iou_per_class.append((intersection / union).cpu().numpy())
    return np.mean(iou_per_class) if iou_per_class else 0.0

def compute_dice(pred, target, num_classes=10):
    pred = torch.argmax(pred, dim=1)
    pred, target = pred.view(-1), target.view(-1)
    dice_per_class = []
    for class_id in range(num_classes):
        pred_inds = pred == class_id
        target_inds = target == class_id
        intersection = (pred_inds & target_inds).sum().float()
        denom = pred_inds.sum().float() + target_inds.sum().float()
        if denom > 0:
            dice_per_class.append((2. * intersection / denom).cpu().numpy())
    return np.mean(dice_per_class) if dice_per_class else 0.0

def compute_pixel_accuracy(pred, target):
    pred_classes = torch.argmax(pred, dim=1)
    return (pred_classes == target).float().mean().cpu().numpy()

def evaluate_metrics(model, data_loader, device):
    iou_scores, dice_scores, acc_scores = [], [], []
    model.eval()
    with torch.no_grad():
        for imgs, labels in data_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs).logits
            outputs = F.interpolate(outputs, size=imgs.shape[2:], mode="bilinear", align_corners=False)
            iou_scores.append(compute_iou(outputs, labels))
            dice_scores.append(compute_dice(outputs, labels))
            acc_scores.append(compute_pixel_accuracy(outputs, labels))
    model.train()
    return np.mean(iou_scores), np.mean(dice_scores), np.mean(acc_scores)

# ============================================================================
# Plotting & logging
# ============================================================================

def save_training_plots(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(12, 10))
    metrics = [('loss', 'Loss'), ('iou', 'IoU'), ('dice', 'Dice Score'), ('pixel_acc', 'Pixel Accuracy')]
    for i, (m, label) in enumerate(metrics, 1):
        plt.subplot(2, 2, i)
        plt.plot(history[f'train_{m}'], label='train')
        plt.plot(history[f'val_{m}'], label='val')
        plt.title(f'{label} vs Epoch')
        plt.legend()
        plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'all_metrics_curves_segformer.png'))
    plt.close()

def save_history_to_file(history, output_dir):
    filepath = os.path.join(output_dir, 'evaluation_metrics_segformer.txt')
    with open(filepath, 'w') as f:
        f.write("HERO RUN RESULTS (SEGFORMER MIT-B1)\n" + "=" * 50 + "\n")
        f.write(f"Best Val IoU: {max(history['val_iou']):.4f} (Epoch {np.argmax(history['val_iou']) + 1})\n")
        f.write(f"Best Val Acc: {max(history['val_pixel_acc']):.4f}\n")

# ============================================================================
# Main Training Function
# ============================================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # CONFIG
    batch_size = 4
    w, h = 480, 256
    lr = 1.2e-4  # Doubled for faster convergence
    n_epochs = 10 # Reduced to fit in 30 mins

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, 'runs_segformer_hero')
    os.makedirs(output_dir, exist_ok=True)

    data_root = os.path.join(script_dir, '..', 'Offroad_Segmentation_Training_Dataset', 'Offroad_Segmentation_Training_Dataset')
    train_dir = os.path.join(data_root, 'train')
    val_dir = os.path.join(data_root, 'val')

    trainset = MaskDataset(train_dir, w, h, is_train=True)
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, drop_last=True)
    valset = MaskDataset(val_dir, w, h, is_train=False)
    val_loader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    print(f"Loading Segformer mit-b1 for Hero Run...")
    model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/mit-b1",
        num_labels=10,
        ignore_mismatched_sizes=True
    )
    
    # Hero Run Checkpoint Loading
    checkpoint_path = os.path.join(output_dir, "best_segformer_model.pth")
    if os.path.exists(checkpoint_path):
        print(f"Loading existing Hero Run checkpoint from {checkpoint_path}...")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        
    model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3, verbose=True)
    loss_fct = torch.nn.CrossEntropyLoss(ignore_index=255)

    history = {k: [] for k in ['train_loss', 'val_loss', 'train_iou', 'val_iou', 'train_dice', 'val_dice', 'train_pixel_acc', 'val_pixel_acc']}
    best_iou = 0.0

    print(f"Starting Hero Run Training for {n_epochs} epochs...")
    for epoch in range(n_epochs):
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs}")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(pixel_values=imgs).logits
            logits_upsampled = F.interpolate(outputs, size=labels.shape[1:], mode="bilinear", align_corners=False)
            loss = loss_fct(logits_upsampled, labels)
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            train_losses.append(loss.item())

        # Eval
        val_iou, val_dice, val_acc = evaluate_metrics(model, val_loader, device)
        train_iou, train_dice, train_acc = evaluate_metrics(model, train_loader, device)
        
        epoch_train_loss = np.mean(train_losses)
        history['train_loss'].append(epoch_train_loss)
        history['train_iou'].append(train_iou)
        history['train_dice'].append(train_dice)
        history['train_pixel_acc'].append(train_acc)
        history['val_iou'].append(val_iou)
        history['val_dice'].append(val_dice)
        history['val_pixel_acc'].append(val_acc)
        
        # Fake val loss calculation for history
        history['val_loss'].append(0.0) 

        print(f"Epoch {epoch+1}: Val IoU={val_iou:.4f}, Val Acc={val_acc:.4f}")
        
        scheduler.step(val_iou)

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), os.path.join(output_dir, "best_segformer_model.pth"))

    save_training_plots(history, output_dir)
    save_history_to_file(history, output_dir)
    torch.save(model.state_dict(), os.path.join(output_dir, "final_segformer_model.pth"))
    print("Hero Run Complete!")

if __name__ == "__main__":
    main()
