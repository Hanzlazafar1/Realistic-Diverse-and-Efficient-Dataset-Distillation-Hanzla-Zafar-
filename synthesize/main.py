# synthesize/main.py

import torch
from torchvision import models, datasets, transforms
from tqdm import tqdm
import os
from utils.utils import set_seed, ensure_dir
from synthesize.patch_selection import kmeans_patch_selection, hybrid_kmeans_selection

def main(args):
    print(f"\n🔹 Starting RDED synthesis on {args.subset}\n")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️  Using device: {device}")
    set_seed(args.seed)

    # 1️⃣ Load pretrained teacher model
    print("📚 Loading pretrained teacher model (ResNet18)...")
    teacher = models.resnet18(pretrained=True).to(device)
    teacher.eval()

    # 2️⃣ Create folder to save synthetic data
    ensure_dir(args.syn_data_path)

    # 3️⃣ Load training dataset
    if not os.path.exists(args.train_dir):
        raise FileNotFoundError(f"Training directory not found: {args.train_dir}")
    
    transform = transforms.Compose([
        transforms.Resize((args.input_size, args.input_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])
    train_data = datasets.ImageFolder(root=args.train_dir, transform=transform)
    train_loader = torch.utils.data.DataLoader(
        train_data, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=args.workers
    )
    
    print(f"📂 Loaded {len(train_data)} training images from {args.train_dir}")

    # 4️⃣ Extract & score patches
    print("\n🧩 Extracting and scoring patches from training data...")
    class_patches = {i: [] for i in range(args.nclass)}

    for images, labels in tqdm(train_loader, desc="Processing batches"):
        images, labels = images.to(device), labels.to(device)
        
        with torch.no_grad():
            outputs = teacher(images)
            conf, preds = torch.max(torch.softmax(outputs, dim=1), dim=1)

        # Store patches with confidence scores
        for img, label, score in zip(images, labels, conf):
            cls = label.item()
            class_patches[cls].append((score.item(), img.cpu()))

    print(f"\n📦 Collected patches per class:")
    for cls, patches in class_patches.items():
        print(f"   Class {cls}: {len(patches)} patches")

    # 5️⃣ Select top patches using K-Means clustering
    print(f"\n🎯 Selecting {args.ipc} diverse patches per class using K-Means...\n")
    
    distilled_images = []
    distilled_count = 0
    
    for cls, patches in class_patches.items():
        print(f"Class {cls}:")
        
        if len(patches) == 0:
            print(f"  ⚠️  Warning: No patches found for class {cls}")
            continue
        
        # Choose selection method
        if args.use_hybrid_kmeans:
            # Hybrid: confidence filtering + K-Means
            selected_patches = hybrid_kmeans_selection(
                patches, 
                args.ipc, 
                teacher, 
                device,
                top_k_ratio=args.kmeans_top_k_ratio
            )
        else:
            # Pure K-Means on all patches
            selected_patches = kmeans_patch_selection(
                patches, 
                args.ipc, 
                teacher, 
                device
            )
        
        # Save selected patches
        for i, patch in enumerate(selected_patches):
            save_path = os.path.join(args.syn_data_path, f"class{cls}_img{i}.pt")
            torch.save(patch, save_path)
            distilled_images.append(save_path)
            distilled_count += 1

    print(f"\n✅ Successfully created {distilled_count} distilled images")
    print(f"   Saved to: {args.syn_data_path}\n")
    
    # Verify files were created
    if distilled_count == 0:
        raise RuntimeError("No synthetic images were created!")
    
    return distilled_count
