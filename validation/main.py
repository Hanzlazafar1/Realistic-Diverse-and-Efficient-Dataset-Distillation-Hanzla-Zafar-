import torch
from torch import nn, optim
from torchvision import models
from tqdm import tqdm
import os

def main(args):
    print(f"🔹 Starting student training (validation) on {args.subset}\n")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🖥️  Using device: {device}")

    # 1️⃣ Load distilled synthetic dataset
    if not os.path.exists(args.syn_data_path):
        raise FileNotFoundError(f"Synthetic data directory not found: {args.syn_data_path}")
    
    print(f"📂 Loading synthetic data from {args.syn_data_path}...")
    synthetic_images, labels = [], []
    
    pt_files = [f for f in os.listdir(args.syn_data_path) if f.endswith(".pt")]
    if len(pt_files) == 0:
        raise FileNotFoundError(f"No .pt files found in {args.syn_data_path}")
    
    for file in pt_files:
        tensor = torch.load(os.path.join(args.syn_data_path, file))
        synthetic_images.append(tensor)
        cls_id = int(file.split("_")[0].replace("class", ""))
        labels.append(cls_id)

    X = torch.stack(synthetic_images).to(device)
    y = torch.tensor(labels).to(device)
    
    print(f"   Loaded {len(synthetic_images)} synthetic images")

    # 2️⃣ Load student model
    print(f"\n🎓 Initializing student model (ResNet18)...")
    student = models.resnet18(num_classes=args.nclass).to(device)

    # 3️⃣ Define loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(student.parameters(), lr=args.adamw_lr)

    # 4️⃣ Train student on synthetic data
    print(f"\n🚀 Training student model for {args.re_epochs} epochs...\n")
    
    for epoch in tqdm(range(args.re_epochs), desc="Training progress"):
        student.train()
        optimizer.zero_grad()
        outputs = student(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        # Calculate accuracy on synthetic data
        with torch.no_grad():
            _, predicted = torch.max(outputs, 1)
            correct = (predicted == y).sum().item()
            accuracy = 100.0 * correct / len(y)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            tqdm.write(f"Epoch [{epoch+1:3d}/{args.re_epochs}] Loss={loss.item():.4f} | Accuracy={accuracy:.2f}%")

    # 5️⃣ Save trained student model
    model_path = os.path.join(args.syn_data_path, "student_model.pth")
    torch.save(student.state_dict(), model_path)
    
    # Verify model was saved
    if not os.path.exists(model_path):
        raise RuntimeError(f"Failed to save model at {model_path}")
    
    print(f"\n✅ Training finished!")
    print(f"   Final Loss: {loss.item():.4f}")
    print(f"   Final Accuracy on Synthetic Data: {accuracy:.2f}%")
    print(f"   Model saved at: {model_path}\n")
    
    return {"loss": loss.item(), "accuracy": accuracy, "model_path": model_path}

