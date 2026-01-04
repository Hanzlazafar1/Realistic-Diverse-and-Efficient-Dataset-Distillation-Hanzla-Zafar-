import torch
import argparse
import os
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="Evaluate Student Model on Test Data")
    parser.add_argument("--test-dir", type=str, default="./cifar10/test/", help="Path to test dataset")
    parser.add_argument("--model-path", type=str, default="./synthetic_data/student_model.pth", help="Path to trained student model")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for evaluation")
    parser.add_argument("--num-classes", type=int, default=10, help="Number of classes")
    args = parser.parse_args()

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")

    # Load test dataset
    if not os.path.exists(args.test_dir):
        raise FileNotFoundError(f"Test directory not found: {args.test_dir}")

    print(f"📂 Loading test data from {args.test_dir}...")
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    ])
    
    test_dataset = datasets.ImageFolder(root=args.test_dir, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    print(f"   Loaded {len(test_dataset)} test images")

    # Load model
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model file not found: {args.model_path}")

    print(f"🎓 Loading student model from {args.model_path}...")
    model = models.resnet18(num_classes=args.num_classes)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    # Evaluation
    print("🚀 Starting evaluation...")
    all_preds = []
    all_labels = []
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total
    print(f"\n✅ Evaluation complete!")
    print(f"📊 Accuracy on test set: {accuracy:.2f}%")
    
    # Classification Report
    print("\n📝 Classification Report:")
    class_names = test_dataset.classes
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

if __name__ == "__main__":
    main()
