import argparse

# Create argument parser
parser = argparse.ArgumentParser(description='Dataset Distillation Arguments')

# ==== SYNTHESIS PHASE ====
parser.add_argument("--arch-name", type=str, default="resnet18",
                    help="Teacher architecture name")
parser.add_argument("--subset", type=str, default="cifar10",
                    help="Dataset name (e.g., cifar10)")
parser.add_argument("--train-dir", type=str, default="./cifar10/train/",
                    help="Path to training dataset")
parser.add_argument("--nclass", type=int, default=10)
parser.add_argument("--mipc", type=int, default=600,
                    help="Number of pre-loaded images per class")
parser.add_argument("--ipc", type=int, default=1,
                    help="Images per class for synthesis")

# 🆕 NEW: K-Means selection parameters
parser.add_argument("--use-kmeans", action="store_true",
                    help="Use K-Means clustering for patch selection")
parser.add_argument("--use-hybrid-kmeans", action="store_true",
                    help="Use hybrid approach: confidence filter + K-Means")
parser.add_argument("--kmeans-top-k-ratio", type=int, default=3,
                    help="For hybrid mode: select from top (ipc * ratio) patches")

parser.add_argument("--num-crop", type=int, default=1)
parser.add_argument("--input-size", default=32, type=int)
parser.add_argument("--factor", default=2, type=int)

# ==== VALIDATION PHASE ====
parser.add_argument("--re-epochs", type=int, default=100,
                    help="Number of epochs to train student model")
parser.add_argument("--adamw-lr", type=float, default=0.001,
                    help="Learning rate for AdamW optimizer")
parser.add_argument("--test-dir", type=str, default="./cifar10/test/",
                    help="Path to test dataset for evaluation")
parser.add_argument("--batch-size", type=int, default=64,
                    help="Batch size for data loading")

# ==== COMMON ARGUMENTS ====
parser.add_argument("--seed", type=int, default=42, help="Random seed")
parser.add_argument("--workers", type=int, default=4, help="Number of data loading workers")
parser.add_argument("--syn-data-path", type=str, default="./synthetic_data/", 
                    help="Path to save synthetic data")

# When run directly, parse and display arguments
if __name__ == "__main__":
    args = parser.parse_args()
    print("\n" + "="*60)
    print("📋 Parsed Arguments:")
    print("="*60)
    for arg, value in vars(args).items():
        print(f"  {arg:25s} = {value}")
    print("="*60 + "\n")
    
    # Display selection mode
    if args.use_hybrid_kmeans:
        print(f"🎯 Mode: Hybrid K-Means (top {args.ipc * args.kmeans_top_k_ratio} → {args.ipc} per class)")
    elif args.use_kmeans:
        print(f"🎯 Mode: Pure K-Means ({args.ipc} per class)")
    else:
        print(f"🎯 Mode: Confidence-based selection ({args.ipc} per class)")
    print()