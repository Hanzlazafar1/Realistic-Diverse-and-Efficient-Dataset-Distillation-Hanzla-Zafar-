#!/usr/bin/env python3
"""
Complete Data Distillation Pipeline
====================================
This script orchestrates the complete dataset distillation process:
1. Synthesis Phase: Extract synthetic data from teacher model
2. Validation Phase: Train student model on synthetic data
"""

import sys
import time
from argument import parser
from synthesize.main import main as synthesize_main
from validation.main import main as validation_main


def print_header(title):
    """Print a formatted section header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")


def print_summary(synthesis_time, validation_time, num_images, syn_path, model_path):
    """Print final summary of the pipeline execution"""
    print_header("🎉 PIPELINE COMPLETED SUCCESSFULLY")
    
    print(f"📊 Summary Statistics:")
    print(f"  • Synthetic images created:  {num_images}")
    print(f"  • Synthesis time:            {synthesis_time:.2f}s")
    print(f"  • Training time:             {validation_time:.2f}s")
    print(f"  • Total time:                {synthesis_time + validation_time:.2f}s")
    print(f"\n📁 Output Files:")
    print(f"  • Synthetic data:            {syn_path}")
    print(f"  • Trained student model:     {model_path}")
    print("\n" + "=" * 70 + "\n")


def main():
    """Main pipeline orchestrator"""
    # Parse arguments
    args = parser.parse_args()
    
    print_header("🚀 REED Data Distillation Pipeline")
    print(f"Configuration:")
    print(f"  • Dataset:                   {args.subset}")
    print(f"  • Images per class (IPC):    {args.ipc}")
    print(f"  • Training epochs:           {args.re_epochs}")
    print(f"  • Learning rate:             {args.adamw_lr}")
    
    if args.use_hybrid_kmeans:
        print(f"  • Selection mode:            Hybrid K-Means (top {args.ipc * args.kmeans_top_k_ratio} → {args.ipc})")
    elif args.use_kmeans:
        print(f"  • Selection mode:            Pure K-Means")
    else:
        print(f"  • Selection mode:            Confidence-based")
    
    print(f"  • Synthetic data path:       {args.syn_data_path}")
    print(f"  • Random seed:               {args.seed}")
    
    # ========================================
    # PHASE 1: SYNTHESIS
    # ========================================
    print_header("📦 PHASE 1: SYNTHESIS (Data Extraction)")
    
    try:
        start_time = time.time()
        num_images = synthesize_main(args)
        synthesis_time = time.time() - start_time
        
        print(f"\n✅ Synthesis phase completed in {synthesis_time:.2f}s")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: Training dataset not found!")
        print(f"   Please ensure the dataset exists at: {args.train_dir}")
        print(f"   Error details: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR during synthesis phase: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # ========================================
    # PHASE 2: VALIDATION
    # ========================================
    print_header("🎓 PHASE 2: VALIDATION (Student Training)")
    
    try:
        start_time = time.time()
        validation_main(args)
        validation_time = time.time() - start_time
        
        print(f"\n✅ Validation phase completed in {validation_time:.2f}s")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: Synthetic data not found!")
        print(f"   Please ensure synthesis phase completed successfully.")
        print(f"   Error details: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ ERROR during validation phase: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # ========================================
    # FINAL SUMMARY
    # ========================================
    model_path = f"{args.syn_data_path}/student_model.pth"
    print_summary(synthesis_time, validation_time, num_images, args.syn_data_path, model_path)
    
    print("💡 Next steps:")
    print(f"   • Test the model: python predict_student_model.py --model-path {model_path}")
    print(f"   • Visualize clusters: python synthesize/visualize_cluster.py")
    print()


if __name__ == "__main__":
    main()
