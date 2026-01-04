# synthesize/patch_selection.py

import torch
import numpy as np
from sklearn.cluster import KMeans
from tqdm import tqdm

def extract_features(model, img, device):
    """
    Extract deep features from the teacher model's penultimate layer
    
    Args:
        model: Teacher model (ResNet18)
        img: Input image tensor
        device: cuda or cpu
    
    Returns:
        Feature vector as numpy array
    """
    model.eval()
    
    with torch.no_grad():
        # Forward pass through conv layers
        x = model.conv1(img.unsqueeze(0).to(device))
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        
        # Global average pooling
        x = model.avgpool(x)
        
        # Flatten to feature vector
        features = x.view(x.size(0), -1)
    
    return features.cpu().numpy().flatten()


def kmeans_patch_selection(patches, ipc, teacher, device):
    """
    Select patches using K-Means clustering to ensure diversity
    
    Args:
        patches: List of (confidence_score, image_tensor) tuples
        ipc: Images per class (number of patches to select)
        teacher: Teacher model for feature extraction
        device: cuda or cpu
    
    Returns:
        List of selected image tensors
    """
    
    # Handle edge case
    if len(patches) <= ipc:
        print(f"  ⚠️  Only {len(patches)} patches available, returning all")
        return [p[1] for p in patches]
    
    print(f"  🔍 Extracting features from {len(patches)} patches...")
    
    # Step 1: Extract features from all patches
    features_list = []
    scores_list = []
    images_list = []
    
    for score, img in tqdm(patches, desc="  Extracting features", leave=False):
        # Extract deep features
        feat = extract_features(teacher, img, device)
        
        features_list.append(feat)
        scores_list.append(score)
        images_list.append(img)
    
    # Convert to numpy arrays
    features_array = np.array(features_list)  # Shape: (num_patches, feature_dim)
    scores_array = np.array(scores_list)
    
    print(f"  📊 Feature shape: {features_array.shape}")
    print(f"  🎯 Clustering into {ipc} groups...")
    
    # Step 2: Perform K-Means clustering
    kmeans = KMeans(
        n_clusters=ipc,
        random_state=42,
        n_init=10,
        max_iter=300
    )
    cluster_labels = kmeans.fit_predict(features_array)
    
    # Step 3: Select the most confident sample from each cluster
    selected_images = []
    selected_indices = []
    
    for cluster_id in range(ipc):
        # Find all patches belonging to this cluster
        cluster_mask = cluster_labels == cluster_id
        cluster_indices = np.where(cluster_mask)[0]
        
        if len(cluster_indices) > 0:
            # Get scores for this cluster
            cluster_scores = scores_array[cluster_indices]
            
            # Find the highest confidence patch in this cluster
            best_idx_in_cluster = np.argmax(cluster_scores)
            best_global_idx = cluster_indices[best_idx_in_cluster]
            
            # Add to selection
            selected_images.append(images_list[best_global_idx])
            selected_indices.append(best_global_idx)
            
            print(f"  ✓ Cluster {cluster_id}: Selected patch {best_global_idx} "
                  f"(confidence: {scores_array[best_global_idx]:.4f}, "
                  f"cluster size: {len(cluster_indices)})")
    
    print(f"  ✅ Selected {len(selected_images)} diverse patches\n")
    
    return selected_images


def hybrid_kmeans_selection(patches, ipc, teacher, device, top_k_ratio=3):
    """
    Hybrid approach: Filter by confidence first, then apply K-Means
    This ensures both quality (high confidence) and diversity
    
    Args:
        patches: List of (confidence_score, image_tensor) tuples
        ipc: Images per class to select
        teacher: Teacher model
        device: cuda or cpu
        top_k_ratio: Select from top (ipc * top_k_ratio) confident patches
    
    Returns:
        List of selected image tensors
    """
    
    if len(patches) <= ipc:
        return [p[1] for p in patches]
    
    # Step 1: Pre-filter by confidence
    sorted_patches = sorted(patches, key=lambda x: x[0], reverse=True)
    num_candidates = min(ipc * top_k_ratio, len(sorted_patches))
    top_candidates = sorted_patches[:num_candidates]
    
    print(f"  📊 Pre-filtered to top {num_candidates} confident patches")
    
    # Step 2: Apply K-Means on filtered set
    return kmeans_patch_selection(top_candidates, ipc, teacher, device)


    