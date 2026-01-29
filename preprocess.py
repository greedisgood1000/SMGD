"""
Data Preprocessing for SMGD Framework (Section 5.1, Appendix D)

Generates dual-modal graphs:
    - View 1: Functional Connectivity (FC) from fMRI
    - View 2: Structural Similarity (SS) from gray matter
"""

import torch
import numpy as np
import nibabel as nib
from torch_geometric.data import Data
import torch.nn.functional as F
from scipy.ndimage import zoom
from scipy.stats import wasserstein_distance

from dataset import DualGraphDataset


def normalize_edge_weights(edge_attr):
    min_val, max_val = edge_attr.min(), edge_attr.max()
    if max_val - min_val > 0:
        return (edge_attr - min_val) / (max_val - min_val)
    return edge_attr


def create_fc_graph(fc_matrix, retention_rate=0.2):
    """Create graph from functional connectivity matrix."""
    n_nodes = fc_matrix.shape[0]
    n_edges = round(0.5 * retention_rate * n_nodes * (n_nodes - 1))
    
    upper_tri = torch.abs(fc_matrix).triu(diagonal=1)
    values, indices = torch.topk(upper_tri.flatten(), k=n_edges)
    
    row_indices = torch.div(indices, n_nodes, rounding_mode='trunc')
    col_indices = indices % n_nodes
    
    edge_index = torch.stack([
        torch.cat([row_indices, col_indices]),
        torch.cat([col_indices, row_indices])
    ], dim=0)
    edge_attr = normalize_edge_weights(torch.cat([values, values]).unsqueeze(-1))
    
    return Data(x=fc_matrix, edge_index=edge_index, edge_attr=edge_attr)


def downsample_volume(volume, target_size):
    volume = volume.unsqueeze(0).unsqueeze(0)
    downsampled = F.interpolate(volume, size=target_size, mode='trilinear', align_corners=False)
    return downsampled.squeeze(0).squeeze(0)


def load_atlas(atlas_path, target_shape=None):
    atlas_img = nib.load(atlas_path)
    atlas_data = atlas_img.get_fdata().astype(int)
    
    if target_shape is not None and atlas_data.shape != target_shape:
        zoom_factors = [t / o for t, o in zip(target_shape, atlas_data.shape)]
        atlas_data = zoom(atlas_data, zoom_factors, order=0)
    
    return atlas_data


def compute_structural_similarity(gm_data, atlas_data):
    """Compute structural similarity matrix using Wasserstein distance (Eq. 54-55)."""
    if isinstance(gm_data, torch.Tensor):
        gm_data = gm_data.numpy()
    
    unique_labels = np.unique(atlas_data)
    unique_labels = unique_labels[unique_labels != 0]
    n_regions = len(unique_labels)
    
    region_distributions = {}
    for label in unique_labels:
        mask = atlas_data == label
        gm_values = gm_data[mask]
        gm_values = gm_values[gm_values > 0]
        region_distributions[label] = gm_values if len(gm_values) > 0 else np.array([0.0])
    
    distance_matrix = np.zeros((n_regions, n_regions))
    for i, label_i in enumerate(unique_labels):
        for j, label_j in enumerate(unique_labels):
            if i <= j:
                dist = wasserstein_distance(region_distributions[label_i], region_distributions[label_j])
                distance_matrix[i, j] = distance_matrix[j, i] = dist
    
    return torch.tensor(1.0 / (1.0 + distance_matrix), dtype=torch.float32)


def create_ss_graph(similarity_matrix, retention_rate=0.2):
    """Create graph from structural similarity matrix."""
    n_nodes = similarity_matrix.shape[0]
    n_edges = round(0.5 * retention_rate * n_nodes * (n_nodes - 1))
    
    upper_tri = similarity_matrix.triu(diagonal=1)
    values, indices = torch.topk(upper_tri.flatten(), k=n_edges)
    
    row_indices = torch.div(indices, n_nodes, rounding_mode='trunc')
    col_indices = indices % n_nodes
    
    edge_index = torch.stack([
        torch.cat([row_indices, col_indices]),
        torch.cat([col_indices, row_indices])
    ], dim=0)
    edge_attr = normalize_edge_weights(torch.cat([values, values]).unsqueeze(-1))
    
    return Data(x=similarity_matrix, edge_index=edge_index, edge_attr=edge_attr)


def process_subject(fc_path, gm_path, atlas_data, target_shape, retention_rate=0.2):
    """Process a single subject's data."""
    fc_data = np.loadtxt(fc_path)
    fc_data = np.nan_to_num(fc_data, nan=0.0, posinf=0.0, neginf=0.0)
    fc_tensor = torch.tensor(fc_data, dtype=torch.float32)
    fc_graph = create_fc_graph(fc_tensor, retention_rate)
    
    gm_img = nib.load(gm_path)
    gm_data = torch.tensor(gm_img.get_fdata(), dtype=torch.float32)
    gm_downsampled = downsample_volume(gm_data, target_shape)
    
    similarity_matrix = compute_structural_similarity(gm_downsampled, atlas_data)
    ss_graph = create_ss_graph(similarity_matrix, retention_rate)
    
    return fc_graph, ss_graph


def main():
    """Example preprocessing pipeline. Modify paths as needed."""
    print("Modify main() with your data paths to run preprocessing.")
    
    # Example:
    # atlas_data = load_atlas("path/to/atlas.nii", (61, 73, 61))
    # dataset = DualGraphDataset()
    # for subj in subjects:
    #     fc_graph, ss_graph = process_subject(subj['fc'], subj['gm'], atlas_data, (61, 73, 61))
    #     dataset.add_sample(fc_graph, ss_graph, torch.zeros(4), subj['label'])
    # dataset.save("dataset.pth")


if __name__ == "__main__":
    main()
