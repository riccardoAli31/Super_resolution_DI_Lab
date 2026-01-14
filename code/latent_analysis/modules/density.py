import torch
from torch.utils.data import DataLoader
from .latent_loader import LatentLoader
from tqdm import tqdm
from sklearn.mixture import GaussianMixture
import numpy as np


def compute_global_stats(dataloader):
    # Online Covariance Algorithm (Welford's or simple accumulation)
    # Since we have a lot of pixels, we can just accumulate sum and sum_squared
    # for a "good enough" estimation, or use a running covariance algorithm.
    
    # EASIER APPROACH for "Big Data":
    # 1. Compute Mean first (One pass)
    # 2. Compute Covariance (Second pass)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Pass 1: Computing Mean...")
    n_pixels_total = 0
    channel_sum = torch.zeros(3).to(device)
    
    iterator = dataloader
    if device.type == 'cpu':
        iterator = tqdm(dataloader, desc="Computing Mean")

    for batch in iterator:
        # batch: [B, 3, H, W]
        current_pixels = batch.permute(0, 2, 3, 1).reshape(-1, 3).to(device)
        
        channel_sum += current_pixels.sum(dim=0)
        n_pixels_total += current_pixels.shape[0]
        
    global_mean = channel_sum / n_pixels_total
    print(f"Global Mean: {global_mean.cpu().numpy()}")

    print("Pass 2: Computing Covariance...")
    # We need to compute (x - mean)^T * (x - mean)
    # We can accumulate the scatter matrix
    scatter_matrix = torch.zeros(3, 3).to(device)
    
    iterator = dataloader
    if device.type == 'cpu':
        iterator = tqdm(dataloader, desc="Computing Covariance")

    for batch in iterator:
        current_pixels = batch.permute(0, 2, 3, 1).reshape(-1, 3).to(device)
        
        # Center the data
        centered = current_pixels - global_mean
        
        # Accumulate A.T @ A
        # shape: [3, N] @ [N, 3] -> [3, 3]
        scatter_matrix += torch.matmul(centered.T, centered)
        
    # Divide by N-1 for unbiased covariance
    covariance_matrix = scatter_matrix / (n_pixels_total - 1)
    
    # Compute Inverse (needed for Mahalanobis)
    # Add a tiny epsilon to diagonal for numerical stability (regularization)
    epsilon = 1e-6
    covariance_matrix_reg = covariance_matrix + torch.eye(3).to(device) * epsilon
    inv_covariance = torch.inverse(covariance_matrix_reg)
    
    return global_mean.cpu(), inv_covariance.cpu()

def compute_global_stats_gap(dataloader):
    """
    Compute Global Mean and Inverse Covariance using Global Average Pooling (GAP).
    Reduces spatial dimensions (H, W) to 1x1 before statistical modeling.
    This captures global "style" or "content" distribution.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for GAP Stats: {device}")
    
    print("Pass 1: Computing Mean (GAP)...")
    n_samples_total = 0
    channel_sum = torch.zeros(3).to(device)
    
    iterator = dataloader
    if device.type == 'cpu':
        iterator = tqdm(dataloader, desc="Computing Mean (GAP)")

    for batch in iterator:
        # batch: [B, C, H, W]
        # GAP -> [B, C]
        gap_features = batch.mean(dim=[2, 3]).to(device)
        
        channel_sum += gap_features.sum(dim=0)
        n_samples_total += gap_features.shape[0]
        
    global_mean = channel_sum / n_samples_total
    print(f"Global Mean (GAP): {global_mean.cpu().numpy()}")

    print("Pass 2: Computing Covariance (GAP)...")
    scatter_matrix = torch.zeros(3, 3).to(device)
    
    iterator = dataloader
    if device.type == 'cpu':
        iterator = tqdm(dataloader, desc="Computing Covariance (GAP)")

    for batch in iterator:
        # GAP -> [B, C]
        gap_features = batch.mean(dim=[2, 3]).to(device)
        
        # Center the data
        centered = gap_features - global_mean
        
        # Accumulate A.T @ A
        # shape: [3, B] @ [B, 3] -> [3, 3]
        scatter_matrix += torch.matmul(centered.T, centered)
        
    # Divide by N-1
    covariance_matrix = scatter_matrix / (n_samples_total - 1)
    
    # Compute Inverse with regularization
    epsilon = 1e-6
    covariance_matrix_reg = covariance_matrix + torch.eye(3).to(device) * epsilon
    inv_covariance = torch.inverse(covariance_matrix_reg)
    
    return global_mean.cpu(), inv_covariance.cpu()

def compute_mahalanobis_distance(z, mean, inv_cov):
    """
    Compute the Mahalanobis distance for a batch of latent vectors.
    
    Args:
        z (torch.Tensor): Latent vectors of shape [B, C, H, W]
        mean (torch.Tensor): Global mean vector of shape [C]
        inv_cov (torch.Tensor): Inverse covariance matrix of shape [C, C]
        
    Returns:
        torch.Tensor: Distance map of shape [B, 1, H, W]
    """
    # Ensure inputs are on the same device
    device = z.device
    mean = mean.to(device)
    inv_cov = inv_cov.to(device)
    
    B, C, H, W = z.shape
    
    # Reshape z to [B*H*W, C] for matrix multiplication
    # permute: [B, H, W, C] -> reshape: [N, C]
    z_flat = z.permute(0, 2, 3, 1).reshape(-1, C)
    
    # Center the data
    z_centered = z_flat - mean
    
    # Compute distance: sqrt((z-u)^T * S^-1 * (z-u))
    # We can do this efficiently:
    # 1. left = (z-u) @ S^-1  [N, C]
    # 2. dist_sq = sum(left * (z-u), dim=1) [N]
    
    left_term = torch.matmul(z_centered, inv_cov)
    dist_sq = torch.sum(left_term * z_centered, dim=1)
    
    # Reshape back to [B, 1, H, W]
    dist_map = torch.sqrt(dist_sq).reshape(B, 1, H, W)
    
    return dist_map

def fit_gmm(dataloader, n_components=5):
    """
    Fit a Gaussian Mixture Model to the latent vectors (GAP).
    """
    print(f"Collecting data for GMM (K={n_components})...")
    
    all_features = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Collect all data first (sklearn needs numpy arrays)
    # We use a separate iterator to avoid consuming the passed one if it's a generator, 
    # but typically dataloader is reusable.
    
    for batch in tqdm(dataloader, desc=f"Collecting GAP features (K={n_components})"):
        # batch: [B, C, H, W]
        # GAP -> [B, C]
        gap_features = batch.mean(dim=[2, 3]).cpu().numpy()
        all_features.append(gap_features)
        
    X = np.concatenate(all_features, axis=0)
    print(f"Fitting GMM on {X.shape[0]} samples with dim {X.shape[1]}...")
    
    gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=42)
    gmm.fit(X)
    
    print(f"GMM converged: {gmm.converged_}, Iterations: {gmm.n_iter_}")
    return gmm
