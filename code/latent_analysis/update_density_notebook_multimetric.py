
import json
import nbformat as nbf

NOTEBOOK_PATH = "/p/project1/hai_1121/workspace_timo/code/latent_analysis/analyze_density.ipynb"

def create_multi_metric_correlation_cell():
    source = """
from scipy.stats import spearmanr
import pandas as pd
import seaborn as sns

def analyze_multimetric_correlation(id_loader, ood_loaders, id_images, gmm_model, max_samples=1000):
    # 1. Load Clean Metrics
    print("Loading Clean Metrics...")
    df_clean = id_loader.df
    # Group by image_id to handle duplicate samples (take mean)
    clean_metrics = df_clean.groupby('image_id')[['lpips', 'l1', 'l2']].mean().to_dict('index')
    
    print(f"Loaded {len(clean_metrics)} clean metrics.")
    print(f"Sample clean key: {list(clean_metrics.keys())[0]}")
    
    metrics_of_interest = ['lpips', 'l1', 'l2', 'variance']
    results = [] # List of dicts: {'Augmentation': name, 'Metric': metric, 'Correlation': val, 'P-Value': p}
    
    # 2. Process each OOD Dataset separately
    for name, loader in ood_loaders.items():
        print(f"Processing {name}...")
        df_ood = loader.df
        
        # Shuffle/Sampling
        image_ids = loader.get_unique_images()
        rng = np.random.RandomState(42)
        if len(image_ids) > max_samples:
            image_ids = rng.choice(image_ids, size=max_samples, replace=False)
            
        gap_features = []
        metric_values = {m: [] for m in metrics_of_interest}
        
        # Collect data
        for img_id in tqdm(image_ids, leave=False):
            # Check data availability
            ood_rows = df_ood[df_ood['image_id'] == img_id]
            if len(ood_rows) == 0: continue
            ood_row = ood_rows.iloc[0]
            
            # --- Metrics Calculation ---
            # LPIPS, L1, L2: Compute Delta (OOD - Clean)
            # Variance: Use Raw OOD Variance (Uncertainty Score)
            
            # Skip if ID metrics missing for delta calc
            if img_id not in clean_metrics:
                if len(gap_features) == 0: print(f"Skipping {img_id}: Not in clean metrics")
                continue
            clean_vals = clean_metrics[img_id]
            
            valid_sample = True
            current_metrics = {}
            
            for m in metrics_of_interest:
                if m == 'variance':
                    # Variance might be missing if not computed yet
                    if 'variance' in ood_row:
                        current_metrics[m] = ood_row['variance'] # Raw value
                    else:
                        if len(gap_features) == 0: print(f"Skipping {img_id}: Variance missing")
                        valid_sample = False
                else:
                    # Delta metrics
                    if m in ood_row and m in clean_vals:
                        current_metrics[m] = ood_row[m] - clean_vals[m]
                    else:
                         if len(gap_features) == 0: print(f"Skipping {img_id}: Metric {m} missing. OOD: {m in ood_row}, Clean: {m in clean_vals}")
                         valid_sample = False
                        
            if not valid_sample: continue

            # Load Latent for NLL
            try:
                latent = loader.load_latent(img_id)
                z = latent['z_y'].to(DEVICE)
                if z.ndim == 3: z = z.unsqueeze(0)
                gap = z.mean(dim=[2, 3]).cpu().numpy()
                gap_features.append(gap)
                
                # Store metrics
                for m in metrics_of_interest:
                    metric_values[m].append(current_metrics[m])
            except:
                continue
                
        if not gap_features:
            print(f"  No valid paired samples for {name}")
            continue
            
        # Compute NLL
        X = np.concatenate(gap_features, axis=0)
        nll = -gmm_model.score_samples(X)
        
        # Compute Correlations
        print(f"  Samples: {len(nll)}")
        for m in metrics_of_interest:
            vals = np.array(metric_values[m])
            if len(set(vals)) < 2: # No variance in metric
                corr = 0
                p_val = 1.0
            else:
                corr, p_val = spearmanr(nll, vals)
            
            results.append({
                'Augmentation': name,
                'Metric': m,
                'Correlation': corr,
                'P-Value': p_val,
                'Count': len(nll)
            })
            print(f"    {m}: {corr:.4f}")

    # 3. Visualization
    if results:
        res_df = pd.DataFrame(results)
        
        # Bar Chart
        plt.figure(figsize=(12, 6))
        sns.barplot(data=res_df, x='Augmentation', y='Correlation', hue='Metric')
        plt.title("Spearman Correlation: GMM NLL vs Image Metrics")
        plt.ylabel("Spearman Correlation")
        plt.ylim(-1, 1)
        plt.axhline(0, color='black', linewidth=0.8)
        plt.grid(axis='y', alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.show()
        
        return res_df
    else:
        return pd.DataFrame()

# Run
if 'gmm_k10' in locals():
    print("Forcing reload of all loaders to skip stale data...")
    
    # Reload ID Loader
    id_loader = LatentLoader(ID_CSV)
    
    # Reload OOD Loaders
    ood_loaders = {}
    for name, path in OOD_PATHS.items():
        if path.exists():
            ood_loaders[name] = LatentLoader(path)
            
    corr_df = analyze_multimetric_correlation(id_loader, ood_loaders, None, gmm_k10)
    print(corr_df)
else:
    print("GMM K=10 not loaded.")
"""
    return nbf.v4.new_code_cell(source)

def main():
    print(f"Reading {NOTEBOOK_PATH}...")
    with open(NOTEBOOK_PATH, 'r') as f:
        nb = nbf.read(f, as_version=4)
        
    # Find the Correlation Analysis Section
    # We look for a markdown cell containing "6. Correlation Analysis"
    # And replace the code cell immediately following it.
    
    target_idx = -1
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "markdown" and "6. Correlation Analysis" in cell.source:
            target_idx = i + 1
            break
            
    if target_idx != -1 and target_idx < len(nb.cells):
        print(f"Found Correlation Analysis at index {target_idx-1}. Updating code cell at {target_idx}...")
        
        # Check if target is code
        if nb.cells[target_idx].cell_type == "code":
            new_cell = create_multi_metric_correlation_cell()
            nb.cells[target_idx] = new_cell
            
            with open(NOTEBOOK_PATH, 'w') as f:
                nbf.write(nb, f)
            print("Notebook updated successfully.")
        else:
            print(f"Error: Cell at {target_idx} is not a code cell. It is {nb.cells[target_idx].cell_type}.")
    else:
        print("Could not find '6. Correlation Analysis' section.")

if __name__ == "__main__":
    main()
