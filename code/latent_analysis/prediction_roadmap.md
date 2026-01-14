# Pipeline: Uncertainty & Error Prediction for ResShift

## Phase 1: Environment & Metric Setup

**Goal:** Establish the ground truth error targets (Spatial LPIPS) and prepare the measurement tools.

  - [x] **Install LPIPS Library**
      - Run `pip install lpips`.
  - [x] **Create Metric Wrapper Class**
      - Initialize `lpips.LPIPS(net='alex', spatial=True)`.
      - Ensure the `.forward()` method accepts inputs in range `[-1, 1]`.
      - Verify output shape is `[B, 1, H, W]` (not a scalar).
  - [x] **Data Pipeline Verification**
      - Verify DataLoader yields: `Clean_Latent`, `Ground_Truth_Image`, `SR_Image`.
      - Verify `SR_Image` is generated from the exact `Clean_Latent` being loaded.

-----

## Phase 2: The "Traffic Light" (OOD Detection)

**Goal:** Build the statistical model to flag "weird" latents (clouds/artifacts) based on training distribution.

  - [x] **Compute Clean Statistics (Offline Script)**
      - Iterate through the entire **clean** training dataset latents. (We will for now use the testing dataset latents as their latents are already computed)
      - Flatten latents from `[B, 3, H, W]` to `[N_pixels, 3]`.
      - Accumulate/Compute:
          - Global Mean vector $\mu$ (`shape: [3]`).
          - Covariance Matrix $\Sigma$ (`shape: [3, 3]`).
          - Inverse Covariance Matrix $\Sigma^{-1}$.
      - Save `stats.pt` containing $\mu$ and $\Sigma^{-1}$.
  - [ ] **Implement Mahalanobis Distance Function**
      - Input: Latent tensor `z` (`[B, 3, H, W]`).
      - Logic: Apply $d = \sqrt{(z - \mu)^T \Sigma^{-1} (z - \mu)}$ pixel-wise.
      - Output: Distance Map `[B, 1, H, W]`.
  - [ ] **Calibrate Threshold**
      - Run the Distance Function on a subset of **Clean** data -\> Record max/99th percentile distances.
      - Run the Distance Function on your **OOD (Cloudy)** data -\> Record min/mean distances.
      - Set `OOD_THRESHOLD` to a value that separates these distributions (maximize F1 score).

-----

## Phase 3: The "Hallucination Map" (Error Regressor)

**Goal:** Train a lightweight CNN to predict LPIPS error from latent features.

  - [ ] **Design the Regressor Network**
      - Architecture: Simple CNN (3 layers).
      - Layers: `Conv2d(3, 64, k=1)` -\> `ReLU` -\> `Conv2d(64, 64, k=1)` -\> `ReLU` -\> `Conv2d(64, 1, k=1)`.
      - *Note:* Kernel size 1 preserves spatial localization perfectly; use 3 if context is needed.
      - Output activation: `Sigmoid` (if LPIPS is normalized 0-1) or `ReLU` (since error $\ge$ 0).
  - [ ] **Build Synthetic Data Generator (The Critical Step)**
      - Create a custom Dataset class that generates "bad" data on the fly.
      - **Input:** Clean Latent $z$.
      - **Augmentation (Corruption):**
          - Add Gaussian noise to $z$.
          - `Dropout`: Zero out random patches of $z$.
          - `Mixup`: Blend $z$ with a random noise tensor.
      - **Generate:** Run ResShift Decoder on Corrupted Latent -\> $\tilde{y}_{SR}$.
      - **Target:** Compute Spatial LPIPS between $\tilde{y}_{SR}$ and Original Ground Truth $y_{GT}$.
  - [ ] **Training Loop**
      - Loss Function: `MSELoss` or `L1Loss` between *Predicted Error Map* and *Actual Spatial LPIPS*.
      - Train until convergence (usually fast, \~10-20 epochs).
  - [ ] **Validation**
      - Run on real OOD (Cloudy) data.
      - Check correlation: Does the model predict high error for the cloudy regions?

-----

## Phase 4: Integration & Inference

**Goal:** Combine outputs into user-facing metrics.

  - [ ] **Build Inference Class**
      - Load `stats.pt` (Phase 2) and `Regressor_Weights.pth` (Phase 3).
  - [ ] **Execution Step 1: OOD Check**
      - Calculate Mahalanobis Distance Map.
      - Compute `mean_distance`.
      - Logic: `if mean_distance > OOD_THRESHOLD`: Return **"CRITICAL WARNING: Out of Distribution"**.
  - [ ] **Execution Step 2: Error Prediction**
      - Run Regressor on Latent -\> `Predicted_Error_Map`.
      - Normalize map for visualization (0.0 to 1.0).
  - [ ] **Execution Step 3: Visualization Overlay**
      - Generate a semi-transparent Red overlay based on `Predicted_Error_Map`.
      - Composite onto the final SR image.
  - [ ] **Final Output Generation**
      - Return JSON/Object:
        ```json
        {
          "ood_flag": boolean,
          "ood_score": float,
          "predicted_lpips_score": float,
          "error_heatmap": Tensor,
          "text_summary": "High confidence (Error exp: 0.02)"
        }
        ```