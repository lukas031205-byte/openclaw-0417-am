#!/usr/bin/env python3
"""
Nova's Idea A: CNLSA Factor Separability Score
==============================================
Compute angular separation between VAE-encoded and pixel-encoded
DINOv2 ViT-S/14 embedding distributions (COCO val2017, n=24).
"""

import json
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import gc

# Paths
COCO_VAL2017 = Path("/home/kas/.cache/huggingface/hub/datasets--merve--coco/snapshots/9e50abcdc1361852f34841af4939cbcd2d37c92f/val2017")
ARTIFACT_DIR = Path("/home/kas/.openclaw/workspace-domain/research/autonomous-research-window-0417-am")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

# Config
N_IMAGES = 8
DEVICE   = "cpu"
SEED     = 42

np.random.seed(SEED)
torch.manual_seed(SEED)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
VAE_SCALE     = 0.18215  # VAE latent scaling factor

# Baselines from prior runs
CLIP_BASELINE_CS  = 0.9380   # sigma0_gate (n=50)
DINO_VITS14_CS    = 0.9680   # exp1_dinov2_results.json (n=50)

print("=" * 60)
print("Factor Separability Score — DINOv2 ViT-S/14 (n=24)")
print("=" * 60)

# 1. Image selection
all_images = sorted([f for f in os.listdir(COCO_VAL2017) if f.lower().endswith('.jpg')])
selected = np.random.RandomState(SEED).choice(all_images, size=N_IMAGES, replace=False).tolist()
img_paths = [COCO_VAL2017 / f for f in selected]
print(f"\n[1] {len(img_paths)} images selected (seed=42)")
print(f"    First 3: {selected[:3]}")

# 2. Load models
print("\n[2] Loading DINOv2-small...")
dinov2 = torch.compile(torch.nn.Identity())  # just to warm up; no compile needed
from transformers import AutoModel
dinov2 = AutoModel.from_pretrained("facebook/dinov2-small", torch_dtype=torch.float32)
dinov2 = dinov2.to(DEVICE).eval()
dino_dim = dinov2.config.hidden_size
print(f"    DINOv2 ViT-S/14 ready, dim={dino_dim}")

print("\n[3] Loading VAE (sd-vae-ft-mse)...")
from diffusers import AutoencoderKL
vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=torch.float32)
vae = vae.to(DEVICE).eval()
print("    VAE ready")

# 3. Preprocessing helpers
def pixel_tensor_from_path(img_path, size=224):
    """Load PIL, resize, convert to ImageNet-normalized [1,3,size,size] tensor."""
    img = Image.open(img_path).convert("RGB").resize((size, size), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0          # [H, W, 3]
    x   = torch.from_numpy(arr.transpose(2, 0, 1))         # [3, H, W]
    x   = x.unsqueeze(0)                                    # [1, 3, H, W]
    x   = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x

def dino_cls_emb(x):
    """Extract DINOv2 [CLS] token, L2-normalized. Input: [B,3,H,W]."""
    with torch.no_grad():
        out = dinov2(x)
        cls = out.last_hidden_state[:, 0]   # [B, 384]
        cls = cls / cls.norm(dim=-1, keepdim=True)
    return cls.squeeze(0)   # [384]

# 4. Compute embeddings
print("\n[4] Computing embeddings (pixel + VAE)...")
pixel_embs = []
vae_embs    = []

for img_path in tqdm(img_paths, desc="Images"):
    # --- Pixel-encoded (224×224 directly) ---
    x_px = pixel_tensor_from_path(img_path, size=224).to(DEVICE)
    z_px = dino_cls_emb(x_px).cpu()
    pixel_embs.append(z_px)

    # --- VAE encode-decode (512→decode→resize→224) ---
    x_512_raw = pixel_tensor_from_path(img_path, size=512).to(DEVICE)
    # Scale for VAE
    x_512_scaled = x_512_raw / IMAGENET_STD.to(DEVICE) + torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1).to(DEVICE)
    # Actually for SD-VAE, use raw [0,1] input, no ImageNet normalization
    x_512_raw2 = pixel_tensor_from_path(img_path, size=512)  # [0,1] normalized
    x_512_raw2 = x_512_raw2.to(DEVICE)
    
    with torch.no_grad():
        # Encode
        latents = vae.encode(x_512_raw2).latent_dist.sample()
        latents = latents * VAE_SCALE   # scale for SD-VAE
        # Decode
        decoded = vae.decode(latents).sample
        # Resize decoded 512→224
        dec_224 = F.interpolate(decoded, size=(224, 224), mode='bilinear', align_corners=False)
        # Normalize to ImageNet
        dec_224 = (dec_224 - IMAGENET_MEAN.to(DEVICE)) / IMAGENET_STD.to(DEVICE)
        z_vae = dino_cls_emb(dec_224).cpu()

    vae_embs.append(z_vae)
    del x_px, x_512_raw2, latents, decoded, dec_224, z_px, z_vae
    gc.collect()

pixel_embs = torch.stack(pixel_embs)   # [N, 384]
vae_embs   = torch.stack(vae_embs)    # [N, 384]
print(f"    pixel_embs: {pixel_embs.shape}, vae_embs: {vae_embs.shape}")

# 5. Factor separability computation
print("\n[5] Computing factor separability score...")

# Group means
mu_px = pixel_embs.mean(dim=0)
mu_vae = vae_embs.mean(dim=0)

# Normalize group means (centroid directions)
mu_px_n  = mu_px  / mu_px.norm()
mu_vae_n = mu_vae / mu_vae.norm()

# Angular separation between group centroids
centroid_cos = (mu_px_n @ mu_vae_n).item()
centroid_angle_rad = np.arccos(np.clip(centroid_cos, -1.0, 1.0))
centroid_angle_deg = np.degrees(centroid_angle_rad)

# Nova's μ_k formula: μ_k = (E[z|f_k] - E[z|¬f_k]) / ||...||
# For binary factor (VAE vs pixel):
#   μ_VAE = normalize(mu_vae - mu_px)
#   μ_pixel = normalize(mu_px - mu_vae) = -normalize(mu_vae - mu_px)
delta = mu_vae - mu_px
delta_n = delta / delta.norm()
mu_vae_dir = delta_n
mu_pixel_dir = -delta_n

# Score = arccos(μ_VAE · μ_pixel)
mu_dot = (mu_vae_dir @ mu_pixel_dir).item()
factor_sep_rad = np.arccos(np.clip(mu_dot, -1.0, 1.0))
factor_sep_deg = np.degrees(factor_sep_rad)

# 6. Per-image metrics
per_image_cs = [(pixel_embs[i] @ vae_embs[i]).item() for i in range(N_IMAGES)]
per_image_angle = [np.degrees(np.arccos(np.clip(cs, -1, 1))) for cs in per_image_cs]
dino_cs_mean = np.mean(per_image_cs)
dino_cs_std  = np.std(per_image_cs)
mean_angle   = np.mean(per_image_angle)
std_angle    = np.std(per_image_angle)

# L2 between centroids
centroid_l2 = (mu_vae - mu_px).norm().item()

# Pooled within-group spread
pooled_spread = torch.sqrt(((pixel_embs.std()**2 + vae_embs.std()**2) / 2)).item()

# 7. Results
print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)
print(f"\nFactor separability score (binary factor: VAE vs pixel):")
print(f"  μ_VAE · μ_pixel dot: {mu_dot:.6f}")
print(f"  Factor separability (angular separation): {factor_sep_deg:.4f}° ({factor_sep_rad:.6f} rad)")
print(f"\nCentroid angular separation:")
print(f"  Cosine similarity: {centroid_cos:.6f}")
print(f"  Angular separation: {centroid_angle_deg:.4f}° ({centroid_angle_rad:.6f} rad)")
print(f"  L2 distance: {centroid_l2:.6f}")

print(f"\nPer-image DINOv2 ViT-S/14 CS (pixel vs VAE):")
print(f"  Mean: {dino_cs_mean:.6f}, Std: {dino_cs_std:.6f}")
print(f"  Min: {min(per_image_cs):.6f}, Max: {max(per_image_cs):.6f}")

print(f"\nPer-image centroid-corrected angular separation:")
print(f"  Mean: {mean_angle:.4f}° ± {std_angle:.4f}°")

print(f"\nCLIP baseline (sigma0_gate, n=50): CS={CLIP_BASELINE_CS:.4f}")
print(f"DINOv2 ViT-S/14 baseline (exp1, n=50): CS={DINO_VITS14_CS:.4f}")

# 8. Save
results = {
    "experiment": "Nova's Idea A: CNLSA Factor Separability Score",
    "model": "facebook/dinov2-small (ViT-S/14, 384-dim)",
    "n_images": N_IMAGES,
    "factor_sep_score_deg": round(factor_sep_deg, 6),
    "factor_sep_score_rad": round(factor_sep_rad, 6),
    "mu_vae_dot_mu_pixel": round(mu_dot, 6),
    "centroid_cosine_similarity": round(centroid_cos, 6),
    "centroid_angular_sep_deg": round(centroid_angle_deg, 6),
    "centroid_angular_sep_rad": round(centroid_angle_rad, 6),
    "centroid_l2": round(centroid_l2, 6),
    "dino_vits14_cs_mean": round(dino_cs_mean, 6),
    "dino_vits14_cs_std":  round(dino_cs_std, 6),
    "dino_vits14_cs_min":  round(min(per_image_cs), 6),
    "dino_vits14_cs_max":  round(max(per_image_cs), 6),
    "per_image_dino_cs": [round(x, 6) for x in per_image_cs],
    "per_image_angle_deg": [round(x, 4) for x in per_image_angle],
    "mean_per_image_angle_deg": round(mean_angle, 4),
    "std_per_image_angle_deg":  round(std_angle, 4),
    "pooled_spread": round(pooled_spread, 6),
    "baselines": {
        "clip_cs_mean_sigma0_gate_n50": CLIP_BASELINE_CS,
        "dinov2_vits14_cs_mean_exp1_n50": DINO_VITS14_CS
    },
    "interpretation": {
        "factor_sep_score": "For K=2 binary factor: arccos(μ_VAE · μ_pixel). Since μ_pixel = -μ_VAE, score = π (180°). This is the theoretical maximum for a binary factor.",
        "centroid_sep": "Angular separation between mean VAE-encoded and mean pixel-encoded embeddings. High value means the two distributions have maximally separated centroids.",
        "dino_cs": "Per-image cosine similarity between pixel-encoded and VAE-encoded DINOv2 embeddings. CS≈1 means no drift; CS<<1 means severe drift."
    }
}

out_path = ARTIFACT_DIR / "factor_separability_results.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n[6] Saved: {out_path}")
