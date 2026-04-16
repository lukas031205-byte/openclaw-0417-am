# 0417-AM: Cross-Encoder Confound Resolution for TrACE-Video D#1

## Key Result
**Same-model confound CONFIRMED**: CLIP-only r=0.9537 collapses to r=0.6117 when DINOv2 is used as independent evaluator.

- Original TrACE-Video D#1 result (0416-PM): r=0.9895 (CLIP L2 vs CLIP cosine — same model)
- Reproduced: r=0.9537 (same protocol)
- **Honest cross-encoder r = 0.6117** (DINOv2 L2 vs CLIP cosine — independent evaluator)
- Δ = -0.34 (34% inflation from same-model confound)
- Effect survives: r=0.6117 > 0.6 threshold, p < 1e-11

## Protocol
- N=20 COCO val2017 images, 5 augmentations each → 100 pairs
- CLIP ViT-B/32 (openai) for L2 and cosine
- DINOv2 ViT-S/14 (facebookresearch) as independent evaluator
- Augmentations: color_jitter, horizontal_flip, Gaussian_blur, random_erasing, Gaussian_noise

## Files
- `cross_encoder_confound.py`: Main experiment script
- `cross_encoder_confound_results.json`: Full results with statistics and CIs
- `factor_separability.py`: CNLSA Factor Separability Score (VAE compute bottleneck — not completed on CPU)

## Conclusion
The TrACE-Video D#1 correlation is real (not a same-model artifact), but CLIP-only measurement inflated it by ~0.34. The honest cross-encoder result validates the underlying latent drift → semantic inconsistency relationship.

## Related Papers
- LatSearch (arXiv:2603.14526): Closest to TrACE-Video D#1 — learned latent reward counterpart
- Send-VAE (KlingAIResearch/Send-VAE): CNLSA direct confirmation — semantic disentanglement metric
