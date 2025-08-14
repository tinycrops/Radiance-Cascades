# RC for ML — Overview (Snackable)

- What: Radiance Cascades (RC) = predict in levels, coarse → fine, each level fixes leftovers (residuals).
- Why it matters: you get speed (early exit), quality (refine where hard), and control (anytime inference).
- Mental picture: low-res blur first, then sharpen edges only where needed.

Key takeaways:
- Multi-scale = stability. Coarse locks global shape; later layers add details.
- Adaptive compute = less wasted FLOPs. Easy pixels/points stop early.
- Anytime = dial accuracy↔latency without retraining.

You just watched the demos you generated:
- 2D B/W: two eyes vibe (residuals sharpen high-freq detail).
- RGB video: time-conditioned refinement (+ uncertainty gating).
- 3D volume: ray-march with RC; rays terminate when details saturate.

Next: minimal math and code you can skim in 2 minutes.
