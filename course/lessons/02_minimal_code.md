# Minimal Code (zero stress)

- Model: `cascades/CascadedField`
  - Per-level tiny MLPs predict residuals
  - Optional uncertainty head per level
  - `inference_with_early_exit(x, max_levels)` supports budgets
- Loss: `multi_scale_residual_loss`
  - Matches residual_k to (target − previous_sum)
  - Optional Gaussian NLL if uncertainty enabled

Run something now:
```bash
python video_demo.py --num-frames 60 --grid-side 192 --epochs-per-frame 20 --num-levels 4 --hidden-dim 64 --input-dim 2 --output cascades_demo.mp4
```

Focus cues:
- Start small. Watch the video.
- If bored: increase `--grid-side` or `--num-levels`.
- If distracted: try `--epochs-per-frame 5` for fast feedback.
