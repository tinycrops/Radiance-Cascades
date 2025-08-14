## Radiance Cascades for ML (Minimal Demo)

This repo provides a minimal PyTorch implementation of a cascaded, coarse-to-fine field predictor trained with multi-scale residual losses. It demonstrates how the "Radiance Cascades" idea can be used as an inductive bias in machine learning.

### Quickstart

- Create a conda env and install deps:

```bash
conda create -y -n radiance-cascades-ml python=3.10
conda activate radiance-cascades-ml
pip install -r requirements.txt
```

- (Optional) Verify GPU availability:

```bash
python -c "import torch; print('cuda available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

- Run the demo training loop:

```bash
python train_demo.py --epochs 2000 --num-levels 4 --hidden-dim 64 --batch-size 4096 --input-dim 3 --output-dim 1
```

During training, levels are enabled progressively (curriculum). Each level predicts a residual that refines the cumulative field. The script uses early-exit inference based on residual magnitude.

### Files
- `cascades/cascaded_field.py`: The `CascadedField` PyTorch module.
- `train_demo.py`: Synthetic task demonstrating multi-scale residual training and early exit.
- `requirements.txt`: Minimal dependencies.

### Notes
- This is a small educational example, not an optimized renderer or NeRF.
- For real tasks, replace the synthetic target with your data/model objective, adjust level scheduling, and consider uncertainty heads or learned refinement triggers.

### Spatiotemporal RGB demo

Train a single cascaded model on (x,y,t) with Fourier features to generate RGB frames, then render a side-by-side video:

```bash
conda activate radiance-cascades-ml
python video_st_demo.py --side 192 --num-frames 90 --epochs 1500 --batch-size 8192 --ff-freqs 8 --num-levels 5 --hidden-dim 128 --output cascades_st_rgb.mp4
```

The output video shows target (left) vs prediction (right). The model conditions on time through Fourier features and can early-exit during inference when residual energy is small.

### Anytime evaluation and distillation

- Measure quality/latency vs. max cascade levels:
```bash
python anytime_eval.py --num-levels 5 --hidden-dim 96 --layers-per-level 2 --epochs 800 --batch-size 65536
```
- Distill a student MLP from the cascaded teacher with randomized max-levels for anytime behavior:
```bash
python distill_demo.py --input-dim 2 --output-dim 1
```
The student provides faster single-shot inference; the teacher retains anytime controllability.
