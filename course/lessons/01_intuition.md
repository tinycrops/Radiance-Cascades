# RC Intuition (2-minute skim)

Think pyramid:
- Level 0: get the big shapes right.
- Level 1..L: add what's missing (residuals). Stop when there's nothing left worth fixing.

Tiny math (friendly):
- y = sum_k r_k(x)
- Each r_k learns: target − (sum of earlier residuals)
- Early exit if |r_k| is tiny or uncertainty is low.

Why this helps learning:
- Coarse targets are easy → fast stable training
- Later residuals focus on hard-spots, not everything
- You can pause any time and still have a valid output

Where it shines:
- Fields (images, SDFs, radiance), video, 3D rays
- Compute budgets, mobile/real-time, interactive apps
