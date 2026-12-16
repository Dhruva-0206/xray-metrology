# V2 exploratory detectability protocol

Before scoring, fix threshold at 0.5, 4-connected paths between the two known central seeds as primary and 8-connected paths as sensitivity. A missing seed requires review. No method gets credit for a review. Score 40 validation scenes separately from 200 training scenes. Exclude calibration, test and shift. Frozen V1 CNNs have never seen a connected target in training. Compare FBP, Gaussian sigma 1 and all four checkpoints without tuning.

Report misses among true bridges, false connections among open twins and reviews. Count lost bridges relative to correctly connected FBP and invented connections relative to correctly separated FBP, plus corrections. Split by clean-grid visibility. Use paired scene bootstrap intervals on validation, retaining both twins and all acquisitions. Report width, gap, view count, flux and blur. Total dose changes with views. These are simulated thresholded connectivity calls only.
