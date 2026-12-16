# V2 paired retraining protocol

First matched run uses seed 42, 8 epochs, Adam 0.001, batch 32, the V1 residual CNN and minimum validation image L1. Match initialization and batch order for all variants. Use 200 training scenes and 40 validation scenes only. Keep V1 weights frozen as comparators. Primary comparison uses 0.50 and four neighbors. Secondary cutoffs minimize errors plus reviews on training data using the previous grid. Evaluate on identical validation scans. No confirmatory results or model superiority claims.

Use the same global L1 with optional 0.1 times a three-pixel morphological edge band L1 inside radius ten pixels around the midpoint of provided centers. Projection weight 0.002 on absolute count differences divided by detached predicted Poisson SD, averaged per batch. Model transmission before applying detector blur and photon flux. V2 losses differ from V1, so comparisons do not isolate dataset effects alone.

## Seed 42 results

Validation comprises 40 scene pairs with eight acquisitions each. Denominators are 320 bridges and 320 open pairs. A review is charged once in the composite total. Each method chooses its own secondary cutoff on training examples. The primary fixed-cutoff transitions compare to the same FBP calls. Selected-cutoff transitions include differences between cutoffs.

| Method | Best epoch | Image L1 | Fixed misses | Fixed alarms | Fixed reviews | Selected cutoff | Selected misses | Selected alarms | Selected reviews |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FBP | — | — | 93 | 73 | 6 | .35 | 51 | 87 | 3 |
| Image | 8 | .01616 | 68 | 109 | 0 | .60 | 72 | 101 | 0 |
| Boundary | 8 | .01679 | 105 | 72 | 0 | .45 | 101 | 73 | 0 |
| Projection | 8 | .01841 | 76 | 83 | 0 | .65 | 89 | 75 | 0 |
| Combined | 7 | .02019 | 100 | 74 | 0 | .60 | 105 | 72 | 0 |

CNN 3 recovered 17 misses and lost zero of the 224 bridges visible to FBP at 0.50. It introduced 11 false connections and cleared one alarm. Its error-or-review rate difference vs FBP was -2.03 percentage points (paired 95% interval -5.00 to +0.63). With training-selected cutoffs the difference was +3.59 points (-0.78 to +8.28). Percentile bootstrap over 40 whole scenes, 10,000 draws, seed 26403. These are exploratory, conditional on one training run, without multiple comparison correction. Three models selected the last epoch. No claim of convergence or superiority. The next comparison should match false alarm and review constraints across seeds.
