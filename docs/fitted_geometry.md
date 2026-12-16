# Image-estimated geometry verification

Development only. Fit opposing quadratic flanks 4–9 pixels from an estimated axis and infer the center and separation from the CNN image. Assume a prelocalized crop. No true centers, masks, twin or class enter this fit. Retain all weak fits with a flagged fallback. Model three local gaps and, per gap, open or joined with 0.6, 1.6 or 3.2 pixel necks. These are continuous local hypotheses, which may become indistinguishable on a pixel grid. Keep all remaining image pixels common. Compare average Poisson likelihoods with equal class mass and uniform weights within each class.

Primary endpoint remains automatic misses with 10% reviewed. Compare margin, prior edits and new equal-rank fusion on identical CNN 1 calls in each arm. Prior calls retain the known seed locations. Never use privileged ideal-observer scores. Review at 5% and 20% is secondary. Check the fit using image distances as a control and report uncertainty across scenes. Keep independent splits untouched.

## Results

For each arm, 40 validation scenes gave 320 bridges and 320 open observations. All 640 images yielded at least six usable flank rows. Open-gap MAE was 0.501 px with all views and 0.661 px with withheld angles. This evaluates extrapolated local separation, not calibrated dimensions. A post hoc equality check found 10/1920 full-view and 11/1920 withheld open vs 0.6 px alternative pairs with identical raster samples. No observation tied at all three gap settings. Keep these ambiguous templates in the mixture.

| Arm | Ranking at 64 reviews | Miss | Alarm | Correct releases |
|---|---|---:|---:|---:|
| Reused | Margin | 61 | 72 | 214 |
| Reused | Earlier edits | 65 | 75 | 211 |
| Reused | Fitted image | 59 | 63 | 218 |
| Reused | Fitted counts | 59 | 62 | 222 |
| Withheld | Margin | 77 | 75 | 209 |
| Withheld | Earlier edits | 78 | 72 | 212 |
| Withheld | Fitted image | 75 | 65 | 211 |
| Withheld | Fitted counts | 77 | 66 | 225 |

Count ranking minus margin, 95% exploratory paired scene intervals on count differences, 5,000 draws. Reused misses -2 [-13,+4], alarms -10 [-21,+3]. Withheld misses 0 [-6,+4], alarms -9 [-16,-3]. Neither arm establishes fewer missed bridges. Compared to fitted image evidence the count method tied on misses and improved one alarm in the reused arm, then had two more misses and one more alarm in the withheld arm. The image comparator uses minimum squared edit cost while the count method marginalizes over alternatives. Align nuisance aggregation before attributing differences solely to projection information. No edits improved count fit for 131 reused and 108 withheld images versus 418 and 301 previously. Candidate multiplicity differs, so this alone cannot establish stronger geometry recovery.

Next isolate the geometry change with matched aggregation and other seeds. No labels were used in fitting. The new ranking still inherits the original seed-based image classifier. This remains an exploratory study of previously inspected validation scenes.
