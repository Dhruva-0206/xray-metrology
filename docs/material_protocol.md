# Equal-material controls protocol

Locked after V3 and before scoring this new experiment. Prior V3 cases stay retired. Run the fixed initial 15-view detector from the acquisition selection without changing its weights, threshold or temperature.

Use 240 nominal and 240 shifted geometries with keys 80000–80239 and 81000–81239. Preserve both fluxes and geometry strata. Generate five variants per scene on the same 8× subpixel grid. Verify both original images, connected paths by four-neighbor and separation even by eight-neighbor tests before pooling, plus equality of integrated object attenuation after pooling. Abort on violations. Count conservation refers to material, not transmitted photon counts.

1. Original open and original connected pair.
2. Cut the bridge centrally over min(0.8 × gap, 1.5 px) and put the removed material back near the gap without closing the slit.
3. Start open and add the full bridge excess to the joint flanks away from the neck.
4. Keep the bridge but remove that excess from the flanks to match the original open mass.

Primary endpoint is the paired change in the fraction of positive calls for the cut negative versus the original open negative, equally weighting domains and fluxes. Report two-sided percentile intervals from 5,000 paired scene resamples within domain, seed 81901. Secondary outcomes include per-variant call rates, paired ranking (half credit for ties), false alarms by geometry and flux, and the effect of removing mass while retaining the bridge. Compare against integrated clean mass and summed noisy log projections as scalar diagnostics. Use independent Poisson noise streams by variant and case (81902). No retuning or test-derived thresholds.

A rise in false alarms for the cut negative would demonstrate vulnerability to bridge-like disconnected structures. A difference between equal-mass variants would challenge a strict total-material-only explanation. Neither result can demonstrate learned topology, identify the internal mechanism or establish electrical performance.
