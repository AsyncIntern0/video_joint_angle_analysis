# Correlation report (exploratory)

**Weight is NOT present in the annotations, so no weight correlation was computed.** Correlations below are against annotated box position instead. Distinct values per variable: {'H_cm': 2, 'hand_height_cm': 3, 'box_height_cm': 3}. hand_height_cm and box_height_cm are perfectly collinear in these annotations (same variable), so they give identical results. Variables with only 2-3 levels make this a group comparison more than a correlation.

Events analysed: 16 (grasp events labelled LIFTING and place events labelled PLACING, from 8 videos). Events from the same video / the same person are not independent, there are few distinct subjects and box positions, and annotation times are 1 s resolution; p-values are therefore optimistic and results indicate direction only. The correlation method is unchanged.

```
           feature annotation_variable  n_events  spearman_rho  p_value
 shoulder_left_max                H_cm        16         0.651    0.006
shoulder_left_mean                H_cm        16         0.651    0.006
shoulder_left_mean      hand_height_cm        16         0.460    0.073
shoulder_left_mean       box_height_cm        16         0.460    0.073
 shoulder_left_max      hand_height_cm        16         0.460    0.073
 shoulder_left_max       box_height_cm        16         0.460    0.073
        trunk_mean       box_height_cm        16        -0.307    0.248
        trunk_mean      hand_height_cm        16        -0.307    0.248
```
