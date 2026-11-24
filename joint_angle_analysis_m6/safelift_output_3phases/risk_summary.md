# Posture-risk summary (REBA-style screening, indicative only)

Carrying is flagged too short when its duration is below 0.3 s. Such carrying rows remain in the phase tables, but are excluded from riskiest-phase conclusions.
Highest mean posture score among eligible phases: **PLACING** (score 6.6; mean trunk 95th percentile 42 deg; left shoulder 95th percentile 82 deg; 2.2 s per video in a band >= 3). It was the riskiest phase in 6 of 8 videos.
Note: LIFTING is almost tied (score 6.5 vs 6.6). Scores are coarse integers, so the per-video ranking then rests on time spent in high-posture bands (a duration tie-break), not on a clearly worse posture.

Caveats: posture only (no load, neck, legs, wrist, twist or abduction); angles are single-camera estimates; right-shoulder/asymmetry unavailable when only one side faces the camera; phases with too few valid frames are left empty, so a phase can look safe only because it could not be measured (see `*_valid_frames` columns). The original eight-phase detector and its development-set annotation agreement were not retuned. The 16-video agreement was measured on the development set, not independent validation.