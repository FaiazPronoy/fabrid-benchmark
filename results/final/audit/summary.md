# Leakage audit of FabriD-final

- Threshold T: 0.5955, the 5th percentile of cosine similarity over 272 consecutive pairs at most 3 seconds apart on the same day, from 2088 old images
- Test groups whose highest score to the train part is at or above T: 63 of 63 (23 new, 40 old), listed in `group_links.csv`
- A test group is linked only if its highest score is at or above T and a person confirms on the contact sheet that the pair shows the same fabric; the decisions go into `configs/final/linked.yaml`
- The test contact sheets start with the best pair of every test group at or above T, then the strongest pairs of the test part; the valid sheets show the strongest pairs

| Part | Source | Images | At or above T | Share at T | Share at T - 0.05 | Share at T + 0.05 |
| --- | --- | --- | --- | --- | --- | --- |
| valid | all | 474 | 470 | 0.9916 | 0.9979 | 0.9662 |
| valid | new | 152 | 152 | 1.0000 | 1.0000 | 0.9934 |
| valid | old | 322 | 318 | 0.9876 | 0.9969 | 0.9534 |
| test | all | 493 | 489 | 0.9919 | 1.0000 | 0.9574 |
| test | new | 152 | 151 | 0.9934 | 1.0000 | 0.9671 |
| test | old | 341 | 338 | 0.9912 | 1.0000 | 0.9531 |
