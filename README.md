# Gym member segments: who should get the monthly offer?

K-means clustering that splits gym members into segments from how they use the gym and who they are, then decides which segments get the monthly $10 extras credit.

## Data

- `data/gym_members.csv`: 330 members, one row per member, averages over the last 3 months (age, visits per month, minutes per visit, classes per month, months a member, monthly extras spend).

## How to reproduce every number

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python analysis.py
```

The 70/30 split and k-means use a fixed random seed (42), so every run gives the same numbers.

## What the script does

1. **Split:** 330 members into 231 training and 99 test members. Scaling (standardize each feature) is fitted on training members only.
2. **Fit:** k-means for k = 1 to 8 on the six features (`member_id` left out: it is only a label). Within-group spread (sum of squared distances to the nearest center) is plotted against k. The elbow is at k = 4.
3. **Test fit:** no refit. Each test member is assigned to the nearest training center and the spread is summed for every k. The test curve also bends at k = 4; test spread drops from 601 (k = 1, baseline) to 150 (k = 4, v1).
4. **Decision:** `credit_rule(member)` returns the member's segment and whether it gets the credit. A segment gets the credit if, member by member, crediting its training members nets the gym more than $0. The new member in the assignment (age 30, 4 visits, 42 minutes, 1 class, 5 months, $10 extras) lands in Newcomers and gets the credit.
5. **Value:** finance's assumptions applied member by member to all 330 members: $10 cost per credited member; members spending $20+ spend the same anyway (−$10); members under $20 spend $25 more at 60% margin (+$5). Baseline (credit to everyone) nets −$1,200 a month; v1 (credit to Newcomers only) nets +$185.

Segments (numbered by average extras spend): Newcomers, Veterans, Regulars, Class Spenders. Names are set in `SEGMENT_NAMES` at the top of `analysis.py`.

## Outputs (`outputs/`)

| File | Contents |
|---|---|
| `analysis_output.txt` | Full printed output |
| `elbow_train_vs_test.csv` | Training and test spread for k = 1 to 8 |
| `segment_centers_train.csv` | Group centers (average training member), original units |
| `segment_profiles.csv` | All 330 members by segment: averages, counts, credit decision |
| `credit_value_baseline_vs_v1.csv` | Monthly net from the credit, baseline vs v1 |
| `elbow_train_vs_test.png` | Chart: elbow plot, training and test curves |
| `credit_net_baseline_vs_v1.png` | Chart: monthly net from the credit, baseline vs v1 |
| `table_test_spread.png` | Table image: test spread at k = 1 vs k = 4 |
| `table_segments.png` | Table image: one column per segment, with the new member's segment |
| `table_credit_value.png` | Table image: monthly net, baseline vs v1 |

All charts and table images are drawn by `analysis.py` (bottom of the file).
