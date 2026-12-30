# Independent rating of controller capability profiles

Thank you for helping validate the capability profiles used in the controller-selection framework.

## What to do

1. Open `rating_form.csv` (Excel or any spreadsheet program).
2. For each of the 23 base control methods, enter one level (1, 2 or 3) in each of the eight criterion columns.
   Rate the **standard form of the method as described in a textbook**, not its best research variant.
3. In `confidence_1to3`, say how confident you are for that row (1 low, 3 high).
4. Please work **independently**. Do not look at the author's table (Table 3 of the paper) before you finish.
5. Save the file as `rating_<your initials>.csv` and return it.

Expected time: 30–45 minutes.

## Level definitions

**Supply criteria: what the method needs (lower = needs less)**

| Column | 1 | 2 | 3 |
|---|---|---|---|
| `r1_model_needed` | No model needed (step tests, data, or expert knowledge) | Approximate low-order or nominal model | Accurate, validated model (usually state space) |
| `r7_compute_needed` | Low-cost MCU, O(1)–O(n) operations per sample | Embedded processor: matrix operations or a small online optimization | Ample computing: fast online optimization, NN inference, or offline training on large data |

**Demand criteria: the highest level the method handles by design (higher = more capable)**

| Column | 1 | 2 | 3 |
|---|---|---|---|
| `c2_performance` | Coarse regulation within a band | Standard tracking and regulation | High bandwidth, high precision, or an explicit optimality requirement |
| `c3_coupling` | SISO or decoupled loops | A few loops with weak or moderate interaction | Strongly coupled MIMO |
| `c4_nonlinearity` | Linear around an operating point | Smooth nonlinearity or parameter variation over the range | Strong or non-smooth nonlinearity over a wide envelope |
| `c5_uncertainty` | Small, well-modelled uncertainty | Moderate parameter drift or unmeasured disturbances | Large uncertainty, with a formal robustness or bounded-error guarantee |
| `c6_constraints` | Input saturation only (anti-windup) | Input amplitude/rate limits respected during transients | State or output constraints with guaranteed satisfaction |
| `c8_smoothness` | Command switches or varies rapidly (switching actuators only) | Acceptable for standard electric drives; some high-frequency activity | Smooth; low high-frequency gain; suitable for wear-sensitive actuators or noisy sensors |

## Analysis (for the authors)

Put all returned files in a folder such as `ratings/` and run:

```
python agreement.py ratings/
```

The script reports:

- Krippendorff's alpha (ordinal), overall and per criterion;
- each rater's agreement with the published profile table;
- the median profile across raters;
- the entries where raters disagree by two levels.

It also writes `median_profiles.csv`. To re-run the case studies with the experts' profiles, replace the profile tuples in `selection.py` with these values and run it again.

As a guideline, alpha ≥ 0.80 indicates reliable ratings, and 0.667 ≤ alpha < 0.80 supports tentative conclusions (Krippendorff 2004).
