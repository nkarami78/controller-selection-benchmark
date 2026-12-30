# Controller selection framework and servo-drive benchmark

Code and simulation results for the manuscript "Selecting a Feedback Controller: A Review of 31 Control Methods with a Reproducible Selection Framework and a Servo-Drive Benchmark" by Nabil Karami.

## Requirements

Python 3, then:

```
pip install -r requirements.txt
```

## Selection framework

```
cd decision_framework
python selection.py
```

Runs the two-stage selection framework (capability profiles, compatibility function, screening, parsimony) and its sensitivity analyses. The generated LaTeX tables are in `decision_framework/out/`.

`decision_framework/expert_rating/` holds the rating form for independent experts, its instructions, and the agreement script. No expert ratings have been collected yet.

## Servo-drive benchmark

```
cd benchmark
python servo_benchmark.py
```

Simulates PID, LQR-I, MPC, SMC, ADRC, DOB-PID and fuzzy control on a servo drive with friction and load-torque steps, in three scenarios (nominal, torque-limited, noisy) and on 100 random plants.

| File | Content |
|---|---|
| `results.txt` | Numerical results |
| `results_table.tex`, `scenario_table.tex` | Tables of the paper |
| `benchmark_servo.png`, `.pdf` | Figure of the paper |

The controller update times depend on the computer, so they change from run to run.

The code was written with the assistance of Claude (Anthropic) under the direction of the author.
