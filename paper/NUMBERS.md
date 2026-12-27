# Numbers of the paper

Written by `paper/check_numbers.py`: 172 values and statements, 0 that differ from the paper.

| Section | Quantity | Paper | Computed | Results |
|---|---|---|---|---|
| V-B | import above the cap without coordination (kWh/d) | 157 | 156.67 | runs/baselines |
| V-B | violation removed by storage and surcharge (%) | 98 | 98.35 | runs/eval2018, runs/baselines |
| V-B | social cost against no coordination (+ %) | 0.9 | 0.926 | runs/eval2018, runs/baselines |
| V-B | days without any violation, no coordination (%) | 2 | 2.20 | runs/baselines |
| V-B | days without any violation, proposed (%) | 52 | 51.88 | runs/eval2018 |
| V-B | mean surcharge of an event, least congested third of the days ($/kWh) | 0.02 | 0.0176 | runs/eval2018, runs/baselines |
| V-B | mean surcharge of an event, most congested third ($/kWh) | 0.20 | 0.1982 | runs/eval2018, runs/baselines |
| V-B | consumption during the event, less by (kWh) | 82 | 82.46 | runs/eval2018, runs/baselines |
| V-B | consumption in the four hours before the event, more by (kWh) | 11 | 11.41 | runs/eval2018, runs/baselines |
| V-B | consumption in the four hours after the event, more by (kWh) | 42 | 42.20 | runs/eval2018, runs/baselines |
| V-B | share of the ten worst days in the remaining violation (%) | 45 | 44.90 | runs/eval2018 |
| V-B | Fig. 5, day near the median: highest surcharge ($/kWh) | 0.12 | 0.1241 | runs/eval2018 |
| V-B | Fig. 5, day near the p90: highest surcharge ($/kWh) | 0.32 | 0.3199 | runs/eval2018 |
| V-B | Fig. 5, median day: the storage supplies two thirds of the reduction | yes | yes | runs/eval2018 |
| V-B | Fig. 5, day near the 90th percentile: the members supply half of the reduction | yes | yes | runs/eval2018 |
| V-B | storage with perfect foresight of the year leaves (kWh/d) | 35 | 35.28 | runs/baselines/storage_bound.json |
| V-B | the storage alone removes two thirds of the violation | yes | yes | runs/baselines |
| V-B | uniform surcharge: share of the excess in the first half of the event (%) | 82 | 81.82 | runs/baselines/runs/*/fixed |
| V-B | less violation than the uniform surcharge, lowest replication (%) | 54 | 54.22 | runs/eval2018, runs/baselines |
| V-B | less violation than the uniform surcharge, highest replication (%) | 66 | 65.50 | runs/eval2018, runs/baselines |
| V-B | payments relative to the uniform surcharge (%) | 19 | 18.70 | runs/eval2018, runs/baselines |
| V-B | the own-slot response leaves more violation than the uniform surcharge | yes | yes | runs/baselines |
| V-B | the fixed linear response leaves less than a fifth of the own-slot response | yes | yes | runs/baselines |
| V-B | fixed linear response against the proposed model, both pretrained (+ %) | 66 | 65.76 | runs/eval2018, runs/baselines |
| V-B | days with the true responses | 98 | 98.00 | runs/baselines/table_oracle.json (experiments/oracle_table.py) |
| V-B | these days are more congested than the average day | yes | yes | runs/baselines/table_oracle.json (experiments/oracle_table.py) |
| V-B | true responses: violation removed of what the storage leaves (%) | 97 | 97.15 | runs/baselines/table_oracle.json (experiments/oracle_table.py) |
| V-B | true responses: payments ($/d) | 73 | 72.51 | runs/baselines/table_oracle.json (experiments/oracle_table.py) |
| V-B | proposed on the same days: violation removed (%) | 94 | 93.55 | runs/baselines/table_oracle.json (experiments/oracle_table.py) |
| V-B | proposed on the same days: payments ($/d) | 148 | 147.71 | runs/baselines/table_oracle.json (experiments/oracle_table.py) |
| V-C | violation, unstructured, mean of the margins (kWh/d) | 3.69 | 3.6944 | runs/eval2018 |
| V-C | violation, proposed (kWh/d) | 2.78 | 2.7772 | runs/eval2018 |
| V-C | reduction (%) | 25 | 24.83 | runs/eval2018 |
| V-C | 95 % interval, low (%) | 16 | 15.82 | runs/eval2018 |
| V-C | 95 % interval, high (%) | 37 | 36.61 | runs/eval2018 |
| V-C | reduction, replication 1 (%) | 19 | 18.69 | runs/eval2018 |
| V-C | reduction, replication 2 (%) | 35 | 34.79 | runs/eval2018 |
| V-C | reduction, replication 3 (%) | 19 | 19.47 | runs/eval2018 |
| V-C | social cost, difference (%) | -0.09 | -0.0891 | runs/eval2018 |
| V-C | lower at every margin and in every tercile | yes | yes | runs/eval2018 |
| V-C | pairs of month and replication with less violation, of 36 | 34 | 34.00 | runs/eval2018 |
| V-C | largest exceedance, proposed, m = 10 kW (kW) | 79 | 78.83 | runs/eval2018 |
| V-C | largest exceedance, unstructured, m = 10 kW (kW) | 74 | 74.14 | runs/eval2018 |
| V-C | it occurs on the same day under both models in each replication | yes | yes | runs/eval2018 |
| V-C | on that day, for most decisions of the event, no surcharge up to the limit meets the cap | yes | yes | runs/eval2018 |
| V-C | members: other slots in which consumption falls (%) | 0.06 | 0.0644 | runs/response_models |
| V-C | members: raises after which the total rises (%) | 0.7 | 0.694 | runs/response_models |
| V-C | unstructured: other slots in which consumption falls (%) | 5.5 | 5.502 | runs/response_models |
| V-C | unstructured: raises after which the total rises (%) | 78 | 77.65 | runs/response_models |
| V-C | unstructured: energy moved to the other slots, too much by (%) | 65 | 64.78 | runs/response_models |
| V-C | unstructured, stretches: raises after which the total rises (%) | 8 | 7.58 | runs/response_models |
| V-C | unstructured, adapted, single slots: raises after which the total rises (%) | 82 | 81.57 | runs/gs_audit/truth.json |
| V-C | penalty: energy moved to the two neighboring slots (%) | 33 | 33.00 | runs/response_models |
| V-C | proposed: energy moved to the two neighboring slots (%) | 65 | 65.16 | runs/response_models |
| V-C | Fig. 8(a), mean absolute error over the other slots, proposed (kW) | 0.43 | 0.4338 | paper/data/response.json |
| V-C | Fig. 8(a), mean absolute error over the other slots, penalty (kW) | 0.67 | 0.6700 | paper/data/response.json |
| V-C | Fig. 8(a), mean absolute error over the other slots, unstructured (kW) | 0.79 | 0.7945 | paper/data/response.json |
| V-C | the penalty leaves more violation than no penalty | yes | yes | runs/eval2018, runs/baselines |
| V-C | the proposed model has the lowest violation, social cost and payments of the three | yes | yes | runs/eval2018, runs/baselines |
| V-C | violation in the slots that a surcharge has to keep, proposed (kWh/d) | 1.44 | 1.4395 | runs/violation_origin |
| V-C | the same, unstructured (kWh/d) | 2.39 | 2.3886 | runs/violation_origin |
| V-C | remaining violation, proposed (kWh/d) | 1.34 | 1.3378 | runs/violation_origin |
| V-C | remaining violation, unstructured (kWh/d) | 1.31 | 1.3058 | runs/violation_origin |
| V-C | errors above the margin are rarer under the proposed model at every margin | yes | yes | runs/violation_origin |
| V-D | decisions per model | 600 | 600.00 | runs/least |
| V-D | decisions whose caps can be met, proposed | 584 | 584.00 | runs/least |
| V-D | decisions whose caps can be met, unstructured | 585 | 585.00 | runs/least |
| V-D | proposed: the least feasible surcharge is found at every one of them; no two trajectories have a minimum that violates a cap | yes | yes | runs/least |
| V-D | unstructured: least feasible surcharge missing (%) | 5.0 | 4.957 | runs/least |
| V-D | lowest replication (%) | 0.5 | 0.500 | runs/least |
| V-D | highest replication (%) | 9.3 | 9.278 | runs/least |
| V-D | unstructured: decisions with two trajectories whose minimum violates a cap (%) | 95 | 95.38 | runs/least |
| V-D | median largest excess (kW) | 3.3 | 3.262 | runs/least |
| V-D | median number of sweeps, without jumps | 46 | 46.00 | runs/jumps/count |
| V-D | median number of sweeps, with jumps | 4 | 4.00 | runs/jumps/count |
| V-D | median number of batched model evaluations, without jumps | 1473 | 1473.00 | runs/jumps/count |
| V-D | median number of batched model evaluations, with jumps | 137 | 137.00 | runs/jumps/count |
| V-D | decisions not finished within 200 sweeps, without jumps | 14 | 14.00 | runs/jumps/count |
| V-D | with jumps all are finished | yes | yes | runs/jumps/count |
| V-D | where both finish, the surcharges differ by at most 0.0003 $/kWh | yes | yes | runs/jumps/count |
| V-D | timed decisions | 150 | 150.00 | runs/jumps/time |
| V-D | time with jumps, median (s) | 1.1 | 1.132 | runs/jumps/time |
| V-D | time with jumps, longest (s) | 4.7 | 4.741 | runs/jumps/time |
| V-D | time without jumps, median (s) | 11.9 | 11.872 | runs/jumps/time |
| V-D | time without jumps, longest (s) | 93.2 | 93.194 | runs/jumps/time |
| V-E | adaptation, proposed: reduction (%) | 47 | 47.10 | runs/eval2018 |
| V-E | 95 % interval, low (%) | 33 | 32.76 | runs/eval2018 |
| V-E | 95 % interval, high (%) | 59 | 59.44 | runs/eval2018 |
| V-E | adaptation, unstructured: reduction (%) | 41 | 41.40 | runs/eval2018 |
| V-E | 95 % interval, low (%) | 34 | 33.81 | runs/eval2018 |
| V-E | 95 % interval, high (%) | 50 | 50.31 | runs/eval2018 |
| V-E | forecast error after a surcharge, proposed, pretrained (kW) | 11.7 | 11.723 | paper/data/states.json |
| V-E | forecast error after a surcharge, proposed, adapted_induced (kW) | 7.6 | 7.648 | paper/data/states.json |
| V-E | forecast error after a surcharge, proposed, adapted_no_surcharge (kW) | 11.1 | 11.084 | paper/data/states.json |
| V-E | forecast error after a surcharge, unstructured, pretrained (kW) | 12.4 | 12.403 | paper/data/states.json |
| V-E | forecast error after a surcharge, unstructured, adapted_induced (kW) | 9.8 | 9.789 | paper/data/states.json |
| V-E | forecast error after a surcharge, unstructured, adapted_no_surcharge (kW) | 11.8 | 11.807 | paper/data/states.json |
| V-E | before adaptation this error is about twice that after six hours without a surcharge | yes | yes | paper/data/states.json |
| V-E | adapted without surcharge-induced states, proposed: below pretrained (%) | 9 | 8.90 | runs/plain_update (experiments/plain_table.py) |
| V-E | induced states against this control, proposed: reduction (%) | 42 | 41.93 | runs/plain_update (experiments/plain_table.py) |
| V-E | 95 % interval, low (%) | 30 | 29.85 | runs/plain_update (experiments/plain_table.py) |
| V-E | 95 % interval, high (%) | 54 | 53.58 | runs/plain_update (experiments/plain_table.py) |
| V-E | adapted without surcharge-induced states, unstructured: below pretrained (%) | 11 | 10.92 | runs/plain_update (experiments/plain_table.py) |
| V-E | induced states against this control, unstructured: reduction (%) | 34 | 34.21 | runs/plain_update (experiments/plain_table.py) |
| V-E | 95 % interval, low (%) | 22 | 21.91 | runs/plain_update (experiments/plain_table.py) |
| V-E | 95 % interval, high (%) | 45 | 44.55 | runs/plain_update (experiments/plain_table.py) |
| V-E | adaptation year: violation of the proposed below the unstructured model (%) | 24 | 24.00 | runs/timeline_results |
| V-F | violation at m = 5 kW (kWh/d) | 3.6 | 3.621 | runs/eval2018 |
| V-F | violation at m = 15 kW (kWh/d) | 2.1 | 2.127 | runs/eval2018 |
| V-F | payments at m = 5 kW ($/d) | 85 | 85.09 | runs/eval2018 |
| V-F | payments at m = 15 kW ($/d) | 138 | 138.12 | runs/eval2018 |
| V-F | social cost from m = 5 to 15 kW (+ %) | 0.6 | 0.589 | runs/eval2018 |
| V-F | answer error 0 %: violation, proposed (kWh/d) | 4.9 | 4.883 | runs/inexact (experiments/inexact_table.py) |
| V-F | answer error 0 %: violation, unstructured (kWh/d) | 5.8 | 5.800 | runs/inexact (experiments/inexact_table.py) |
| V-F | answer error 10 %: violation, proposed (kWh/d) | 5.0 | 4.972 | runs/inexact (experiments/inexact_table.py) |
| V-F | answer error 10 %: violation, unstructured (kWh/d) | 6.2 | 6.234 | runs/inexact (experiments/inexact_table.py) |
| V-F | difference (%) | -20 | -20.25 | runs/inexact (experiments/inexact_table.py) |
| V-F | 95 % interval, low (%) | -31 | -31.48 | runs/inexact (experiments/inexact_table.py) |
| V-F | 95 % interval, high (%) | -9 | -8.98 | runs/inexact (experiments/inexact_table.py) |
| V-F | answer error 20 %: violation, proposed (kWh/d) | 5.9 | 5.914 | runs/inexact (experiments/inexact_table.py) |
| V-F | answer error 20 %: violation, unstructured (kWh/d) | 6.3 | 6.285 | runs/inexact (experiments/inexact_table.py) |
| V-F | difference (%) | -6 | -5.90 | runs/inexact (experiments/inexact_table.py) |
| V-F | 95 % interval, low (%) | -19 | -19.25 | runs/inexact (experiments/inexact_table.py) |
| V-F | 95 % interval, high (%) | 5 | 5.46 | runs/inexact (experiments/inexact_table.py) |
| V-F | rule followers: violation without coordination (kWh/d) | 148 | 148.05 | runs/mixed (experiments/mixed_table.py) |
| V-F | removed by the proposed method (%) | 97 | 97.36 | runs/mixed (experiments/mixed_table.py) |
| V-F | rule followers: violation, proposed (kWh/d) | 3.9 | 3.916 | runs/mixed (experiments/mixed_table.py) |
| V-F | rule followers: violation, unstructured (kWh/d) | 4.0 | 4.013 | runs/mixed (experiments/mixed_table.py) |
| V-F | difference (%) | -2 | -2.42 | runs/mixed (experiments/mixed_table.py) |
| V-F | 95 % interval, low (%) | -12 | -12.19 | runs/mixed (experiments/mixed_table.py) |
| V-F | 95 % interval, high (%) | 9 | 9.20 | runs/mixed (experiments/mixed_table.py) |
| V-F | payments (%) | -8 | -7.83 | runs/mixed (experiments/mixed_table.py) |
| V-F | social cost (%) | -0.2 | -0.211 | runs/mixed (experiments/mixed_table.py) |
| V-F | both intervals of payments and social cost exclude zero | yes | yes | runs/mixed (experiments/mixed_table.py) |
| V-A, Table I | slot (min) | 15 | 15.00 | configs/coordinator_2018.yaml |
| V-A, Table I | priced slots H | 24 | 24.00 | configs/coordinator_2018.yaml |
| V-A, Table I | window L | 32 | 32.00 | configs/coordinator_2018.yaml |
| V-A, Table I | nominal cap (kW) | 360 | 360.00 | configs/coordinator_2018.yaml |
| V-A, Table I | storage, energy (kWh) | 200 | 200.00 | configs/coordinator_2018.yaml |
| V-A, Table I | storage, power (kW) | 60 | 60.00 | configs/coordinator_2018.yaml |
| V-A, Table I | storage, efficiency | 0.95 | 0.9500 | configs/coordinator_2018.yaml |
| V-A, Table I | maximum surcharge ($/kWh) | 0.60 | 0.6000 | configs/coordinator_2018.yaml |
| V-A, Table I | violation penalty ($/kWh) | 1.42 | 1.4200 | configs/coordinator_2018.yaml |
| V-A, Table I | feed-in tariff ($/kWh) | 0.08 | 0.0800 | configs/coordinator_2018.yaml |
| V-A, Table I | residual decay | 0.5 | 0.500 | configs/coordinator_2018.yaml |
| V-A, Table I | discount of a planned violation | 0.97 | 0.9700 | configs/coordinator_2018.yaml |
| V-A, Table I | storage wear ($/kWh) | 0.01 | 0.0100 | configs/coordinator_2018.yaml |
| V-A, Table I | charging margin (kW) | 15 | 15.00 | configs/coordinator_2018.yaml |
| V-A, Table I | iteration tolerance (kW, Sec. IV) | 0.05 | 0.0500 | configs/coordinator_2018.yaml |
| V-A, Table I | households | 25 | 25.00 | configs/coordinator_2018.yaml |
| V-A, Table I | event, shortest (h) | 4 | 4.00 | configs/coordinator_2018.yaml |
| V-A, Table I | event, longest (h) | 8 | 8.00 | configs/coordinator_2018.yaml |
| V-A, Table I | notice (h) | 4 | 4.00 | configs/coordinator_2018.yaml |
| V-A, Table I | curtailment ratio, low (%) | 20 | 20.00 | configs/coordinator_2018.yaml |
| V-A, Table I | curtailment ratio, high (%) | 35 | 35.00 | configs/coordinator_2018.yaml |
| V-A, Table I | every event starts between 12:00 and 20:00, one on every day | yes | yes | runs/baselines |
| V-A, Table I | encoder layers | 2 | 2.00 | models |
| V-A, Table I | encoder width | 128 | 128.00 | models |
| V-A, Table I | energy pools G | 12 | 12.00 | models |
| V-A, Table I | curtailment steps | 2 | 2.00 | models |
| V-A, Table I | parameters, proposed (million) | 0.4 | 0.425 | models |
| V-A, Table I | parameters, unstructured (million) | 0.4 | 0.449 | models |
| V-A, Table I | epochs, pretraining | 200 | 200.00 | configs/methods.yaml |
| V-A, Table I | epochs, each month | 50 | 50.00 | configs/methods.yaml |
| V-A, Table I | weight of the change in the loss | 4 | 4.00 | scripts/train_interface.py |
| Abstract | energy imported above the cap, removed (%) | 98 | 98.35 | runs/eval2018, runs/baselines |
| Abstract | social cost less than 1 % higher | yes | yes | runs/eval2018, runs/baselines |
| Abstract, I | the structure reduces the remaining violations by about a quarter | yes | yes | runs/eval2018 |
| I | learning at surcharge-induced states against other states: about (%) | 40 | 40.00 | runs/plain_update |
| VI | surcharge-induced states reduce the violations by more than 40 % | yes | yes | runs/eval2018 |
| VI | other states: about (%) | 10 | 9.91 | runs/plain_update |
| VI | the whole difference stems from the slots that a surcharge has to keep | yes | yes | runs/violation_origin |
