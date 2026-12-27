"""Generate a household's 1-minute occupant behaviour for a year with model_human_behavior.py.

The rules (model_human_behavior.py, unchanged from the author's original script):
  * occupancy: one departure and one return per day, times drawn from normal
    distributions with separate parameters for work days and rest days;
  * target indoor temperature: one value per day, drawn from a seasonal normal
    distribution and rounded to 0.5 degC;
  * laundry: a task on a given day with a day-of-week probability, starting at a random
    occupied minute inside the allowed hours, with a normally distributed allowed waiting time.

Usage:  python code/build/build_behavior.py --config data/behavior/configs/001.yaml --seed 42 \
            --output data/behavior/behavior_001_2016_1min.csv
The published file 001 uses seed 42 (the seed fixed in the original script's entry point).
"""
import argparse
import yaml
import numpy as np

import model_human_behavior as m
from timebase import clock, time_columns

YEAR = 2016


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    np.random.seed(a.seed)
    cfg = yaml.safe_load(open(a.config, encoding='utf-8'))
    oc, tc, lc = cfg['OCCUPANCY'], cfg['TARGET_TEMPERATURE'], cfg['LAUNDRY']
    occ = m.model_occupancy(m.create_calendar(YEAR), work_days=oc['work_days'],
                            work_leave_time_mean_std=(oc['work_leave_time']['mean'], oc['work_leave_time']['std']),
                            work_back_time_mean_std=(oc['work_back_time']['mean'], oc['work_back_time']['std']),
                            rest_leave_time_mean_std=(oc['rest_leave_time']['mean'], oc['rest_leave_time']['std']),
                            rest_back_time_mean_std=(oc['rest_back_time']['mean'], oc['rest_back_time']['std']),
                            work_prob=oc['work_prob'])
    tt = m.model_target_temperature(occ, target_temp_config=tc)
    la = m.model_laundry_demand(tt, dow_prob=lc['dow_prob'], valid_hour=(lc['valid_hour']['start'], lc['valid_hour']['end']),
                                allowed_waiting_time_mean_std=(lc['allowed_waiting_time']['mean'], lc['allowed_waiting_time']['std']))
    out = time_columns(clock(YEAR))
    for c in ['Year', 'Month', 'Day', 'Hour', 'Minute', 'Day Type']:
        if not (out[c].to_numpy() == la[c].to_numpy()).all():
            raise ValueError(f'calendar mismatch in {c}')
    out['Occupancy [-]'] = la['Occupancy'].astype(int).to_numpy()
    out['Target Temperature [C]'] = la['Target Temperature'].to_numpy()
    out['Laundry Demand [-]'] = la['Laundry Demand'].astype(int).to_numpy()
    out['Laundry Allowed Waiting Time [min]'] = la['Laundry Allowed Waiting Time'].astype(int).to_numpy()
    out.to_csv(a.output, index=False)
    print(f'wrote {a.output}; occupancy mean {out["Occupancy [-]"].mean():.3f}; laundry tasks {int((out["Laundry Demand [-]"].diff() == 1).sum())}')


if __name__ == '__main__':
    main()
