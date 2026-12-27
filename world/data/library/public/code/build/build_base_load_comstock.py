"""1-minute office base load (interior lighting and plug/process equipment) from NREL ComStock, one small office.

Source: NREL End-Use Load Profiles, ComStock 2025 Release 1, AMY2018 weather, baseline (upgrade 0),
CC-BY-4.0; copies in raw/nrel_comstock/2025_amy2018_release_1/ (Merced County metadata
CA_G0600470_upgrade0.csv.gz and the time series <bldg_id>-0.parquet).

Selection (by hand, recorded here): building 39588, a ComStock SmallOffice sampled for Merced County
(G0600470): 21,000 ft2, 2 storeys, built 1980-1989, opens 07:00 on weekdays for 10 h, simulated with
Sacramento 2018 weather (Central Valley; ComStock assigns its county samples to nearby weather
stations). Its interior lighting + equipment use is 116.3 MWh/yr, the size of the office in a simulated
energy-community study. Building 39559 (raw/ copy kept) was the first candidate and was dropped: it
was simulated with Lake Tahoe weather and opens 05:45.

Time: as for ResStock (build_base_load_resstock.py), the 15-minute values are energy (kWh) per
interval stamped at the END of the interval on a fixed UTC-5 clock. Evidence for UTC-5 in this
release: exterior lighting (astronomical clock) of building 39588 switches off at stamp ~07:45 and on
at ~22:15 in June, and off ~10:15 / on ~19:45 in December; Sacramento sunrise/sunset are ~04:42 /
19:30 PST in June and ~07:15 / 16:45 PST in December, i.e. the stamps run 3 h ahead of PST.
Interior lighting ramps up over several hours (a diversity schedule), so it does not pin the clock
down to better than an hour; the ramp at stamps 06:00-10:30 is 03:00-07:30 PST, ending at opening.
Each output row takes the interval that contains its UTC instant; power [kW] = energy [kWh] x 4.
The last 180 minutes of the local year carry the same clock minutes one day earlier (Data Flag 1).

Columns [kW]:
  Base Load Electric Power        interior lighting + interior equipment (plug and process loads)
  Interior Lighting Electric Power
  Interior Equipment Electric Power
  Total Electric Power            total building electricity (incl. HVAC, exterior lighting), for reference

Usage (needs pyarrow):
  python code/build/build_base_load_comstock.py --release raw/nrel_comstock/2025_amy2018_release_1 \
      --outdir data/base_load/comstock_merced
"""
import argparse, os
import pandas as pd

from timebase import clock, instants, time_columns

YEAR = 2018
BLDG = 39588
STAMP_OFFSET = pd.Timedelta(hours=5)          # ComStock stamps are UTC-5
E = lambda d, k: d[f'out.electricity.{k}.energy_consumption']


def convert(path: str) -> pd.DataFrame:
    d = pd.read_parquet(path)
    start_utc = pd.DatetimeIndex(d.timestamp) - pd.Timedelta(minutes=15) + STAMP_OFFSET
    kw = pd.DataFrame({
        'Base Load Electric Power [kW]': E(d, 'interior_lighting') + E(d, 'interior_equipment'),
        'Interior Lighting Electric Power [kW]': E(d, 'interior_lighting'),
        'Interior Equipment Electric Power [kW]': E(d, 'interior_equipment'),
        'Total Electric Power [kW]': E(d, 'total'),
    }).set_axis(start_utc.tz_localize('UTC')) * 4.0
    local = clock(YEAR)
    utc = instants(local)
    missing = ~utc.floor('15min').isin(kw.index)
    carried = utc.where(~missing, utc - pd.Timedelta(days=1))
    if missing.sum() != 180 or not (local[missing] >= pd.Timestamp(f'{YEAR}-12-31 21:00')).all():
        raise ValueError(f'unexpected coverage gap: {missing.sum()} minutes')
    values = kw.reindex(carried.floor('15min'))
    if values.isna().any().any():
        raise ValueError('values missing after mapping')
    out = time_columns(local)
    out['timestamp_utc'] = carried.strftime('%Y-%m-%dT%H:%M:%SZ')
    for c in values.columns:
        out[c] = values[c].round(4).to_numpy() + 0.0
    out['Data Flag [-]'] = missing.astype(int)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--release', required=True); ap.add_argument('--outdir', required=True)
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    out = convert(os.path.join(a.release, f'{BLDG}-0.parquet'))
    out.to_csv(os.path.join(a.outdir, f'base_load_comstock_{BLDG}_2018_1min.csv'), index=False)
    print(f'wrote building {BLDG} to {a.outdir}')


if __name__ == '__main__':
    main()
