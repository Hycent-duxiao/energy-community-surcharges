"""1-minute household base load (non-HVAC electricity) from NREL ResStock, Merced County, California.

Source: NREL End-Use Load Profiles, ResStock 2025 Release 1, AMY2018 weather, baseline (upgrade 0),
CC-BY-4.0, doi:10.25984/1876417; copies in raw/nrel_resstock/2025_amy2018_release_1/.

Selection: 50 of the 262 Single-Family Detached samples of Merced County (G0600470), drawn with
pandas .sample(n=50, random_state=42) from the samples in the order of the release metadata.

Time: ResStock 15-minute values are energy (kWh) per interval, stamped at the END of the interval
on a fixed UTC-5 clock (found by checking PV output against solar noon, see docs/). Each row of the
output (time base: timebase.py, year 2018) takes the interval that contains its UTC instant;
power [kW] = energy [kWh] x 4, so the value is constant within each 15 minutes. The local year
ends 3 h after the ResStock year (UTC-5 vs PST): the readings 2018-12-31 21:00-23:59 carry the
values of the same clock minutes one day earlier (timestamp_utc gives the instant actually carried).

Flag column 'Data Flag [-]' (applies to all power columns): 0 = the ResStock interval that contains
the row's instant, 1 = carried from the same clock minute one day earlier (the last 180 minutes).

Columns [kW]:
  Equipment Electric Power   total - cooling - heating (incl. fans/pumps and heat-pump backup);
                             i.e. everything except space conditioning; includes EV charging if any
  Cooling Electric Power     cooling + cooling_fans_pumps
  Heating Electric Power     heating + heating_fans_pumps + heating_hp_bkup + heating_hp_bkup_fa
  EV Charging Electric Power ev_charging
  Total Electric Power       total consumption (before PV)
  PV Generation              -pv (>= 0)

Usage (needs pyarrow):
  python code/build/build_base_load_resstock.py --release raw/nrel_resstock/2025_amy2018_release_1 \
      --outdir data/base_load/resstock_merced
"""
import argparse, io, os, tarfile
import numpy as np
import pandas as pd

from timebase import clock, instants, time_columns

YEAR = 2018
COUNTY = 'G0600470'
N, SEED = 50, 42
STAMP_OFFSET = pd.Timedelta(hours=5)          # ResStock stamps are UTC-5
E = lambda d, k: d[f'out.electricity.{k}.energy_consumption..kwh']
COOL = ['cooling', 'cooling_fans_pumps']
HEAT = ['heating', 'heating_fans_pumps', 'heating_hp_bkup', 'heating_hp_bkup_fa']
META_COLS = ['bldg_id', 'weight', 'in.county', 'in.county_name', 'in.geometry_building_type_recs', 'in.sqft..ft2',
             'in.bedrooms', 'in.occupants', 'in.vintage', 'in.hvac_cooling_type', 'in.heating_fuel',
             'in.water_heater_fuel', 'in.has_pv', 'in.weather_file_city',
             'out.electricity.total.energy_consumption..kwh', 'out.electricity.cooling.energy_consumption..kwh',
             'out.electricity.heating.energy_consumption..kwh']


def read_metadata(release: str) -> pd.DataFrame:
    with tarfile.open(os.path.join(release, 'metadata', 'CA_upgrade0.csv.gz'), 'r:gz') as t:
        f = t.extractfile('CA_upgrade0.csv')
        return pd.read_csv(io.BytesIO(f.read()), low_memory=False, usecols=lambda c: c in META_COLS)


def convert(path: str) -> pd.DataFrame:
    d = pd.read_parquet(path)
    start_utc = pd.DatetimeIndex(d.timestamp) - pd.Timedelta(minutes=15) + STAMP_OFFSET
    kw = pd.DataFrame({
        'Equipment Electric Power [kW]': E(d, 'total') - sum(E(d, k) for k in COOL + HEAT),
        'Cooling Electric Power [kW]': sum(E(d, k) for k in COOL),
        'Heating Electric Power [kW]': sum(E(d, k) for k in HEAT),
        'EV Charging Electric Power [kW]': E(d, 'ev_charging'),
        'Total Electric Power [kW]': E(d, 'total'),
        'PV Generation [kW]': -E(d, 'pv'),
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
        out[c] = values[c].round(4).to_numpy() + 0.0           # +0.0 turns -0.0 into 0.0
    out['Data Flag [-]'] = missing.astype(int)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--release', required=True); ap.add_argument('--outdir', required=True)
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    meta = read_metadata(a.release)
    pool = meta[(meta['in.county'] == COUNTY) & (meta['in.geometry_building_type_recs'] == 'Single-Family Detached')]
    chosen = pool.sample(n=N, random_state=SEED).sort_values('bldg_id')
    chosen.to_csv(os.path.join(a.outdir, 'buildings.csv'), index=False)
    for b in chosen.bldg_id:
        out = convert(os.path.join(a.release, 'timeseries_upgrade0', f'{b}-0.parquet'))
        out.to_csv(os.path.join(a.outdir, f'base_load_resstock_{b}_2018_1min.csv'), index=False)
    print(f'wrote {len(chosen)} buildings (pool {len(pool)}) to {a.outdir}')


if __name__ == '__main__':
    main()
