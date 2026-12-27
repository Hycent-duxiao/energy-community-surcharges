"""Build the 1-minute weather input from NOAA USCRN 5-minute observations.

Source: U.S. Climate Reference Network (USCRN), station Merced 23 WSW, California
(WBAN 93243, 37.24 N, 120.88 W), product ``subhourly01``. Each record holds the
mean air temperature and mean global horizontal irradiance over the five minutes
that end at its UTC timestamp.

Processing:

1. Missing values (-9999, -99999) and irradiance records whose quality flag is not 0
   become gaps. Negative irradiance is set to zero.
2. Gaps of at most one hour are interpolated linearly. Longer gaps take the mean
   of the same time on the neighbouring days, shifted linearly so that the fill
   meets the observed values on both sides of the gap.
3. The output calendar is local civil time (America/Los_Angeles) at one-minute
   resolution. Each minute row carries the 5-minute record whose interval contains
   that minute, so a 5-minute simulation that samples the first row of each step
   reads exactly the measured interval mean. Daylight-saving transitions follow
   timebase.py (spring forward: the readings 02:00-02:59 carry 03:00-03:59;
   fall back: first occurrence).
4. Each variable has a flag column saying where its value comes from:
   0 = measured (the USCRN record itself), 1 = linear interpolation across a gap
   (gaps of at most one hour), 2 = longer gap, filled from the neighbouring days (step 2),
   3 = (irradiance only) measured negative value set to 0.

Usage::

    python code/build/build_weather.py --raw-dir raw/noaa_uscrn --output data/weather/weather_merced_2016_1min.csv
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from timebase import clock, instants, time_columns

STATION = 'CA_Merced_23_WSW'
YEAR = 2016
TIMEZONE = 'America/Los_Angeles'
URL = 'https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/{year}/{name}'
# SHA-256 of the files downloaded; a mismatch means NOAA revised them.
SHA256 = {
    2016: 'e5b99f56b601b9b90036f6816bd646ca8fde67b996076c0798ea553f454969eb',
    2017: 'ee4579b4195491f6d553d5722ac8b33519adf55ce93757bfa3ea2cf94e500883',
}
COLUMNS = (
    'WBANNO UTC_DATE UTC_TIME LST_DATE LST_TIME CRX_VN LONGITUDE LATITUDE '
    'AIR_TEMPERATURE PRECIPITATION SOLAR_RADIATION SR_FLAG SURFACE_TEMPERATURE '
    'ST_TYPE ST_FLAG RELATIVE_HUMIDITY RH_FLAG SOIL_MOISTURE_5 SOIL_TEMPERATURE_5 '
    'WETNESS WET_FLAG WIND_1_5 WIND_FLAG').split()
MISSING = (-9999.0, -99999.0)      # USCRN missing-value codes (-99999 appears in some later files)
RECORD = pd.Timedelta(minutes=5)
MAX_LINEAR_GAP = pd.Timedelta(hours=1)
TEMPERATURE = 'Outdoor Drybulb Temperature [C]'
IRRADIANCE = 'Downwelling Global Solar [W/m2]'
FLAG = {TEMPERATURE: 'Outdoor Drybulb Temperature Flag [-]', IRRADIANCE: 'Downwelling Global Solar Flag [-]'}
MEASURED, LINEAR, PROFILE, CLIPPED = 0, 1, 2, 3


def file_name(year: int) -> str:
    return f'CRNS0101-05-{year}-{STATION}.txt'


def fetch(raw_dir: Path, year: int) -> Path:
    """Return the raw file for ``year``, downloading it if needed, after a checksum check."""
    path = raw_dir / file_name(year)
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL.format(year=year, name=path.name), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[year]:
        raise ValueError(f'{path} has SHA-256 {digest}, expected {SHA256[year]}')
    return path


def read_uscrn(paths: list[Path]) -> tuple[pd.DataFrame, pd.Series]:
    """Read USCRN files into temperature and irradiance indexed by UTC record end time,
    plus a mask of valid irradiance records that were negative (set to 0)."""
    frame = pd.concat(
        [pd.read_csv(path, sep=r'\s+', names=COLUMNS, dtype=str) for path in paths],
        ignore_index=True)
    index = pd.to_datetime(frame.UTC_DATE + frame.UTC_TIME, format='%Y%m%d%H%M')
    temperature = frame.AIR_TEMPERATURE.astype(float)
    irradiance = frame.SOLAR_RADIATION.astype(float)
    good_irradiance = ~irradiance.isin(MISSING) & (frame.SR_FLAG == '0')
    result = pd.DataFrame({
        TEMPERATURE: temperature.where(~temperature.isin(MISSING)),
        IRRADIANCE: irradiance.where(good_irradiance).clip(lower=0.0),
    })
    result.index = pd.DatetimeIndex(index, name='utc_end')
    clipped = pd.Series((good_irradiance & (irradiance < 0)).to_numpy(), index=result.index)
    if not result.index.is_monotonic_increasing or result.index.has_duplicates:
        raise ValueError('USCRN timestamps must be strictly increasing')
    expected = pd.date_range(result.index[0], result.index[-1], freq=RECORD)
    if not result.index.equals(expected):
        raise ValueError('USCRN records must form a regular 5-minute series')
    return result, clipped


def fill_gaps(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Fill short gaps linearly and long gaps with an offset-corrected diurnal profile.

    Returns the filled series and, per record, how it was filled (MEASURED, LINEAR or PROFILE)."""
    day = pd.Timedelta(days=1)
    profile = pd.concat([series.shift(freq=day), series.shift(freq=-day)], axis=1)
    profile = profile.reindex(series.index).mean(axis=1)
    filled = series.copy()
    method = pd.Series(MEASURED, index=series.index)
    missing = series.isna().to_numpy()
    start = 0
    while start < len(series):
        if not missing[start]:
            start += 1
            continue
        stop = start
        while stop < len(series) and missing[stop]:
            stop += 1
        if start == 0 or stop == len(series):
            raise ValueError(f'{series.name}: gap at the series boundary cannot be filled')
        before, after = start - 1, stop
        gap = slice(start, stop)
        weight = np.arange(1, stop - start + 1) / (stop - start + 1)
        duration = series.index[after] - series.index[before]
        reference = profile.iloc[[before, *range(start, stop), after]]
        if duration <= MAX_LINEAR_GAP + RECORD or reference.isna().any():
            if duration > MAX_LINEAR_GAP + RECORD:
                print(f'warning: {series.name} gap at {series.index[start]} has no diurnal '
                      'reference and is interpolated linearly')
            left, right = series.iloc[before], series.iloc[after]
            filled.iloc[gap] = left + weight * (right - left)
            method.iloc[gap] = LINEAR
        else:
            offset_left = series.iloc[before] - profile.iloc[before]
            offset_right = series.iloc[after] - profile.iloc[after]
            offset = offset_left + weight * (offset_right - offset_left)
            filled.iloc[gap] = profile.iloc[gap].to_numpy() + offset
            method.iloc[gap] = PROFILE
        start = stop
    return filled, method


def to_local_minutes(records: pd.DataFrame, flags: pd.DataFrame, year: int) -> pd.DataFrame:
    """Map each local civil minute of ``year`` to the 5-minute record that contains it."""
    local = clock(year)
    utc = instants(local).tz_localize(None)
    record_end = utc.floor(RECORD) + RECORD
    values = records.reindex(record_end)
    if values.isna().any().any():
        raise ValueError('USCRN records do not cover the full local calendar')
    output = time_columns(local)
    output[TEMPERATURE] = values[TEMPERATURE].round(1).to_numpy()
    output[IRRADIANCE] = values[IRRADIANCE].round(0).to_numpy()
    flag_values = flags.reindex(record_end)
    for column in (TEMPERATURE, IRRADIANCE):
        output[FLAG[column]] = flag_values[column].astype(int).to_numpy()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records, clipped = read_uscrn([fetch(args.raw_dir, YEAR), fetch(args.raw_dir, YEAR + 1)])
    gaps = records.isna().sum().to_dict()
    flags = pd.DataFrame(index=records.index)
    for column in (TEMPERATURE, IRRADIANCE):
        records[column], flags[column] = fill_gaps(records[column])
    flags.loc[clipped & (flags[IRRADIANCE] == MEASURED), IRRADIANCE] = CLIPPED
    out = to_local_minutes(records, flags, YEAR)
    out.to_csv(args.output, index=False)
    counts = {FLAG[c]: out[FLAG[c]].value_counts().sort_index().to_dict() for c in FLAG}
    print(f'wrote {args.output}; filled 5-minute gaps: {gaps}; minutes per flag: {counts}')


if __name__ == '__main__':
    main()
