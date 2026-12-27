"""Common time base of every 1-minute file in data/.

Each file has one row per minute of a local civil calendar year in California
(time zone America/Los_Angeles), in order, with no gaps and no duplicates:
525,600 rows (or 527,040 in a leap year). A row stands for the minute that starts
at its clock reading.

Daylight-saving transitions (the clock readings stay continuous):
  * spring forward: the readings 02:00-02:59 do not exist on the wall clock; these
    rows carry the data of 03:00-03:59 (one hour later).
  * fall back: the readings 01:00-01:59 occur twice; the rows carry the first
    (daylight-time, PDT) occurrence. The second (PST) hour is not in the file.

Columns written by time_columns():
  timestamp_utc  ISO 8601 UTC instant of the data the row carries, e.g. 2016-07-01T07:00:00Z
  local_time     local clock reading, 'YYYY-MM-DD HH:MM'
  Year, Month, Day, Hour, Minute   the same clock reading as integers
  Day Type       day of week of the clock reading, 1 = Monday ... 7 = Sunday
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIMEZONE = 'America/Los_Angeles'
TIME_COLUMNS = ['timestamp_utc', 'local_time', 'Year', 'Month', 'Day', 'Hour', 'Minute', 'Day Type']


def clock(year: int) -> pd.DatetimeIndex:
    """Continuous local clock readings of a calendar year, one per minute."""
    return pd.date_range(f'{year}-01-01', f'{year + 1}-01-01', freq='min', inclusive='left')


def instants(readings: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """UTC instant carried by each clock reading (spring-forward: +1 h; fall-back: first occurrence)."""
    aware = readings.tz_localize(TIMEZONE, ambiguous=np.ones(len(readings), dtype=bool),
                                 nonexistent=pd.Timedelta(hours=1))
    return aware.tz_convert('UTC')


def time_columns(readings: pd.DatetimeIndex) -> pd.DataFrame:
    utc = instants(readings)
    return pd.DataFrame({
        'timestamp_utc': utc.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'local_time': readings.strftime('%Y-%m-%d %H:%M'),
        'Year': readings.year, 'Month': readings.month, 'Day': readings.day,
        'Hour': readings.hour, 'Minute': readings.minute, 'Day Type': readings.weekday + 1,
    })
