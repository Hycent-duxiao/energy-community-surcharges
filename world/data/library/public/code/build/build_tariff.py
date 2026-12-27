"""Build the 1-minute 2016 retail price input from PG&E Schedule E-TOU, Option B.

E-TOU Option B is PG&E's non-tiered residential time-of-use rate, opened on
1 March 2016. The prices below are the total energy rates ($/kWh) for non-CARE
customers in the tariff sheets of five PG&E advice letters (download them with
code/fetch_sources.py):

* AL 4795-E   (March 1, 2016 Electric Rate Changes)
* AL 4805-E-A (March 24, 2016 Electric Rate Changes, supplemental)
* AL 4810-E-A (Residential Rate Reform Electric Rate Changes, effective June 1, 2016)
* AL 4884-E   (August 1, 2016 Electric Rate Change)
* AL 4906-E-A (October 1, 2016 Electric Rate Changes, supplemental)

The chain of Option B rate sheets is 36120-E (4795-E) -> 36502-E (4805-E-A) ->
36715-E (4810-E-A) -> 37074-E (4884-E) -> 37521-E (4906-E-A); no advice letter up
to AL 5050-E replaces 37521-E, so the October 1 rates hold to the end of 2016.

Time periods (Special Condition 2 of the schedule):

* Peak: 4:00 p.m. to 9:00 p.m., Monday through Friday, except holidays.
* Off-peak: all other times, including holidays.
* Summer: June 1 through September 30. Winter: October 1 through May 31.
* Holidays: New Year's Day, Presidents' Day, Memorial Day, Independence Day,
  Labor Day, Veterans Day, Thanksgiving Day and Christmas Day, on the dates on
  which they are legally observed.

Flag column: 0 = the rate in force, 1 = January-February (see next paragraph).

The schedule did not exist before 1 March 2016; January and February use the
rates that took effect on that date. Fixed charges (the delivery minimum bill and
the California Climate Credit) do not depend on the dispatch and are omitted.

Usage::

    python code/build/build_tariff.py --output data/tariff/tariff_pge_etou_b_2016_1min.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from timebase import clock, time_columns
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, Holiday, USLaborDay, USMemorialDay, USPresidentsDay,
    USThanksgivingDay, nearest_workday)

YEAR = 2016
PRICE = 'Electricity Pricing [$/kWh]'
FLAG = 'Electricity Pricing Flag [-]'   # 0 = rate in force, 1 = before Option B opened (rates of 1 March applied)
OPENED = pd.Timestamp('2016-03-01')
PEAK_HOURS = (16, 21)
SUMMER_MONTHS = (6, 7, 8, 9)

# (effective date, advice letter, summer peak, summer off-peak, winter peak, winter off-peak)
RATE_REVISIONS = (
    ('2016-01-01', 'AL 4795-E', 0.35611, 0.25305, 0.21864, 0.19985),
    ('2016-03-24', 'AL 4805-E-A', 0.35600, 0.25294, 0.21854, 0.19974),
    ('2016-06-01', 'AL 4810-E-A', 0.35641, 0.25335, 0.21895, 0.20015),
    ('2016-08-01', 'AL 4884-E', 0.35632, 0.25326, 0.21886, 0.20006),
    ('2016-10-01', 'AL 4906-E-A', 0.35817, 0.25511, 0.22071, 0.20191),
)


class ETOUHolidayCalendar(AbstractHolidayCalendar):
    """Holidays priced as off-peak under Schedule E-TOU."""

    rules = [
        Holiday("New Year's Day", month=1, day=1, observance=nearest_workday),
        USPresidentsDay,
        USMemorialDay,
        Holiday('Independence Day', month=7, day=4, observance=nearest_workday),
        USLaborDay,
        Holiday('Veterans Day', month=11, day=11, observance=nearest_workday),
        USThanksgivingDay,
        Holiday('Christmas Day', month=12, day=25, observance=nearest_workday),
    ]


def price_series(index: pd.DatetimeIndex) -> pd.Series:
    """Return the E-TOU Option B energy price ($/kWh) at each local timestamp."""
    holidays = ETOUHolidayCalendar().holidays(index[0].normalize(), index[-1].normalize())
    business_day = (index.weekday < 5) & ~index.normalize().isin(holidays)
    peak = business_day & (index.hour >= PEAK_HOURS[0]) & (index.hour < PEAK_HOURS[1])
    summer = index.month.isin(SUMMER_MONTHS)
    price = pd.Series(float('nan'), index=index)
    for start, _, summer_peak, summer_off, winter_peak, winter_off in RATE_REVISIONS:
        active = index >= pd.Timestamp(start)
        price[active & summer & peak] = summer_peak
        price[active & summer & ~peak] = summer_off
        price[active & ~summer & peak] = winter_peak
        price[active & ~summer & ~peak] = winter_off
    if price.isna().any():
        raise ValueError('every timestamp must be covered by a rate revision')
    return price


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    index = clock(YEAR)
    output = time_columns(index)
    # the price follows the clock reading; on the spring-forward day the readings 02:00-02:59
    # fall on a Sunday, which is off-peak like the 03:00-03:59 data they carry
    output[PRICE] = price_series(index).to_numpy()
    output[FLAG] = (index < OPENED).astype(int)
    output.to_csv(args.output, index=False)
    print(f'wrote {args.output}; mean price {output[PRICE].mean():.5f} $/kWh')


if __name__ == '__main__':
    main()
