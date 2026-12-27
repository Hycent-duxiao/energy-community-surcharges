"""Occupant-behaviour model (original research script, unchanged apart from this docstring).
Use code/build/build_behavior.py to generate data; the __main__ block below is the original
example and expects a demand_config_storage/ folder in the working directory."""
import pandas as pd
import numpy as np
import yaml
import matplotlib.pyplot as plt


def create_calendar(year: int) -> pd.DataFrame:

    time_index = pd.date_range(start=f'{year}-01-01 00:00:00', end=f'{year}-12-31 23:59:00', freq='min')
    calendar = pd.DataFrame({
        'Year': time_index.year,
        'Month': time_index.month,
        'Day': time_index.day,
        'Hour': time_index.hour,
        'Minute': time_index.minute,
        'Day Type': time_index.weekday + 1
    })
    return calendar


def model_occupancy(reference_data, work_days, work_leave_time_mean_std, work_back_time_mean_std,
                    rest_leave_time_mean_std, rest_back_time_mean_std, work_prob):


    def transfer_number_to_time(number):

        hour = int(number)
        minute = int((number - hour) * 60)
        return hour, minute


    data_gb = reference_data.groupby(['Month', 'Day'])
    occupancy = np.array([])

    for name, group in data_gb:

        current_dow = group.iloc[0]['Day Type']
        prob = work_prob if current_dow in work_days else 0.0


        if np.random.random() < prob:

            leave_time = np.random.normal(work_leave_time_mean_std[0], work_leave_time_mean_std[1])
            back_time = np.random.normal(work_back_time_mean_std[0], work_back_time_mean_std[1])
        else:

            leave_time = np.random.normal(rest_leave_time_mean_std[0], rest_leave_time_mean_std[1])
            back_time = np.random.normal(rest_back_time_mean_std[0], rest_back_time_mean_std[1])


        leave_time = max(0, min(leave_time, 23.9))
        back_time = max(0, min(back_time, 23.9))


        leave_hour, leave_minute = transfer_number_to_time(leave_time)
        back_hour, back_minute = transfer_number_to_time(back_time)


        leave_index = (group['Hour'] == leave_hour) & (group['Minute'] == leave_minute)
        leave_index = list(leave_index).index(True)
        back_index = (group['Hour'] == back_hour) & (group['Minute'] == back_minute)
        back_index = list(back_index).index(True)

        occupancy_day = np.array([0] * 1440)
        occupancy_day[:leave_index] = 1
        occupancy_day[back_index:] = 1

        occupancy = np.append(occupancy, occupancy_day)


    occupancy_df = pd.DataFrame(occupancy, columns=['Occupancy'])

    result = pd.concat(
        [reference_data.reset_index(drop=True), occupancy_df.reset_index(drop=True)],
        axis=1
    )
    return result


def model_target_temperature(reference_data: pd.DataFrame, target_temp_config: dict):


    def round_to_nearest_half(number):

        return round(number * 2) / 2

    spring = [3, 4, 5]
    summer = [6, 7, 8, 9]
    autumn = [10, 11]
    winter = [12, 1, 2]


    data_gb = reference_data.groupby(['Month', 'Day'])
    target_temperature = np.array([])

    for name, group in data_gb:

        current_month = group.iloc[0]['Month']
        if current_month in spring:
            target_temp_mean_std = target_temp_config['spring']
        elif current_month in summer:
            target_temp_mean_std = target_temp_config['summer']
        elif current_month in autumn:
            target_temp_mean_std = target_temp_config['autumn']
        elif current_month in winter:
            target_temp_mean_std = target_temp_config['winter']
        else:
            raise ValueError("Invalid month value")

        target_temp = np.random.normal(target_temp_mean_std['mean'], target_temp_mean_std['std'])
        target_temp = round_to_nearest_half(target_temp)

        target_temperature_day = np.array([target_temp] * 1440)
        target_temperature = np.append(target_temperature, target_temperature_day)


    target_temperature_df = pd.DataFrame(target_temperature, columns=['Target Temperature'])

    result = pd.concat(
        [reference_data.reset_index(drop=True), target_temperature_df.reset_index(drop=True)],
        axis=1
    )
    return result


def model_laundry_demand(reference_data, dow_prob, valid_hour, allowed_waiting_time_mean_std):


    data_gb = reference_data.groupby(['Month', 'Day'])
    laundry_demand = np.array([])
    allowed_waiting_time = np.array([])

    for name, group in data_gb:

        current_dow = group.iloc[0]['Day Type']

        prob = dow_prob.get(current_dow, 0.0)
        if np.random.random() < prob:

            valid_times = group[
                (group['Occupancy'] == 1) & (group['Hour'] >= valid_hour[0]) & (group['Hour'] <= valid_hour[1])]
            if not valid_times.empty:

                selected = valid_times.sample(n=1)
                idx = selected.index[0]


                wait_time = np.random.normal(allowed_waiting_time_mean_std[0], allowed_waiting_time_mean_std[1])
                wait_time = max(0, int(round(wait_time)))

                end_of_day = group.index[-1]

                end_wait = min(idx + wait_time, end_of_day)


                laundry_demand = np.append(laundry_demand, [0] * (idx - len(laundry_demand)))
                allowed_waiting_time = np.append(allowed_waiting_time, [0] * (idx - len(allowed_waiting_time)))


                for i in range(idx, end_wait + 1):
                    elapsed = i - idx
                    remaining_wait = max(wait_time - elapsed, 0)
                    laundry_demand = np.append(laundry_demand, 1)
                    allowed_waiting_time = np.append(allowed_waiting_time, remaining_wait)

                remaining_time = end_of_day - end_wait
                laundry_demand = np.append(laundry_demand, [0] * remaining_time)
                allowed_waiting_time = np.append(allowed_waiting_time, [0] * remaining_time)
            else:

                laundry_demand = np.append(laundry_demand, [0] * len(group))
                allowed_waiting_time = np.append(allowed_waiting_time, [0] * len(group))
        else:

            laundry_demand = np.append(laundry_demand, [0] * len(group))
            allowed_waiting_time = np.append(allowed_waiting_time, [0] * len(group))

    laundry_demand_df = pd.DataFrame(laundry_demand, columns=['Laundry Demand'])
    allowed_waiting_time_df = pd.DataFrame(allowed_waiting_time, columns=['Laundry Allowed Waiting Time'])

    result = pd.concat(
        [reference_data.reset_index(drop=True), laundry_demand_df.reset_index(drop=True),
         allowed_waiting_time_df.reset_index(drop=True)],
        axis=1
    )
    return result


def plot_occupancy(occup, days_to_plot):

    fig, ax = plt.subplots(figsize=(12, 6))
    occup = occup[:24 * 60 * 14]

    for day in days_to_plot:
        day_data = occup[(occup['Day Type'] == day)]
        ax.plot(day_data['Hour'] * 60 + day_data['Minute'], day_data['Occupancy'], label=f'Day {day}')

    ax.set_xlabel('Time of Day (minutes since midnight)')
    ax.set_ylabel('Occupancy')
    ax.set_title('Occupancy Status Over Several Days')
    ax.legend()
    ax.grid(True)
    plt.xticks(range(0, 24 * 60, 60), [f'{h}:00' for h in range(24)])
    plt.show()


if __name__ == '__main__':
    np.random.seed(42)

    year = 2016
    config_file = '012'
    config = yaml.safe_load(open(f'demand_config_storage/{config_file}.yaml', 'r', encoding='utf-8'))
    oc = config['OCCUPANCY']
    tc = config['TARGET_TEMPERATURE']
    lc = config['LAUNDRY']

    calendar = create_calendar(year)
    occ = model_occupancy(calendar, work_days=oc['work_days'],
                          work_leave_time_mean_std=(oc['work_leave_time']['mean'], oc['work_leave_time']['std']),
                          work_back_time_mean_std=(oc['work_back_time']['mean'], oc['work_back_time']['std']),
                          rest_leave_time_mean_std=(oc['rest_leave_time']['mean'], oc['rest_leave_time']['std']),
                          rest_back_time_mean_std=(oc['rest_back_time']['mean'], oc['rest_back_time']['std']),
                          work_prob=oc['work_prob'])

    target_temp = model_target_temperature(occ, target_temp_config=tc)
    laundry = model_laundry_demand(target_temp, dow_prob=lc['dow_prob'],
                                   valid_hour=(lc['valid_hour']['start'], lc['valid_hour']['end']),
                                   allowed_waiting_time_mean_std=(lc['allowed_waiting_time']['mean'],
                                                                  lc['allowed_waiting_time']['std']))

    demand = laundry
    demand.to_csv(f'{config_file}_{year}.csv', index=False)


    days_to_plot = [1, 2, 3, 4, 5, 6, 7]
    plot_occupancy(demand, days_to_plot)

    plt.plot(demand['Target Temperature'][0: 1440 * 14])
    plt.show()
    plt.plot(demand['Laundry Demand'][0: 1440 * 14])
    plt.plot(demand['Laundry Allowed Waiting Time'][0: 1440 * 14])
    plt.show()
    print(demand['Laundry Demand'].value_counts())
