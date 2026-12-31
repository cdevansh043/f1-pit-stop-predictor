from pathlib import Path
import pandas as pd

GROUP = ['Year', 'RaceName', 'Driver']

FEATURE_COLUMNS = [
    'lap_time_seconds', 'rolling_avg_lap_time', 'lap_time_delta', 'TyreLife',
    'tyre_age_squared', 'compound_encoded', 'LapNumber', 'laps_since_last_pit',
    'stint_number', 'position_norm', 'position_change', 'is_front_runner',
]


def build_features(raw_df):
    """Build next-lap label and past-only features from raw lap data.

    pit_next_lap is the is_pit_lap flag of lap N+1, computed on the full
    per-driver sequence before any row is dropped. A row is kept only when the
    next row is lap N+1. Every feature of row N uses laps up to N.
    """
    df = raw_df.sort_values(by=['Year', 'RaceName', 'Driver', 'LapNumber'], ascending=True)
    df = df.reset_index(drop=True)

    # Next-lap label, before any dropna
    g = df.groupby(GROUP)
    df['pit_next_lap'] = g['is_pit_lap'].shift(-1)
    df['_next_lap_number'] = g['LapNumber'].shift(-1)

    # dropping useless rows
    df = df.dropna(subset=['LapTime', 'TyreLife', 'Compound', 'Position'])
    df = df.reset_index(drop=True)

    # creating lap_time_seconds column
    df['lap_time_seconds'] = pd.to_timedelta(df['LapTime']).dt.total_seconds()

    # rolling average lap time (tyre degradation proxy), includes current lap only and past
    df['rolling_avg_lap_time'] = (
        df.groupby(GROUP)['lap_time_seconds']
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=[0, 1, 2], drop=True)
    )

    # Lap time delta (pace drop signal)
    df['lap_time_delta'] = df['lap_time_seconds'] - df['rolling_avg_lap_time']

    # Tyre age squared
    df['tyre_age_squared'] = df['TyreLife'] ** 2

    # Compound encoding
    compound_map = {
        'SOFT': 0,
        'MEDIUM': 1,
        'HARD': 2,
        'INTERMEDIATE': 3,
        'WET': 4
    }
    df['compound_encoded'] = df['Compound'].map(compound_map)

    # stint_number
    df['stint_number'] = df.groupby(GROUP)['is_pit_lap'].shift(fill_value=0)
    df['stint_number'] = df.groupby(GROUP)['stint_number'].cumsum() + 1

    # laps_since_last_pit
    df['laps_since_last_pit'] = (
        df.groupby(GROUP + ['stint_number']).cumcount() + 1
    )

    # Position features
    df['position_norm'] = df['Position'] / 20.0
    df['position_change'] = df.groupby(GROUP)['Position'].diff().fillna(0)
    df['is_front_runner'] = (df['Position'] <= 5).astype(int)

    # Keep a row only when the next lap in the raw data is lap N+1
    keep = df['_next_lap_number'] == df['LapNumber'] + 1
    df = df[keep].reset_index(drop=True)
    df['pit_next_lap'] = df['pit_next_lap'].astype(int)

    out_cols = ['Year', 'RaceName', 'Driver', 'LapNumber', 'Compound'] + \
        [c for c in FEATURE_COLUMNS if c != 'LapNumber'] + ['pit_next_lap']
    return df[out_cols]


def main():
    main_dir = Path(__file__).resolve().parent
    data_file = main_dir / "f1_pit_stop_data.csv"

    if not data_file.exists():
        collect_data(main_dir)
    else:
        df = pd.read_csv(data_file)
        df = build_features(df)
        df.to_csv('f1_features.csv', index=False)
        print("Feature engineering complete. Saved to 'f1_features.csv'.")


def collect_data(main_dir):
    import fastf1
    FASTF1_CACHE = main_dir / 'cache'
    FASTF1_CACHE.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(FASTF1_CACHE)


    races_to_collect = [
        # 2023 Season
        (2023, 'Bahrain'), (2023, 'Saudi Arabia'), (2023, 'Australia'), (2023, 'Azerbaijan'), 
        (2023, 'Miami'), (2023, 'Monaco'), (2023, 'Spain'), (2023, 'Canada'), 
        (2023, 'Austria'), (2023, 'Great Britain'), (2023, 'Hungary'), (2023, 'Belgium'), 
        (2023, 'Netherlands'), (2023, 'Italy'), (2023, 'Singapore'), (2023, 'Japan'), 
        (2023, 'Qatar'), (2023, 'United States'), (2023, 'Mexico'), (2023, 'Brazil'), 
        (2023, 'Las Vegas'), (2023, 'Abu Dhabi'),
        
        # 2024 Season
        (2024, 'Bahrain'), (2024, 'Saudi Arabia'), (2024, 'Australia'), (2024, 'Japan'), 
        (2024, 'China'), (2024, 'Miami'), (2024, 'Emilia Romagna'), (2024, 'Monaco'), 
        (2024, 'Canada'), (2024, 'Spain'), (2024, 'Austria'), (2024, 'Great Britain'), 
        (2024, 'Hungary'), (2024, 'Belgium'), (2024, 'Netherlands'), (2024, 'Italy'), 
        (2024, 'Azerbaijan'), (2024, 'Singapore'), (2024, 'United States'), (2024, 'Mexico'), 
        (2024, 'Brazil'), (2024, 'Las Vegas'), (2024, 'Qatar'), (2024, 'Abu Dhabi')
    ]

    all_races_data = []
    cols = ['Driver', 'LapNumber', 'LapTime', 'Compound', 'TyreLife', 'PitInTime', 'PitOutTime', 'Position', 'Team']

    print("Starting data collection...")

    for year, race_name in races_to_collect:
        try:
            print(f"Loading {year} {race_name}...")
            
            # Load session
            session = fastf1.get_session(year, race_name, 'R')
            session.load(laps=True, telemetry=False, weather=False)
            
            # Extract and create target variable
            df = session.laps[cols].copy()
            df['is_pit_lap'] = df['PitInTime'].notna().astype(int)
            
            # Add metadata
            df['Year'] = year
            df['RaceName'] = race_name

            # Dropping PitInTime & PitOutTime
            df = df.drop(columns=['PitInTime', 'PitOutTime'])
            # Accumulate
            all_races_data.append(df)
            
        except Exception as e:
            print(f"Skipping {year} {race_name} due to error: {e}")
            continue

    # Concatenate and Save
    if all_races_data:
        final_df = pd.concat(all_races_data, ignore_index=True)
        
        # Save as CSV
        final_df.to_csv('f1_pit_stop_data.csv', index=False)
        print(f"\nSuccess! Saved {len(final_df)} laps to 'f1_pit_stop_data.csv'")
    else:
        print("No data was collected.")


if __name__ == '__main__':
    main()
