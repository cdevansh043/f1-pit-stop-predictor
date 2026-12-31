import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

FEATURES = [
    'lap_time_seconds', 'rolling_avg_lap_time', 'lap_time_delta',
    'TyreLife', 'tyre_age_squared', 'compound_encoded',
    'LapNumber', 'laps_since_last_pit', 'stint_number',
    'position_norm', 'position_change', 'is_front_runner',
]
TARGET = 'pit_next_lap'
META_COLUMNS = ['Year', 'RaceName', 'Driver', 'LapNumber', 'TyreLife', 'Compound']
TRAIN_YEAR = 2023
TEST_YEAR = 2024


def split_by_year(df):
    """Return (train, test): all 2023 rows and all 2024 rows.

    Raises ValueError naming the missing year if either subset is empty.
    """
    train = df[df['Year'] == TRAIN_YEAR]
    test = df[df['Year'] == TEST_YEAR]
    if train.empty:
        raise ValueError(f"No rows found for training year {TRAIN_YEAR}")
    if test.empty:
        raise ValueError(f"No rows found for test year {TEST_YEAR}")
    return train, test


def fit_and_resample(X_train, y_train, X_test):
    """Fit scaler and SMOTE on training rows only.

    Returns (scaler, X_train_bal, y_train_bal, X_test_scaled). The test rows
    are only transformed with the scaler fitted on the training rows.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)
    return scaler, X_train_bal, y_train_bal, X_test_scaled


def run(input_path='f1_features.csv'):
    df = pd.read_csv(input_path)
    df = df.dropna(subset=FEATURES + [TARGET])

    train, test = split_by_year(df)
    n_train, n_test = len(train), len(test)

    scaler, X_train_bal, y_train_bal, X_test_scaled = fit_and_resample(
        train[FEATURES], train[TARGET], test[FEATURES]
    )
    y_test = test[TARGET]

    test_meta = test[META_COLUMNS].reset_index(drop=True)
    train_tyre_life = train['TyreLife'].reset_index(drop=True)
    y_train = train[TARGET].reset_index(drop=True)

    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump({
        'X_train_bal': X_train_bal,
        'X_test_scaled': X_test_scaled,
        'y_train_bal': y_train_bal,
        'y_test': y_test.reset_index(drop=True),
        'FEATURES': FEATURES,
        'test_meta': test_meta,
        'train_tyre_life': train_tyre_life,
        'y_train': y_train,
        'n_train': n_train,
        'n_test': n_test,
    }, 'processed_data.pkl')

    print(f"n_train (2023, before SMOTE): {n_train}")
    print(f"n_test (2024): {n_test}")
    print(f"Training samples after SMOTE: {len(X_train_bal)}")
    print(f"Class balance after SMOTE: {pd.Series(y_train_bal).value_counts().to_dict()}")


if __name__ == '__main__':
    run()
