"""Patient-level partitions and preprocessing fitted on training data only."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .config import (
    CHILD, DATASET, MUNICIPALITY, PATIENT_ID, PATIENT_TYPE, PREDICTORS, QUALITY,
)

# Recordings accepted in the training data by each quality filter. "NONE" marks
# patients without annotated recordings.
QUALITY_FILTERS = {
    "all": ("CLEAN", "NONE", "DOUBTS", "TRASH"),
    "no_trash": ("CLEAN", "NONE", "DOUBTS"),
    "no_doubts": ("CLEAN", "NONE"),
}


@dataclass
class Partition:
    """Training and test data for one split, before and after preprocessing."""

    features: list
    X_raw: pd.DataFrame
    y_train: np.ndarray
    groups: np.ndarray
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_test: np.ndarray
    test_ids: list


def _one_row_per_patient(records, quality_filter):
    accepted = records[QUALITY].isin(QUALITY_FILTERS[quality_filter])
    return records[accepted].drop_duplicates(PATIENT_ID).reset_index(drop=True)


def load_partition(experiment, partition):
    """Split patients 80/20.

    The test patients are always drawn from the sample without TRASH
    recordings, so that the quality filter only changes the training data.
    """
    records = pd.read_parquet(DATASET)
    if not experiment.include_pregnant:
        records = records[records[PATIENT_TYPE] == CHILD]
    records = records[records[experiment.target].notna()]

    sample = _one_row_per_patient(records, "no_trash")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=partition)
    _, test_rows = next(splitter.split(sample, groups=sample[PATIENT_ID]))
    test = sample.iloc[test_rows].reset_index(drop=True)

    train = _one_row_per_patient(records, experiment.training_quality)
    train = train[~train[PATIENT_ID].isin(test[PATIENT_ID])].reset_index(drop=True)

    excluded = set(experiment.excluded)
    if not experiment.include_pregnant:
        excluded.add(PATIENT_TYPE)  # constant when only children are included
    features = [name for name in PREDICTORS if name not in excluded]

    X_train, X_test = preprocess(train[features], test[features])
    return Partition(
        features=features,
        X_raw=train[features],
        y_train=train[experiment.target].astype(int).to_numpy(),
        groups=train[PATIENT_ID].to_numpy(),
        X_train=X_train,
        X_test=X_test,
        y_test=test[experiment.target].astype(int).to_numpy(),
        test_ids=test[PATIENT_ID].astype(int).tolist(),
    )


def preprocess(train, other):
    """Encode, impute and standardise, using statistics from `train` only."""
    train, other = train.copy(), other.copy()

    if MUNICIPALITY in train:
        codes = {name: i for i, name in enumerate(sorted(train[MUNICIPALITY].unique()))}
        for frame in (train, other):
            frame[MUNICIPALITY] = frame[MUNICIPALITY].map(codes).fillna(-1)

    train, other = train.astype(float), other.astype(float)
    medians = train.median()
    train, other = train.fillna(medians), other.fillna(medians)

    scaler = StandardScaler().fit(train)
    return tuple(
        pd.DataFrame(scaler.transform(frame), columns=frame.columns)
        for frame in (train, other)
    )


def internal_folds(X_raw, y, groups, n_folds):
    """Patient-level folds of the training data, each preprocessed separately."""
    splitter = StratifiedGroupKFold(n_folds, shuffle=True, random_state=42)
    folds = []
    for fit_rows, val_rows in splitter.split(X_raw, y, groups):
        X_fit, X_val = preprocess(X_raw.iloc[fit_rows], X_raw.iloc[val_rows])
        folds.append((X_fit, y[fit_rows], X_val, y[val_rows]))
    return folds
