"""Age and sex encoding shared by DEMO training and WFDB inference."""

import math

import numpy as np

SEX_FLAGS = {'true': 1, 'false': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0}


def observed_age(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return min(value, 89.0) if math.isfinite(value) and value >= 0 else None


def header_values(header):
    """Return WFDB age and male/female indicator, leaving absent fields missing."""
    from helper_code import get_age, get_sex

    sex = str(get_sex(header)).strip().casefold()
    return observed_age(get_age(header)), {'male': True, 'female': False}.get(sex)


def vector(age, is_male, age_median_capped):
    age = observed_age(age)
    sex = SEX_FLAGS.get(str(is_male).strip().lower())
    return np.asarray([
        (age if age is not None else age_median_capped) / 100.0,
        sex if sex is not None else 0.5,
        age is None,
        sex is None,
    ], dtype=np.float32)


def training_vectors(rows, *, qa_only=False):
    if not all('age' in row and 'is_male' in row for row in rows):
        raise ValueError('DEMO requires age and is_male columns in the training manifest')
    ages = [observed_age(row['age']) for row in rows]
    observed = [age for age in ages if age is not None]
    if not observed and not qa_only:
        raise ValueError('DEMO requires observed training ages for median imputation')
    median = float(np.median(observed)) if observed else 0.0
    features = np.stack([vector(row['age'], row['is_male'], median) for row in rows])
    return features, {
        'version': 'demographics_capped89_trainmedian_v1',
        'age_median_capped': median,
        'age_observed': len(observed),
        'age_missing': len(rows) - len(observed),
        'sex_observed': int(np.count_nonzero(features[:, 3] == 0)),
        'sex_missing': int(np.count_nonzero(features[:, 3] == 1)),
        'training_only': True,
    }
