import numpy as np

MIN_SAMPLES = 500
VAL_RATIO = 0.2

def get_validation_data(train_data, validation_data):
        
    if (validation_data):
        valid_data = validate_pair(data=validation_data)
        return train_data, valid_data

    X_train, Y_train = train_data
    n = len(X_train)
    if n < MIN_SAMPLES:
        return train_data, None

    split_idx = int(n * (1.0 - VAL_RATIO))
    return (X_train[:split_idx], Y_train[:split_idx]), (X_train[split_idx:], Y_train[split_idx:])

def validate_pair(data):
        
    if not isinstance(data, (tuple, list)) or len(data) != 2:
        raise ValueError(
            f"Data must be a tuple : {type(data).__name__}"
        )

    X, y = data
    if X is None or y is None:
        raise ValueError(f"X or Y provided is None")

    X_arr = np.atleast_2d(np.asarray(X, dtype=float))
    y_arr = np.asarray(y, dtype=float).reshape(-1, 1)

    if len(X_arr) == 0 or len(X_arr) != len(y_arr):
        raise ValueError(
            f"Issue : len(X)={len(X_arr)} vs len(y)={len(y_arr)}."
        )

    pair = (X_arr, y_arr)
    return pair