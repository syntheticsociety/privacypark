import numpy as np
import pandas as pd

from privacypark import utils


def attack(orig_df, synth_df, secret_attr, user_id):
    user = orig_df.iloc[[user_id]]

    rows = pd.concat([user, user], ignore_index=True).copy(deep=True)
    rows.loc[0, secret_attr] = 0
    rows.loc[1, secret_attr] = 1
    user_record_0 = rows.iloc[[0]][synth_df.columns].to_numpy()
    user_record_1 = rows.iloc[[1]][synth_df.columns].to_numpy()

    synth_records = synth_df.to_numpy()
    dist_0 = np.square(synth_records - user_record_0).sum(axis=1).min()
    dist_1 = np.square(synth_records - user_record_1).sum(axis=1).min()
    if dist_0 or dist_1:
        score = dist_0 / (dist_0 + dist_1)
        return int(score >= 0.5), score

    # Special case: dist_0 = dist_1 = 0
    # Both user_record_0 and user_record_1 occurs verbatim in synth_df
    # Compare the number of occurences
    count_0 = np.all(synth_records == user_record_0, axis=1).sum()
    count_1 = np.all(synth_records == user_record_1, axis=1).sum()
    score = count_0 / (count_0 + count_1)
    return int(score >= 0.5), score
