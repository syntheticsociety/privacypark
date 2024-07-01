import numpy as np
import pandas as pd


def randomize_secret_bit(df: pd.DataFrame, secret_attr: str, inplace=False):
    quasi_id = df.columns.drop(secret_attr)
    unambiguous = df.drop_duplicates(subset=quasi_id, keep=False)
    if len(unambiguous):
        new_df = df.copy(deep=True) if inplace else df
        user = np.random.choice(unambiguous.index)
        secret = np.random.randint(2)
        new_df.loc[user, secret_attr] = secret
        return new_df, user, secret
    raise KeyError("No user has unique quasi-id")

