from aim import AIM
import pandas as pd
import numpy as np
import itertools

from mbi import Dataset, Domain


df = pd.DataFrame({
    "A": np.random.randint(0, 3, size=100),
    "B": np.random.randint(0, 3, size=100),
    "C": np.random.randint(0, 3, size=100)
})
df["D"] = df["A"] + df["B"] + df["C"]


def fit_and_generate(df: pd.DataFrame, kways: int = 3, synth_size: int | None = None):
    # generate domain using the data:
    domain = Domain.fromdict({col: len(df[col].unique()) for col in df.columns})
    data = Dataset(df, domain=domain)

    # generate workload:
    workload = list(itertools.combinations(data.domain, kways))
    workload = [(cl, 1.0) for cl in workload]

    # run AIM:
    aim = AIM(10., 1e-9)
    model, synth = aim.run(data, workload, num_synth_rows=synth_size)
    return synth.df


synth_df = fit_and_generate(df, kways=3, synth_size=1000)
synth_df.to_csv("test.csv", index=False)
