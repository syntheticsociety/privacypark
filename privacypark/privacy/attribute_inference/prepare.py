import numpy


def randomize_secret_bit(df, secret_attr, inplace=False):
    quasi_id = df.columns.drop(secret_attr)
    unambiguous = df.drop_duplicates(subset=quasi_id, keep=False)
    if len(unambiguous):
        new_df = df
        if not inplace:
            new_df = df.copy(deep=True)
        user = unambiguous.sample(1).index
        new_df.loc[user, secret_attr] = numpy.random.randint(2)
        return df, list(user)[0]
    # Failure: no user has unique quasi-id
    return None


def prepare(orig_df, secret_attr, count):
    while True:
        sample = orig_df
        if count != -1:
            sample = sample.sample(count, ignore_index=True)
        return randomize_secret_bit(sample, secret_attr, inplace=True)


def rep(orig_df, secret_attr, count, output_df, output_user):
    if isinstance(orig_df, str):
        import pandas
        orig_df = pandas.read_csv(orig_df)
    df, user = prepare(orig_df, secret_attr, count)
    df.to_csv(output_df, index=False)
    with open(output_user, "w", encoding="utf-8") as userfile:
        userfile.write(str(user))


def run(orig_df, secret_attr, count, output_dir, reps, executor, desc=None):
    import concurrent.futures
    import os
    import tqdm
    with tqdm.tqdm(total=reps, desc=(desc or "Prepare")) as pbar:
        futures = []
        for i in range(reps):
            output_dir_rep = f"{output_dir}/{i}"
            os.makedirs(output_dir_rep, exist_ok=True)
            futures.append(executor.submit(
                rep, orig_df, secret_attr, count,
                f"{output_dir_rep}/orig_df.csv",
                f"{output_dir_rep}/user.txt"))
        for i in concurrent.futures.as_completed(futures):
            exc = i.exception()
            if exc is not None:
                print(f"Error: {exc}")
            pbar.update(1)
