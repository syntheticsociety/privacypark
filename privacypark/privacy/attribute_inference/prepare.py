from ... import utils

import numpy


def randomize_secret_bit(df, secret_attr, inplace=False):
    quasi_id = df.columns.drop(secret_attr)
    unambiguous = df.drop_duplicates(subset=quasi_id, keep=False)
    if len(unambiguous):
        new_df = df.copy(deep=True) if inplace else df
        user = numpy.random.choice(unambiguous.index)
        secret = numpy.random.randint(2)
        new_df.loc[user, secret_attr] = secret
        return new_df, new_df.loc[[user]], secret
    raise KeyError("No user has unique quasi-id")


def prepare(orig_df, secret_attr, count=-1):
    sample = orig_df
    if count != -1:
        sample = orig_df.sample(count, ignore_index=True)

    return randomize_secret_bit(sample, secret_attr, inplace=True)


@utils.checkpoint
@utils.deterministic
def rep(orig_df, secret_attr, count, output_df, output_user, output_ans):
    df, user, ans = prepare(utils.load_df(orig_df), secret_attr, count)
    df.to_csv(output_df, index=False)
    user.to_csv(output_user, index=False)
    utils.save_int(output_ans, ans)


def run(orig_df, secret_attr, count, output_dir, reps, executor, desc=None):
    import os
    import tqdm

    with tqdm.tqdm(total=reps, desc=(desc or "Prepare")) as pbar:
        futures = []
        for i in range(reps):
            output_dir_rep = f"{output_dir}/{i}"
            os.makedirs(output_dir_rep, exist_ok=True)
            futures.append(
                executor.submit(
                    rep,
                    orig_df,
                    secret_attr,
                    count,
                    f"{output_dir_rep}/orig_df.csv",
                    f"{output_dir_rep}/user.csv",
                    f"{output_dir_rep}/answer.txt",
                    _random_seed_offset=i,
                    _checkpoint=f"{output_dir_rep}/prepare.chk",
                )
            )
        utils.display_progress_bar(pbar, futures, __name__)
