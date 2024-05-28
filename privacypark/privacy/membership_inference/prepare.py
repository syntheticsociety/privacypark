from ... import utils

import numpy


def randomize_record(orig_df, sample, ref):
    include = numpy.random.randint(2)
    if include:
        candidates = sample.index
    else:
        candidates = orig_df.index.difference(sample.index)

    user = numpy.random.choice(candidates.difference(ref.index))
    return (
        sample.reset_index(drop=True),
        ref.reset_index(drop=True),
        orig_df.loc[[user]],
        include,
    )


def prepare(orig_df, count, ref_count, disjoint_ref=False):
    if disjoint_ref:
        samples = orig_df.sample(count + ref_count)
        sample = samples.head(count)
        ref = samples.tail(ref_count)
    else:
        sample = orig_df.sample(count)
        ref = orig_df.sample(ref_count)

    return randomize_record(orig_df, sample, ref)


@utils.checkpoint
@utils.deterministic
def rep(
    orig_df,
    count,
    ref_count,
    output_df,
    output_ref,
    output_user,
    output_ans,
    disjoint_ref=False,
):
    df, ref, user, ans = prepare(utils.load_df(orig_df), count, ref_count, disjoint_ref)
    df.to_csv(output_df, index=False)
    ref.to_csv(output_ref, index=False)
    user.to_csv(output_user, index=False)
    utils.save_int(output_ans, ans)


def run(
    orig_df, count, ref_count, output_dir, reps, executor, desc=None, disjoint_ref=False
):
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
                    count,
                    ref_count,
                    f"{output_dir_rep}/orig_df.csv",
                    f"{output_dir_rep}/ref_df.csv",
                    f"{output_dir_rep}/user.csv",
                    f"{output_dir_rep}/answer.txt",
                    disjoint_ref,
                    _random_seed_offset=i,
                    _checkpoint=f"{output_dir_rep}/prepare.chk",
                )
            )
        utils.display_progress_bar(pbar, futures, __name__)
