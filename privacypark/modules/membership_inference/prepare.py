import numpy as np


def randomize_record(orig_df, sample_df, ref):
    # Flip coin to decide whether to include a record from the sample or from the remaining
    # records in the whole dataset
    include = np.random.rand() > .5
    candidates = sample_df.index if include else orig_df.index.difference(sample_df.index)

    # Randomly select a canary user from all candidates excluding the separate reference (validation) set
    user = np.random.choice(candidates.difference(ref.index))

    # Reset indexes to ensure no leakage between datasets
    return (
        sample_df.reset_index(drop=True),  # sample dataset
        ref.reset_index(drop=True),  # reference validation dataset (excluding sample and canary user)
        orig_df.loc[[user]],  # user row which may or may not be in the sample dataset…
        include,  # … and ground truth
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

