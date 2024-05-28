from .... import utils
import pandas


def get_adversary(adversary):
    if adversary == "recon":
        from .recon import attack
    elif adversary == "infer":
        from .infer import attack
    elif adversary == "dcr":
        from .dcr import attack
    else:
        raise KeyError(f"Adversary not found: {adversary}")
    return attack


def attack(adversary, orig_df, synth_df, secret_attr, user, params=None):
    attack = get_adversary(adversary)
    return attack(orig_df, synth_df, secret_attr, user, **(params or {}))


@utils.checkpoint
@utils.deterministic
def rep(adversary, orig_df, synth_df, secret_attr, user, output, params=None):
    bit, score = attack(
        adversary,
        utils.load_df(orig_df),
        utils.load_df(synth_df),
        secret_attr,
        utils.load_df(user),
        params,
    )
    pandas.DataFrame({"bit": [bit], "score": [score]}).to_csv(output, index=False)


def run(
    adversary,
    orig_df,
    synth_df,
    secret_attr,
    user,
    output,
    reps,
    executor,
    desc=None,
    params=None,
):
    import os
    import tqdm

    with tqdm.tqdm(total=reps, desc=(desc or "Attack")) as pbar:
        futures = []
        for i in range(reps):
            output_rep = utils.format_rep(output, i)
            os.makedirs(os.path.dirname(output_rep), exist_ok=True)
            futures.append(
                executor.submit(
                    rep,
                    adversary,
                    utils.format_rep(orig_df, i),
                    utils.format_rep(synth_df, i),
                    secret_attr,
                    utils.format_rep(user, i),
                    output_rep,
                    params,
                    _random_seed_offset=i,
                    _checkpoint=f"{output_rep}.chk",
                )
            )
        utils.display_progress_bar(pbar, futures, __name__)
