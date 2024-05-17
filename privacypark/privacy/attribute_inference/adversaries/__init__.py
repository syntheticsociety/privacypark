import numpy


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


def attack(adversary, orig_df, synth_df, secret_attr, params=None):
    attack = get_adversary(adversary)
    return attack(orig_df, synth_df, secret_attr, **(params or {}))


def rep(adversary, orig_df, synth_df, secret_attr, output_base, params=None):
    if isinstance(orig_df, str):
        import pandas
        orig_df = pandas.read_csv(orig_df)
    if isinstance(synth_df, str):
        import pandas
        synth_df = pandas.read_csv(synth_df)
    bits, scores = attack(adversary, orig_df, synth_df, secret_attr, params)
    numpy.save(f"{output_base}_bits.npy", bits)
    numpy.save(f"{output_base}_scores.npy", scores)


def run(
        adversary, orig_df, synth_df, secret_attr, output_base,
        reps, executor, desc=None, params=None):
    import concurrent.futures
    import os
    import tqdm
    with tqdm.tqdm(total=reps, desc=(desc or "Attack")) as pbar:
        futures = []
        for i in range(reps):
            output_base_rep = output_base.format(rep=i)
            os.makedirs(os.path.dirname(output_base_rep), exist_ok=True)

            orig_df_rep = orig_df
            if isinstance(orig_df, str):
                orig_df_rep = orig_df.format(rep=i)

            synth_df_rep = synth_df
            if isinstance(synth_df, str):
                synth_df_rep = synth_df.format(rep=i)

            params_rep = params and {
                key: val.format(rep=i) if isinstance(val, str) else val
                for (key, val) in params.items()}

            futures.append(executor.submit(
                rep, adversary, orig_df_rep, synth_df_rep,
                secret_attr, output_base_rep, params_rep))

        for i in concurrent.futures.as_completed(futures):
            exc = i.exception()
            if exc is not None:
                print(f"Error: {exc}")
            pbar.update(1)
