from .base import Provider


def generate(
        model, count, orig_df,
        model_params=None, fit_params=None, gen_params=None):
    model = Provider.get_model(model, **(model_params or {}))
    model.fit(orig_df, **(fit_params or {}))
    synth_df = model.generate(count, **(gen_params or {}))
    return synth_df


def rep(
        model, count, orig_df, output,
        model_params=None, fit_params=None, gen_params=None):
    if isinstance(orig_df, str):
        import pandas
        orig_df = pandas.read_csv(orig_df)
    synth_df = generate(
        model, count, orig_df,
        model_params, fit_params, gen_params)
    synth_df.to_csv(output, index=False)


def run(
        model, count, orig_df, output, reps, executor, desc=None,
        model_params=None, fit_params=None, gen_params=None):
    import concurrent.futures
    import os
    import tqdm
    with tqdm.tqdm(total=reps, desc=(desc or "Generate")) as pbar:
        futures = []
        for i in range(reps):
            output_rep = output.format(rep=i)
            os.makedirs(os.path.dirname(output_rep), exist_ok=True)
            orig_df_rep = orig_df
            if isinstance(orig_df, str):
                orig_df_rep = orig_df.format(rep=i)
            futures.append(executor.submit(
                rep, model, count, orig_df_rep, output_rep,
                model_params, fit_params, gen_params))
        for i in concurrent.futures.as_completed(futures):
            exc = i.exception()
            if exc is not None:
                print(f"Error: {exc}")
            pbar.update(1)
