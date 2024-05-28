from .base import Provider
from .. import utils


def generate(
    model, count, orig_df, model_params=None, fit_params=None, gen_params=None
):
    model = Provider.get_model(model, **(model_params or {}))
    model.fit(orig_df, **(fit_params or {}))
    synth_df = model.generate(count, **(gen_params or {}))
    return synth_df


@utils.checkpoint
@utils.deterministic
def rep(
    model, count, orig_df, output, model_params=None, fit_params=None, gen_params=None
):
    synth_df = generate(
        model, count, utils.load_df(orig_df), model_params, fit_params, gen_params
    )
    synth_df.to_csv(output, index=False)


def run(
    model,
    count,
    orig_df,
    output,
    reps,
    executor,
    desc=None,
    model_params=None,
    fit_params=None,
    gen_params=None,
):
    import concurrent.futures
    import os
    import tqdm

    with tqdm.tqdm(total=reps, desc=(desc or "Generate")) as pbar:
        futures = []
        for i in range(reps):
            output_rep = output.format(rep=i)
            os.makedirs(os.path.dirname(output_rep), exist_ok=True)
            futures.append(
                executor.submit(
                    rep,
                    model,
                    count,
                    utils.format_rep(orig_df, i),
                    output_rep,
                    model_params,
                    fit_params,
                    gen_params,
                    _random_seed_offset=i,
                    _checkpoint=f"{output_rep}.chk",
                )
            )
        utils.display_progress_bar(pbar, futures, __name__)
