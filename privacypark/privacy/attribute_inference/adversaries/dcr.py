import numpy
import pandas


def attack_user(synth_df, secret_attr, user_record):
    user_record_0 = user_record.copy(deep=True)
    user_record_0[secret_attr] = 0
    user_0 = user_record_0.to_numpy()

    user_record_1 = user_record.copy(deep=True)
    user_record_1[secret_attr] = 1
    user_1 = user_record_1.to_numpy()

    synth = synth_df.to_numpy()
    dist_0 = numpy.square(user_0 - synth).sum(axis=1).min()
    dist_1 = numpy.square(user_1 - synth).sum(axis=1).min()

    if dist_0 or dist_1:
        score = dist_0 / (dist_0 + dist_1)
        return (score >= 0.5), score

    # Special case: dist_0 = dist_1 = 0
    # Both user_record_0 and user_record_1 occurs verbatim in synth_df
    # Compare the number of occurences
    count_0 = len(pandas.merge(user_record_0, synth_df, how="inner"))
    count_1 = len(pandas.merge(user_record_1, synth_df, how="inner"))
    score = count_0 / (count_0 + count_1)
    return (score >= 0.5), score


def attack(synth_df, orig_df, secret_attr, user=None):
    bits = numpy.zeros(len(orig_df))
    scores = numpy.zeros(len(orig_df))

    if isinstance(user, str):
        with open(user, "r") as userfile:
            user = int(userfile.read())

    if user is None:
        # Attack every user one by one
        for u in len(orig_df):
            record = orig_df.iloc[[u]]
            bits[u], scores[u] = attack_user(synth_df, secret_attr, record)
    else:
        record = orig_df.iloc[[user]]
        bits[user], scores[user] = attack_user(synth_df, secret_attr, record)

    return bits, scores
