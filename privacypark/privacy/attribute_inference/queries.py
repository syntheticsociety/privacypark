from ... import utils

from itertools import combinations, product
import numpy


def generate_all(k, df, secret_attr=None, secret_val=None):
    if secret_attr is None:
        k += 1
    elif secret_attr in df:
        df = df.drop(secret_attr, axis=1)
    queries = []
    uniq_vals = {attr: df[attr].unique() for attr in df.columns}

    # Generate all combinations of attributes and values
    for attrs in combinations(df.columns, k - 1):
        for vals in product(*(uniq_vals[attr] for attr in attrs)):
            query = dict(zip(attrs, vals))
            if secret_attr is None:
                queries.append(query)
            elif secret_val is not None:
                query[secret_attr] = secret_val
                queries.append(query)
            else:
                # secret_val is None, generate both secret_attr = 0 and 1
                query[secret_attr] = 0
                queries.append(query)
                query = query.copy()
                query[secret_attr] = 1
                queries.append(query)
    return queries


def generate(k, count, df, secret_attr=None, secret_val=None):
    if count == -1:
        return generate_all(k, df, secret_attr, secret_val)
    if secret_attr is None:
        k += 1
    elif secret_attr in df:
        df = df.drop(secret_attr, axis=1)
    queries = []
    uniq_vals = {attr: df[attr].unique() for attr in df.columns}

    seen = set()
    while len(queries) < count:
        attrs = tuple(sorted(numpy.random.permutation(df.columns)[: k - 1]))
        vals = tuple(numpy.random.choice(uniq_vals[attr]) for attr in attrs)
        if secret_attr is None:
            if (attrs, vals) in seen:
                # Drop duplicates
                continue
            seen.add((attrs, vals))
            queries.append(dict(zip(attrs, vals)))
        else:
            secret = secret_val
            if secret is None:
                secret = numpy.random.randint(2)
            if (attrs, vals, secret) in seen:
                # Drop duplicates
                continue
            seen.add((attrs, vals, secret))
            query = dict(zip(attrs, vals))
            query[secret_attr] = secret
            queries.append(query)
    return queries


@utils.checkpoint
@utils.deterministic
def rep(k, count, df, output, secret_attr=None, secret_val=None):
    import pickle

    queries = generate(k, count, utils.load_df(df), secret_attr, secret_val)
    with open(output, "wb") as outfile:
        pickle.dump(queries, outfile)


def run(k, count, df, output, secret_attr=None, secret_val=None):
    rep(k, count, df, output, secret_attr, secret_val, _checkpoint=f"{output}.chk")
