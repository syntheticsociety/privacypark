"""
Utility function to solve L1 minimization problem using Gurobi solver
"""

import numpy
import gurobipy
from gurobipy import GRB


def l1_solve(A, noisy_result, nprocs=1):
    """
    Solve linear program that minimizes L1 norm of error
    i.e. min_c ||A @ c - noisy_result||_1 s.t. 0 <= c <= 1
    by solving the dual linear program
    TODO: insert citation for conversion to dual LP

    Parameters
    ----------
    A: numpy.ndarray
        q x n query matrix
    noisy_result: numpy.ndarray
        q length vector of (noisy) results to queries
    procs: int
        number of processors to use

    Returns
    -------
    est_secret_bits: numpy.ndarray
        n length {0, 1} vector of estimated
    sol: numpy.ndarray
        n length [0, 1] vector of "scores"
    success: bool
        whether Gurobi successfully solved the LP
    """
    m, n = A.shape

    # prepare linear program
    with gurobipy.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.setParam("Threads", nprocs)
        env.start()
        with gurobipy.Model(env=env) as model:
            # create vars
            x = model.addMVar(shape=n, vtype=GRB.CONTINUOUS, lb=0, ub=1, name="x")
            e1 = model.addMVar(
                shape=m, vtype=GRB.CONTINUOUS, lb=0, ub=GRB.INFINITY, name="e1"
            )
            e2 = model.addMVar(
                shape=m, vtype=GRB.CONTINUOUS, lb=-GRB.INFINITY, ub=0, name="e2"
            )

            c1 = numpy.ones(m)
            c2 = numpy.ones(m)
            model.setObjective(c1 @ e1 - c2 @ e2, GRB.MINIMIZE)

            A_x = A.copy()
            model.addConstr(A_x @ x - e1 - e2 == noisy_result)

            # solve linear program
            model.optimize()
            if model.status == 2:
                # success
                sol = numpy.array(model.X)[:n]
            else:
                # failure, solution is random
                sol = numpy.random.randint(0, 2, size=n)
            est_secret_bits = numpy.where(sol >= 0.5, 1, 0)

            return est_secret_bits, sol


def queries_to_subset(queries, df, secret_attr=None):
    """
    Convert a list of q queries to a q-by-n subset matrix.
    The entry m_ij is 1 iff the jth user is selected by ith query.

    If secret_attr is not None, it is excluded from the query.
    """
    subset = numpy.ones(shape=(len(queries), len(df)), dtype=int)
    for i, query in enumerate(queries):
        for attr, val in query.items():
            if attr != secret_attr:
                subset[i] &= (df[attr] == val).to_numpy()
    return subset


def attack(
    orig_df, synth_df, secret_attr, user, queries, query_count=-1, nprocs=1, cond=False
):
    if secret_attr in orig_df:
        orig_df = orig_df.drop(secret_attr, axis=1)

    if isinstance(queries, str):
        import pickle

        with open(queries, "rb") as queryfile:
            queries = pickle.load(queryfile)

    # Only use queries where secret_attr = 1
    queries = [q for q in queries if q.get(secret_attr) == 1]

    # Clip queries to query_count if not -1
    if query_count != -1:
        queries = queries[:query_count]

    subset = queries_to_subset(queries, orig_df, secret_attr)
    synth_result = queries_to_subset(queries, synth_df).sum(axis=1)
    scale = len(orig_df.columns) / len(synth_df.columns)
    if cond:
        # Scale the result by the number of users in the orig vs synth dataset
        # that matches the query except possibly at secret_attr.
        # We are thus using Pr(secret_attr | other attrs in the query) instead
        # of Pr(secret_attr, other attrs in the query)
        users = queries_to_subset(queries, synth_df, secret_attr).sum(axis=1)
        orig_users = subset.sum(axis=1)
        scale = numpy.where(users > 0, orig_users / users, scale)

    bits, scores = l1_solve(subset, synth_result * scale, nprocs=nprocs)
    return bits[user], scores[user]
