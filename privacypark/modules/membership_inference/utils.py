# Functions adapted from: https://github.com/spalabucr/pategan-audit by spalabucr (MIT License).

import concurrent.futures
import contextlib
import logging
import math

import numpy as np
import pandas as pd
from scipy.optimize import root_scalar
from scipy.stats import binomtest, norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KDTree
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm


log = logging.getLogger(__name__)


def select_vulnerable_records(df, *, nb_records=1, kdtree_k=5):
    """
    Selects the most vulnerable records to inference attacks using a simple heuristic: select the records that are
    the furthest from their k nearest neighbors.

    Parameters:
    -----------
    df (numpy.ndarray):
        2D input array
    k (int):
        Number of nearest neighbors to consider (default is 5).
    nb_vuln (int):
        Number of vulnerable records to return (default is 1).

    Returns:
    --------
    numpy.ndarray:
        Indices of the most vulnerable records.
    
    Example:
    --------
    >>> import numpy as np
    >>> data = np.array([[1, 2], [1, 2], [3, 4], [3, 2], [11, 13]])
    >>> select_vulnerable_records(data, k=2, nb_vuln=2)
    array([4, 2])
    """
    vuln_dists = np.empty(len(df))

    scaled_arr = MinMaxScaler().fit_transform(df)

    tree = KDTree(scaled_arr, metric="l2", leaf_size=3)
    log.info("Computing distances to k nearest neighbors...")
    dist, _ = tree.query(scaled_arr, k=kdtree_k+1)
    vuln_dists = dist[:, 1:].mean(axis=1)
        
    vuln_dists = np.argsort(vuln_dists)[::-1]
    return vuln_dists[:nb_records]



def blackbox_auc_est_eps(out_data, in_data, n_train, n_valid, n_test, delta):
    # prepare train data
    train_data = np.concatenate([out_data[: n_train], in_data[: n_train]])
    train_labels = np.array([0] * n_train + [1] * n_train)

    # train classifier
    clf = RandomForestClassifier()
    clf.fit(train_data, train_labels)

    mia_preds = np.concatenate([clf.predict_proba(out_data[n_train:])[:, 1],
                                clf.predict_proba(in_data[n_train:])[:, 1]])
    mia_labels = np.array([0] * (n_valid + n_test) + [1] * (n_valid + n_test))
    auc = roc_auc_score(mia_labels, mia_preds)

    # estimate epsilon
    scoress = np.concatenate([mia_preds.reshape(-1, 1), mia_labels.reshape(-1, 1)], axis=1)
    emp_eps = estimate_eps(scoress, n_valid, alpha=0.1, delta=delta, method='cp', n_procs=1)
    scoress_inv_thresh = np.concatenate([1 - mia_preds.reshape(-1, 1), mia_labels.reshape(-1, 1)], axis=1)
    emp_eps_inv_thresh = estimate_eps(scoress_inv_thresh, n_valid, alpha=0.1, delta=delta, method='cp', n_procs=1)
    emp_eps = max(emp_eps, emp_eps_inv_thresh)

    return auc, emp_eps


def estimate_eps(scoress, n_valid, alpha=0.1, delta=0, method='all', n_procs=32):
    from privacy_estimates import AttackResults

    # find optimal threshold using validation set
    scoress_in, scoress_out = scoress[scoress[:, 1] == 1], scoress[scoress[:, 1] == 0]
    mia_scores_valid = np.concatenate([scoress_in[:n_valid, 0], scoress_out[:n_valid, 0]])
    mia_labels_valid = np.concatenate([scoress_in[:n_valid, 1], scoress_out[:n_valid, 1]])
    opt_t, _ = compute_eps_lower_from_mia(mia_scores_valid, mia_labels_valid, alpha=alpha, delta=delta, method=method, n_procs=n_procs)

    # calculate epsilon based on optimal threshold on test set
    mia_scores_test = np.concatenate([scoress_in[n_valid:, 0], scoress_out[n_valid:, 0]])
    mia_labels_test = np.concatenate([scoress_in[n_valid:, 1], scoress_out[n_valid:, 1]])
    tp = np.sum(mia_scores_test[mia_labels_test == 1] >= opt_t)
    fp = np.sum(mia_scores_test[mia_labels_test == 0] >= opt_t)
    fn = np.sum(mia_scores_test[mia_labels_test == 1] < opt_t)
    tn = np.sum(mia_scores_test[mia_labels_test == 0] < opt_t)

    results = AttackResults(FN=fn, FP=fp, TN=tn, TP=tp)
    return compute_eps_lower_single(results, alpha, delta, method=method)


def compute_eps_lower_from_mia(scores, labels, alpha, delta, method='all', n_procs=32):
    """
    Compute lower bound for epsilon using privacy estimation procedure described in https://proceedings.mlr.press/v202/zanella-beguelin23a/zanella-beguelin23a.pdf
    Step 1: Fix a set of significant decision thresholds (from TAPAS)
    Step 2: For each threshold, calculate TP, FP, TN, FN and estimate epsilon lower bound using different methods at a given significance level alpha and delta
    Step 3: Output the maximum epsilon lower bound
    """
    from privacy_estimates import AttackResults

    scores, labels = np.array(scores), np.array(labels)
    significant_thresholds = np.sort(np.unique(scores))

    resultss = []
    for t in significant_thresholds:
        tp = np.sum(scores[labels == 1] >= t)
        fp = np.sum(scores[labels == 0] >= t)
        fn = np.sum(scores[labels == 1] < t)
        tn = np.sum(scores[labels == 0] < t)

        results = AttackResults(FN=fn, FP=fp, TN=tn, TP=tp)
        resultss.append((t, results))

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_procs) as executor, \
         tqdm(total=len(resultss), leave=False) as pbar:

        futures = {}
        for results in resultss:
            t, curr_results = results
            futures[executor.submit(compute_eps_lower_single, curr_results, alpha, delta, method)] = t

        max_eps_lo, max_t = None, None
        for future in concurrent.futures.as_completed(futures):
            curr_max_eps_lo = future.result()
            t = futures[future]
            if not math.isnan(curr_max_eps_lo) and (max_eps_lo is None or curr_max_eps_lo > max_eps_lo):
                max_eps_lo = curr_max_eps_lo
                max_t = t
            pbar.update(1)

    return max_t, max_eps_lo


def compute_eps_lower_single(results, alpha, delta, method='all'):
    """
    Given TP, FP, TN, FN, estimate epsilon lower bound using different methods at a given significance level alpha and delta
    """
    from privacy_estimates import compute_eps_lo_hi

    if method not in ('all', 'zb', 'cp', 'jeff', 'gdp'):
        raise ValueError(f"Invalid method: {method}")

    if method == 'gdp':
        return eps_l_gdp(results, alpha, delta)

    eps_lo_jb, eps_lo_b, eps_lo_j = -1, -1, -1

    # calculations can run into numerical errors hence wrapped around try, except blocks
    if method == 'all' or method == 'zb':
        with contextlib.suppress(Exception):
            eps_lo_jb, _ = compute_eps_lo_hi(count=results, delta=delta, alpha=alpha, method="joint-beta")

    if method == 'all' or method == 'cp':
        with contextlib.suppress(Exception):
            eps_lo_b, _ = compute_eps_lo_hi(count=results, delta=delta, alpha=alpha, method="beta")

    if method == 'all' or method == 'jeff':
        with contextlib.suppress(Exception):
            eps_lo_j, _ = compute_eps_lo_hi(count=results, delta=delta, alpha=alpha, method="jeffreys")

    curr_max_eps_lo = max(eps_lo_jb, eps_lo_b, eps_lo_j)
    return curr_max_eps_lo


# Privacy accounting using GDP
def eps_l_gdp(results, alpha, delta):
    # Step 1: calculate CP upper bound on FPR and FNR at significance level alpha
    _, fpr_r = binomtest(int(results.FP), int(results.N)).proportion_ci(confidence_level=1 - alpha / 2)
    _, fnr_r = binomtest(int(results.FN), int(results.P)).proportion_ci(confidence_level=1 - alpha / 2)

    # Step 2: calculate lower bound on mu-GDP
    mu_l = norm.ppf(1 - fpr_r) - norm.ppf(fnr_r)

    if mu_l < 0:
        # GDP is not defined for mu < 0
        return 0

    try:
        # Step 3: convert mu-GDP to (eps, delta)-DP using Equation (6) from Tight Auditing DPML paper
        def eq6(epsilon):
            return norm.cdf(-epsilon / mu_l + mu_l / 2) - np.exp(epsilon) * norm.cdf(-epsilon / mu_l - mu_l / 2) - delta

        sol = root_scalar(eq6, bracket=[0, 50], method='brentq')
        eps_l = sol.root
    except Exception:
        eps_l = 0

    return eps_l


# Features

def fix_dtypes(df, dtypes):
    if type(df) != pd.DataFrame:
        df = pd.DataFrame(df, columns=dtypes.keys())

    for col, dtype in dtypes.items():
        if dtype in ["int"]:
            df[col] = np.round(df[col]).astype(int)

    df = df.astype(dtypes)
    return df


def featurize_df_queries(df, queries):
    features = np.zeros(len(queries))
    for i, query in enumerate(queries):
        features[i] = (df == query).all(axis=1).sum()
    return features.astype(int)


def featurize_df_naive(df):
    features = np.zeros(5 * len(df.columns))
    for i, col in enumerate(df.columns):
        col_data = df[col]
        features[i * 5: (i + 1) * 5] = [col_data.min(),
                                        col_data.max(),
                                        col_data.mean(),
                                        col_data.median(),
                                        col_data.var()]
    return features


def get_histogram_domain(df, n_bins):
    domain = {"min_max": {}, "order": {}}
    for col in df.columns:
        col_data = df[col]
        if col_data.nunique() > n_bins:
            domain["min_max"][col] = (col_data.min(), col_data.max())
        else:
            domain["order"][col] = col_data.value_counts().index.to_list()
    return domain


def featurize_df_histogram(df, n_bins, domain):
    features = np.empty(0)
    for col in df.columns:
        col_data = df[col]
        if col in domain["min_max"]:
            bins = np.linspace(domain["min_max"][col][0], domain["min_max"][col][1], n_bins + 1)
            col_features = pd.Series(0, index=pd.IntervalIndex.from_breaks(bins, closed="right"))
            col_features.update(col_data.value_counts(normalize=True, bins=bins))
            col_features = col_features.to_numpy()
        else:
            col_data = col_data.astype(pd.CategoricalDtype(categories=domain["order"][col]))
            col_features = col_data.value_counts(normalize=True)[domain["order"][col]].to_numpy()
        features = np.concatenate((features, col_features))
    return features


def featurize_df_corr(df):
    corrs = df.corr().to_numpy()
    mask = np.triu_indices_from(corrs, k=1)
    features = corrs[mask]
    return features

def featurize_df_ensemble(df, n_bins_hist_feat, histogram_domain):
    bb_na_data = featurize_df_naive(df)
    # bb_hi_data = featurize_df_histogram(df, n_bins_hist_feat, histogram_domain)
    bb_co_data = featurize_df_corr(df)
    # bb_en_data = np.concatenate((bb_na_data, bb_hi_data, bb_co_data))
    bb_en_data = np.concatenate((bb_na_data, bb_co_data))
    return bb_en_data
