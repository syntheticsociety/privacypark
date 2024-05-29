import importlib


def attack(orig_df, synth_df, secret_attr, user_id, *, classifier):
    user = orig_df.iloc[[user_id]]

    clf_pkg, clf_name = classifier['name'].rsplit(".", 1)
    clf_mod = importlib.import_module(clf_pkg, __package__)
    clf = getattr(clf_mod, clf_name)(**classifier.get("params", {}))
    clf.fit(
        synth_df.drop(secret_attr, axis=1).to_numpy(),
        synth_df[secret_attr].to_numpy()
    )
    user_record = user.drop(secret_attr, axis=1, errors="ignore").to_numpy()
    return clf.predict(user_record)[0], clf.predict_proba(user_record)[0, 1]
