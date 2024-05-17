from sklearn.ensemble import RandomForestClassifier


def attack(synth_df, orig_df, secret_attr):
    clf = RandomForestClassifier()
    clf.fit(
        synth_df.drop(secret_attr, axis=1).to_numpy(),
        synth_df[secret_attr].to_numpy())
    if secret_attr in orig_df:
        orig_df = orig_df.drop(secret_attr, axis=1)
    dataset = orig_df.to_numpy()
    return clf.predict(dataset), clf.predict_proba(dataset)
