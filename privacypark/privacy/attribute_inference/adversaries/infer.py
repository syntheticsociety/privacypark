from sklearn.ensemble import RandomForestClassifier


def attack(orig_df, synth_df, user_id: int, secret_attr: str):
    # Train a random forest classifier to predict the secret attribute
    # on the synthetic data
    clf = RandomForestClassifier()
    clf.fit(
        synth_df.drop(secret_attr, axis=1).to_numpy(),
        synth_df[secret_attr].to_numpy())
    if secret_attr in orig_df:
        orig_df = orig_df.drop(secret_attr, axis=1)
    
    user_record = orig_df.iloc[user_id, :].to_numpy()
    bit = int(clf.predict([user_record])[0])
    # Binary classification, two probabilities returned by clf.predict_proba
    score = float(clf.predict_proba([user_record])[0][1])

    return bit, score
