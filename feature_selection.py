import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

RNG_SEED = 12345
MIN_FEATURES = 40
MAX_FEATURES = 80
MAX_CANDIDATES = 160
METADATA_DIR = "fma/data/fma_metadata"


def main():
    tracks = pd.read_csv(f"{METADATA_DIR}/tracks.csv", header=[0, 1], index_col=0)
    features = pd.read_csv(
        f"{METADATA_DIR}/features.csv", header=[0, 1, 2], index_col=0
    )

    genres = tracks.loc[tracks[("set", "subset")].eq("small"), ("track", "genre_top")]
    genres = genres.dropna()
    shared_ids = genres.index.intersection(features.index)
    X = features.loc[shared_ids].replace([np.inf, -np.inf], np.nan).to_numpy()
    y = genres.loc[shared_ids].to_numpy()

    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.1, random_state=RNG_SEED, stratify=y
    )

    # Keep the test songs separate. Use one validation split for every step.
    selection_split = StratifiedShuffleSplit(
        n_splits=1, test_size=0.2, random_state=RNG_SEED
    )
    train_idx, val_idx = next(selection_split.split(Xtrain, ytrain))
    Xval, yval = Xtrain[val_idx], ytrain[val_idx]
    Xtrain, ytrain = Xtrain[train_idx], ytrain[train_idx]

    # Fill missing values and remove constant features using training data only.
    feature_names = features.columns
    imputer = SimpleImputer(strategy="median")
    Xtrain = imputer.fit_transform(Xtrain)
    Xval = imputer.transform(Xval)
    feature_names = feature_names[np.isfinite(imputer.statistics_)]
    keep = Xtrain.var(axis=0) > 0
    Xtrain = Xtrain[:, keep]
    Xval = Xval[:, keep]
    feature_names = feature_names[keep]

    # Screen features by their individual association with genre.
    if Xtrain.shape[1] > MAX_CANDIDATES:
        screen = SelectKBest(f_classif, k=MAX_CANDIDATES)
        Xtrain = screen.fit_transform(Xtrain, ytrain)
        Xval = screen.transform(Xval)
        feature_names = feature_names[screen.get_support()]

    if Xtrain.shape[1] < MAX_FEATURES:
        raise ValueError("Too few candidate features. Check MAX_FEATURES and features.csv.")

    scaler = StandardScaler()
    Xtrain = scaler.fit_transform(Xtrain)
    Xval = scaler.transform(Xval)

    # Forward selection: print each addition and compare counts from 40 to 80.
    print(f"Selecting up to {MAX_FEATURES} of {Xtrain.shape[1]} candidate features...", flush=True)
    selected = []
    remaining = list(range(Xtrain.shape[1]))
    accuracies = []

    # GaussianNB adds independent feature scores. Compute each once and
    # subtract the prior so it counts only once when combining features.
    selector = GaussianNB()
    feature_scores = []
    for column in remaining:
        selector.fit(Xtrain[:, [column]], ytrain)
        log_prior = np.log(selector.class_prior_)
        feature_scores.append(selector.predict_log_proba(Xval[:, [column]]) - log_prior)

    scores = log_prior.copy()
    for step in range(1, MAX_FEATURES + 1):
        best_accuracy = -1
        for column in remaining:
            predictions = selector.classes_[(scores + feature_scores[column]).argmax(axis=1)]
            accuracy = np.mean(predictions == yval)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_column = column

        selected.append(best_column)
        remaining.remove(best_column)
        scores = scores + feature_scores[best_column]
        accuracies.append(best_accuracy)
        name = " / ".join(map(str, feature_names[best_column]))
        print(f"{step:2d}. {name:40s} Validation accuracy: {best_accuracy:.2%}", flush=True)

    # Prefer fewer features if multiple counts have the same validation accuracy.
    N_FEATURES = MIN_FEATURES + int(np.argmax(accuracies[MIN_FEATURES - 1:]))
    print(f"\nBest feature count: {N_FEATURES}")
    print(f"Validation accuracy: {accuracies[N_FEATURES - 1]:.2%}")
    print("SELECTED_FEATURES = [")
    for column in feature_names[selected[:N_FEATURES]]:
        print(f"    {tuple(map(str, column))!r},")
    print("]")


if __name__ == "__main__":
    main()
