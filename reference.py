import numpy as np
import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
# from sklearn.feature_selection import SelectKBest, SequentialFeatureSelector, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, train_test_split
# from sklearn.model_selection import StratifiedShuffleSplit
# from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RNG_SEED = 12345
# N_FEATURES = 10
# MAX_CANDIDATES = 40
METADATA_DIR = "fma/data/fma_metadata"

SELECTED_FEATURES = [
    ("chroma_cens", "max", "10"),
    ("chroma_stft", "skew", "04"),
    ("mfcc", "max", "04"),
    ("mfcc", "mean", "14"),
    ("mfcc", "median", "03"),
    ("mfcc", "std", "13"),
    ("spectral_contrast", "median", "02"),
    ("spectral_contrast", "skew", "04"),
    ("spectral_rolloff", "median", "01"),
    ("tonnetz", "max", "04"),
]


def main():
    tracks = pd.read_csv(f"{METADATA_DIR}/tracks.csv", header=[0, 1], index_col=0)
    features = pd.read_csv(
        f"{METADATA_DIR}/features.csv", header=[0, 1, 2], index_col=0
    )

    genres = tracks.loc[tracks[("set", "subset")].eq("small"), ("track", "genre_top")]
    genres = genres.dropna()
    shared_ids = genres.index.intersection(features.index)
    # Use the saved features. Use features.loc[shared_ids] here to rerun selection.
    X = features.loc[shared_ids, SELECTED_FEATURES].to_numpy()
    y = genres.loc[shared_ids].to_numpy()

    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.1, random_state=RNG_SEED, stratify=y
    )
    majority_genre = pd.Series(ytrain).mode().iat[0]
    baseline_acc = np.mean(ytest == majority_genre)

    # Optional feature selection to regenerate SELECTED_FEATURES.
    # # Screen features by their individual association with genre.
    # feature_names = features.columns
    # if Xtrain.shape[1] > MAX_CANDIDATES:
    #     screen = SelectKBest(f_classif, k=MAX_CANDIDATES)
    #     Xtrain = screen.fit_transform(Xtrain, ytrain)
    #     Xtest = screen.transform(Xtest)
    #     feature_names = feature_names[screen.get_support()]

    # # Forward selection: use validation accuracy to choose 10 audio features.
    # selection_split = StratifiedShuffleSplit(
    #     n_splits=1, test_size=0.2, random_state=RNG_SEED
    # )
    # selector = SequentialFeatureSelector(
    #     GaussianNB(),
    #     n_features_to_select=N_FEATURES,
    #     direction="forward",
    #     scoring="accuracy",
    #     cv=selection_split,
    # )
    # print(f"Selecting {N_FEATURES} of {Xtrain.shape[1]} candidate features...", flush=True)
    # Xtrain = selector.fit_transform(Xtrain, ytrain)
    # Xtest = selector.transform(Xtest)

    # print("Selected features:")
    # for column in feature_names[selector.get_support()]:
    #     print("  " + " / ".join(map(str, column)))

    # AdaBoost and gradient boosted trees use the same search grid.
    boosting_grid = {
        "model__learning_rate": [0.01, 0.1],
        "model__n_estimators": [20, 60, 100],
    }
    configurations = [
        # Logistic regression: scale features and tune L1/L2 regularization.
        (
            "Logistic regression",
            LogisticRegression(solver="saga", max_iter=3000, random_state=RNG_SEED),
            {
                "model__l1_ratio": [0.0, 1.0],
                "model__C": np.logspace(-3, 1, 5),
            },
            StandardScaler(),
        ),
        # Random forest: tune the number of trees and features per split.
        (
            "Random forest",
            RandomForestClassifier(random_state=RNG_SEED),
            {"model__max_features": [3, None], "model__n_estimators": [2, 42, 82]},
            "passthrough",
        ),
        # AdaBoost: tune the learning rate and number of estimators.
        (
            "AdaBoost",
            AdaBoostClassifier(random_state=RNG_SEED),
            boosting_grid,
            "passthrough",
        ),
        # Gradient boosted trees: tune the learning rate and number of stages.
        (
            "Gradient boosted trees",
            GradientBoostingClassifier(random_state=RNG_SEED),
            boosting_grid,
            "passthrough",
        ),
    ]

    all_models = []
    for name, model, param_grid, scaler in configurations:
        pipeline = Pipeline([("scaler", scaler), ("model", model)])
        search = GridSearchCV(pipeline, param_grid, scoring="accuracy", cv=3)
        search.fit(Xtrain, ytrain)
        all_models.append((name, search.best_estimator_, search.best_score_))
        print(f"{name} CV accuracy: {search.best_score_:.2%}")
        print(f"  Best parameters: {search.best_params_}")

    best_name, best_model, best_score = max(all_models, key=lambda entry: entry[2])
    test_accuracy = accuracy_score(ytest, best_model.predict(Xtest))

    print(f"Best model: {best_name} ({best_score:.2%} CV accuracy)")
    print(f"Test accuracy: {test_accuracy:.2%}")
    print(f"Majority-class baseline on test set: {baseline_acc:.2%}")


if __name__ == "__main__":
    main()
