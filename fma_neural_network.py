"""Run python fma_nn_all_features.py from the folder containing fma/.
Requires numpy, pandas and scikit-learn. No command-line flags needed.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def accuracy(probs, y):
    return np.mean(probs.argmax(axis=1) == y)


class GenreClassifier:
    """Dense ReLU network with optional batch normalization and dropout."""

    def __init__(self):
        # ======================== ADJUST SETTINGS HERE ========================
        self.METADATA_DIR = "fma/data/fma_metadata"
        self.RNG_SEED = 12345            # Keep fixed to reproduce the original song split.
        self.TEST_SIZE = 0.10
        self.VAL_SIZE = 0.10             # Fraction of the remaining training songs.

        self.HIDDEN_LAYERS = (256, 128, 64)
        self.DROPOUT = (0.5, 0.4, 0.3)
        self.BATCH_NORM = True
        self.L2 = 0.001

        self.LEARNING_RATE = 0.0005
        self.BATCH_SIZE = 64
        self.MAX_EPOCHS = 200
        self.PATIENCE = 15
        self.MODEL_SEEDS = tuple(range(1, 11))
        self.PRINT_EVERY = 5

        self.RUN_TEST = False            # Set True once you have chosen your settings.

    def load_data(self):
        tracks = pd.read_csv(f"{self.METADATA_DIR}/tracks.csv", header=[0, 1], index_col=0)
        genres = tracks.loc[tracks[("set", "subset")].eq("small"), ("track", "genre_top")]
        genres = genres.dropna()

        # Read in chunks so only FMA Small stays in memory.
        with pd.read_csv(f"{self.METADATA_DIR}/features.csv", header=[0, 1, 2],
                         index_col=0, chunksize=5000) as chunks:
            features = pd.concat([part.loc[part.index.isin(genres.index)] for part in chunks])
        shared_ids = genres.index.intersection(features.index)
        if shared_ids.empty:
            raise ValueError("No labeled FMA Small IDs matched features.csv.")
        features = features.loc[shared_ids]
        X = features.replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
        y = genres.loc[shared_ids].to_numpy()

        train_ids, test_ids = train_test_split(
            np.arange(len(y)), test_size=self.TEST_SIZE, random_state=self.RNG_SEED, stratify=y
        )
        train_ids, val_ids = train_test_split(
            train_ids, test_size=self.VAL_SIZE, random_state=self.RNG_SEED, stratify=y[train_ids]
        )
        encoder = LabelEncoder().fit(y[train_ids])
        y = encoder.transform(y)

        # Estimate all preprocessing parameters on the training rows alone.
        imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(X[train_ids])
        X = imputer.transform(X)
        scaler = StandardScaler().fit(X[train_ids])
        X = scaler.transform(X).astype(np.float32)
        print(f"Using all {X.shape[1]} features | {len(train_ids)} train | "
              f"{len(val_ids)} validation | {len(test_ids)} test", flush=True)
        return X, y, train_ids, val_ids, test_ids, encoder.classes_

    def initialize_weights(self, inputs, classes, rng):
        self.rng = rng
        self.rates = np.broadcast_to(self.DROPOUT, (len(self.HIDDEN_LAYERS),))
        self.params = {}
        self.running = {}
        sizes = (inputs, *self.HIDDEN_LAYERS, classes)
        for i, (n, m) in enumerate(zip(sizes, sizes[1:])):
            hidden = i < len(self.HIDDEN_LAYERS)
            scale = np.sqrt((2 if hidden else 1) / n)
            self.params[i, "W"] = rng.normal(0, scale, (n, m)).astype(np.float32)
            self.params[i, "b"] = np.zeros(m, dtype=np.float32)
            if hidden and self.BATCH_NORM:
                self.params[i, "gamma"] = np.ones(m, dtype=np.float32)
                self.running[i, "mean"] = np.zeros(m, dtype=np.float32)
                self.running[i, "var"] = np.ones(m, dtype=np.float32)

    def forward(self, x, training=False):
        cache = []
        for i, rate in enumerate(self.rates):
            z = x @ self.params[i, "W"]
            normalized = inv_std = mask = None
            if self.BATCH_NORM:
                if training:
                    mean, var = z.mean(axis=0), z.var(axis=0)
                    for key, value in [("mean", mean), ("var", var)]:
                        self.running[i, key] *= 0.9
                        self.running[i, key] += 0.1 * value
                else:
                    mean, var = self.running[i, "mean"], self.running[i, "var"]
                inv_std = 1 / np.sqrt(var + 1e-5)
                normalized = (z - mean) * inv_std
                z = self.params[i, "gamma"] * normalized
            z += self.params[i, "b"]
            h = np.maximum(z, 0)
            if training and rate:
                mask = (self.rng.random(h.shape) >= rate).astype(np.float32)
                mask /= 1 - rate
                h *= mask
            if training:
                cache.append((x, z, normalized, inv_std, mask))
            x = h

        i = len(self.rates)
        logits = x @ self.params[i, "W"] + self.params[i, "b"]
        exp_scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        return probs, x, cache

    def predict_proba(self, x):
        return self.forward(x)[0]

    def gradients(self, x, y):
        # Softmax cross-entropy gradient, followed by backpropagation.
        delta, last, cache = self.forward(x, training=True)
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        grads = {}
        for i in range(len(cache), -1, -1):
            if i == len(cache):
                inputs = last
            else:
                inputs, z, normalized, inv_std, mask = cache[i]
                if mask is not None:
                    delta *= mask
                delta *= z > 0
            grads[i, "b"] = delta.sum(axis=0)
            if i < len(cache) and self.BATCH_NORM:
                grads[i, "gamma"] = (delta * normalized).sum(axis=0)
                delta = self.params[i, "gamma"] * inv_std * (
                    delta - delta.mean(axis=0) - normalized * (delta * normalized).mean(axis=0)
                )
            weights = self.params[i, "W"]
            grads[i, "W"] = inputs.T @ delta + self.L2 * weights
            if i:
                delta = delta @ weights.T
        return grads


    def train(self, Xtrain, ytrain, Xval, yval, classes, seed):
        rng = np.random.default_rng(seed)
        self.initialize_weights(Xtrain.shape[1], classes, rng)
        m = {key: np.zeros_like(p) for key, p in self.params.items()}
        v = {key: np.zeros_like(p) for key, p in self.params.items()}
        step, best_epoch, best_loss = 0, 0, np.inf

        for epoch in range(1, self.MAX_EPOCHS + 1):
            order = rng.permutation(len(ytrain))
            for start in range(0, len(order), self.BATCH_SIZE):
                batch = order[start:start + self.BATCH_SIZE]
                if self.BATCH_NORM and len(batch) == 1:
                    continue
                grads = self.gradients(Xtrain[batch], ytrain[batch])
                step += 1
                # Adam optimizer with bias correction.
                for key, grad in grads.items():
                    m[key] = 0.9 * m[key] + 0.1 * grad
                    v[key] = 0.999 * v[key] + 0.001 * grad**2
                    m_hat = m[key] / (1 - 0.9**step)
                    v_hat = v[key] / (1 - 0.999**step)
                    self.params[key] -= self.LEARNING_RATE * m_hat / (np.sqrt(v_hat) + 1e-8)

            probs = self.predict_proba(Xval)
            loss = -np.log(np.maximum(probs[np.arange(len(yval)), yval], 1e-30)).mean()
            if not np.isfinite(loss):
                raise ValueError("Nonfinite loss. Check data and reduce self.LEARNING_RATE.")
            if epoch == 1 or epoch % self.PRINT_EVERY == 0:
                train_acc = accuracy(self.predict_proba(Xtrain), ytrain)
                print(f"Epoch {epoch:3d} | train {train_acc:.2%} | "
                      f"val {accuracy(probs, yval):.2%} | val loss {loss:.4f}", flush=True)
            if loss < best_loss:
                best_loss, best_epoch = loss, epoch
                best_params = {k: p.copy() for k, p in self.params.items()}
                best_running = {k: p.copy() for k, p in self.running.items()}
            elif epoch - best_epoch >= self.PATIENCE:
                break

        self.params, self.running = best_params, best_running
        print(f"Restored epoch {best_epoch} with validation loss {best_loss:.4f}")

    def run(self):
        if not self.MODEL_SEEDS or min(self.MAX_EPOCHS, self.PATIENCE, self.PRINT_EVERY, self.BATCH_SIZE) < 1:
            raise ValueError("Use at least one seed and positive training settings.")
        if self.BATCH_NORM and self.BATCH_SIZE < 2:
            raise ValueError("Batch normalization needs self.BATCH_SIZE >= 2.")
        if self.LEARNING_RATE <= 0 or self.L2 < 0 or not self.HIDDEN_LAYERS or min(self.HIDDEN_LAYERS) < 1:
            raise ValueError("Check self.LEARNING_RATE, self.L2 and self.HIDDEN_LAYERS.")
        rates = np.broadcast_to(self.DROPOUT, (len(self.HIDDEN_LAYERS),))
        if np.any((rates < 0) | (rates >= 1)):
            raise ValueError("Each dropout rate must be in [0, 1).")

        print("Loading FMA Small...", flush=True)
        X, y, train_ids, val_ids, test_ids, classes = self.load_data()
        Xtrain, ytrain = X[train_ids], y[train_ids]
        Xval, yval = X[val_ids], y[val_ids]
        validation_probs, test_probs = [], []
        for seed in self.MODEL_SEEDS:
            print(f"\nTraining seed {seed} with layers {self.HIDDEN_LAYERS}", flush=True)
            self.train(Xtrain, ytrain, Xval, yval, len(classes), seed)
            probs = self.predict_proba(Xval)
            validation_probs.append(probs)
            print(f"Seed {seed} validation accuracy: {accuracy(probs, yval):.2%}")
            if self.RUN_TEST:
                test_probs.append(self.predict_proba(X[test_ids]))

        avg_val = np.mean(validation_probs, axis=0)
        print(f"\nCombined validation accuracy: {accuracy(avg_val, yval):.2%}")
        if self.RUN_TEST:
            avg_test = np.mean(test_probs, axis=0)
            print(f"Test accuracy: {accuracy(avg_test, y[test_ids]):.2%}")
            print(classification_report(y[test_ids], avg_test.argmax(axis=1),
                                        labels=np.arange(len(classes)), target_names=classes,
                                        zero_division=0))
        else:
            print("Test evaluation skipped. Set self.RUN_TEST = True for final evaluation.")


if __name__ == "__main__":
    model = GenreClassifier()
    model.run()
