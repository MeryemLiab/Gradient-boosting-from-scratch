import numpy as np
from tree import DecisionTreeRegressorScratch


class GradientBoostingRegressorScratch:
    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.base_prediction = None

    def fit(self, X, y):
        self.base_prediction = np.mean(y)
        current_pred = np.full_like(y, self.base_prediction, dtype=float)
        
        for _ in range(self.n_estimators):
            residuals = y - current_pred
            tree = DecisionTreeRegressorScratch(max_depth=self.max_depth)
            tree.fit(X, residuals)
            update = tree.predict(X)
            current_pred += (self.learning_rate * update)
            self.trees.append(tree)

    def predict(self, X):
        y_pred = np.full(X.shape[0], self.base_prediction, dtype=float)

        for tree in self.trees:
            y_pred += self.learning_rate * tree.predict(X)

        return y_pred



class GradientBoostingBinaryClassifierScratch:
    def __init__(self, n_estimators=50, learning_rate=0.1, max_depth=3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.base_score = None

    def _sigmoid(self, z):
        return 1 / (1+ np.exp(-z))

    def fit(self, X, y):
        pos_rate = np.clip(np.mean(y), 1e-15, 1 - 1e-15)
        self.base_score = np.log(pos_rate / (1-pos_rate))
        current_logits = np.full(X.shape[0], self.base_score, dtype=float)
        
        for _ in range(self.n_estimators):
            residuals = y - self._sigmoid(current_logits)
            tree = DecisionTreeRegressorScratch(max_depth= self.max_depth)
            tree.fit(X, residuals)
            update = tree.predict(X)
            current_logits += (self.learning_rate * update)
            self.trees.append(tree)

    def predict_proba(self, X):
        logits = np.full(X.shape[0], self.base_score, dtype=float)

        for tree in self.trees:
            logits += self.learning_rate * tree.predict(X)
        p = self._sigmoid(logits) 

        return np.column_stack([1-p, p])

    def predict(self, X):
        p = self.predict_proba(X)
        return (0.5 <= p).astype(int)