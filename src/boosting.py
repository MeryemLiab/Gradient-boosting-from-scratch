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
            tree = DecisionTreeRegressorScratch(max_depth= self.max_depth)
            tree.fit(X, residuals)
            update = tree.predict(X)
            current_pred += (self.learning_rate * update)
            self.trees.append(tree)

    def predict(self, X):
        y_pred = np.full(X.shape[0], self.base_prediction, dtype=float)

        for tree in self.trees:
            y_pred += self.learning_rate * tree.predict(X)

        return y_pred
