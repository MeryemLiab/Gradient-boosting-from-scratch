import numpy as np


class TreeNode:
    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # when the value is not None it's a leaf 


class DecisionTreeRegressorScratch:
    def __init__(self, max_depth=3, min_samples_split=2, min_samples_leaf=1):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None

    def fit(self, X, y):
        self.root = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth): 
        n_samples, n_features = X.shape
        if depth >= self.max_depth or n_samples < self.min_samples_split or len(np.unique(y)) == 1:
            return TreeNode(value=np.mean(y))

        best_feature, best_threshold, best_score = self._best_split(X, y)

        if best_feature is None:
            leaf_value = np.mean(y)
            return TreeNode(value=leaf_value)

        left_idx, right_idx = self._split(X[:, best_feature], best_threshold)
        if len(left_idx) < self.min_samples_leaf or len(right_idx) < self.min_samples_leaf:
            leaf_value = np.mean(y)
            return TreeNode(value=leaf_value)

        left_subtree = self._build_tree(X[left_idx], y[left_idx], depth + 1)
        right_subtree = self._build_tree(X[right_idx], y[right_idx], depth + 1)

        return TreeNode(
            feature_index=best_feature,
            threshold=best_threshold,
            left=left_subtree,
            right=right_subtree
        )

    def _split(self, X_column, threshold):
        left_idx = np.where(X_column <= threshold)[0]
        right_idx = np.where(X_column > threshold)[0]
        return left_idx, right_idx
    
    def _mse(self, y):
        if len(y) == 0:
            return 0
        else:
            return np.mean((y - np.mean(y)) ** 2)
        
    def _weighted_mse(self, y_left, y_right):
        n = len(y_left) + len(y_right)
        if n == 0:
            return 0
        else:
            return (len(y_left) * self._mse(y_left) + len(y_right) * self._mse(y_right)) / n

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        best_score = float("inf")
        best_feature = None
        best_threshold = None
        for feature_idx in range(n_features):
            values = np.unique(X[:, feature_idx])
            thresholds = values[:-1] + np.diff(values) / 2
            for threshold in thresholds:
                left_idx, right_idx = self._split(X[:, feature_idx], threshold)
                score = self._weighted_mse(y[left_idx], y[right_idx])
                if score < best_score:
                    best_score = score
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold, best_score
    
    def predict(self, X):
        return np.array([self._predict_row(x, self.root) for x in X])
    
    def _predict_row(self, x, node):
        if node.value is not None:
            return node.value
        
        if x[node.feature_index] <= node.threshold:
            return self._predict_row(x, node.left)
        else:
            return self._predict_row(x, node.right)