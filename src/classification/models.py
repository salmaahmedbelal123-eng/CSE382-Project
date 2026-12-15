"""The classification models (default settings = untuned baseline).

Author: Lujy (classification part)
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
SEED = 42


def get_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "decision_tree": DecisionTreeClassifier(random_state=SEED),   # default: no depth limit
        "random_forest": RandomForestClassifier(random_state=SEED, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=SEED),
    }


def get_tuned_models():
    """Models with the settings chosen in notebooks/classification.ipynb."""
    return {
        "decision_tree": DecisionTreeClassifier(max_depth=13, random_state=SEED),
    }
