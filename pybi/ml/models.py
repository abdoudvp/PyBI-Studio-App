"""The list of algorithms: how to build them, their settings and their cost."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

REGRESSION, CLASSIFICATION = "Regression", "Classification"


@dataclass(frozen=True)
class Param:
    """One setting shown in the interface. `options` makes it a list of choices."""

    name: str
    label: str
    default: object
    help: str
    low: float | None = None
    high: float | None = None
    options: tuple = ()


@dataclass(frozen=True)
class ModelInfo:
    name: str
    task: str
    build: Callable[[dict, int], BaseEstimator]  # (settings, seed) -> untrained model
    summary: str
    complexity: str  # n rows, p columns after encoding
    params: tuple[Param, ...] = ()
    scale: bool = False  # True when distances or penalties depend on the units
    grid: dict | None = None  # values tried by the automatic search


_DEPTH_HELP = "Deeper trees learn more detail but can memorise the training data."
_LEAF_HELP = "Larger values give a simpler, steadier tree."
_BALANCE = Param("class_weight", "Class weights", "none", "'balanced' gives rare classes more importance.", options=("none", "balanced"))
_TREE = (Param("max_depth", "Maximum depth", 5, _DEPTH_HELP, 1, 30), Param("min_samples_leaf", "Minimum rows per leaf", 3, _LEAF_HELP, 1, 100))
_FOREST = (
    Param("n_estimators", "Number of trees", 200, "More trees are steadier but slower.", 10, 1000),
    Param("max_depth", "Maximum depth", 12, _DEPTH_HELP, 1, 30),
    Param("min_samples_leaf", "Minimum rows per leaf", 1, _LEAF_HELP, 1, 100),
)
_C = Param("C", "C (strictness)", 1.0, "High C follows the training data closely. Low C gives a simpler boundary.", 0.001, 1000.0)
_TREE_GRID = {"max_depth": [2, 4, 6, 10], "min_samples_leaf": [1, 5, 20]}
_FOREST_GRID = {"max_depth": [4, 8, 16], "min_samples_leaf": [1, 5]}


def _common(p: dict, seed: int) -> dict:
    """Arguments shared by trees, forests and weighted classifiers."""
    out = {k: p[k] for k in ("n_estimators", "max_depth", "min_samples_leaf", "C", "kernel", "gamma", "degree") if k in p}
    if "class_weight" in p:
        out["class_weight"] = None if p["class_weight"] == "none" else p["class_weight"]
    return out | {"random_state": seed}


_ALL = (
    ModelInfo("Linear Regression", REGRESSION, lambda p, s: LinearRegression(),
              "Fits a straight-line formula: prediction = constant + weight × each predictor.", "n · p²"),
    ModelInfo("Ridge Regression", REGRESSION, lambda p, s: Ridge(alpha=p["alpha"]),
              "Linear regression that keeps weights small. Steadier when predictors overlap.", "n · p²",
              (Param("alpha", "Alpha (penalty)", 1.0, "Higher values shrink the weights more.", 0.001, 1000.0),),
              scale=True, grid={"alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}),
    ModelInfo("Decision Tree Regressor", REGRESSION, lambda p, s: DecisionTreeRegressor(**_common(p, s)),
              "Asks a series of yes/no questions and predicts the average of each final group.", "n · log n · p",
              _TREE, grid=_TREE_GRID),
    ModelInfo("Random Forest Regressor", REGRESSION, lambda p, s: RandomForestRegressor(**_common(p, s)),
              "Averages many different trees. Strong on curved relations, harder to explain.", "trees · n · log n · p",
              _FOREST, grid=_FOREST_GRID),
    ModelInfo("Logistic Regression", CLASSIFICATION, lambda p, s: LogisticRegression(max_iter=2000, **_common(p, s)),
              "Estimates the probability of each class from a weighted sum of the predictors.", "n · p · iterations",
              (_C, _BALANCE), scale=True, grid={"C": [0.01, 0.1, 1.0, 10.0, 100.0]}),
    ModelInfo("Support Vector Machine (SVC)", CLASSIFICATION, lambda p, s: SVC(**_common(p, s)),
              "Finds the boundary with the widest margin between classes. The RBF kernel allows curved boundaries.",
              "between n² · p and n³ · p",
              (Param("kernel", "Kernel", "rbf", "linear: straight boundary. rbf: curved. poly: polynomial.", options=("rbf", "linear", "poly")),
               _C,
               Param("gamma", "Gamma (reach)", "scale", "For rbf and poly. High gamma makes each point count only nearby.",
                     options=("scale", "auto", 0.001, 0.01, 0.1, 1.0)),
               Param("degree", "Degree", 3, "Only used by the poly kernel.", 2, 5), _BALANCE),
              scale=True, grid={"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.01, 0.1]}),
    ModelInfo("Naive Bayes", CLASSIFICATION, lambda p, s: GaussianNB(var_smoothing=p["var_smoothing"]),
              "Combines the evidence of each predictor as if they were independent. Very fast, but its probabilities are often too extreme.",
              "n · p", (Param("var_smoothing", "Smoothing", 1e-9, "Raise it if one predictor hardly varies.", options=(1e-9, 1e-6, 1e-3, 1e-1)),),
              grid={"var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}),
    ModelInfo("K-Nearest Neighbours", CLASSIFICATION, lambda p, s: KNeighborsClassifier(p["n_neighbors"], weights=p["weights"]),
              "Looks at the most similar training rows and lets them vote.", "training: small; each prediction: n · p",
              (Param("n_neighbors", "Neighbours", 5, "Few neighbours follow detail. Many give a smoother result.", 1, 100),
               Param("weights", "Vote", "uniform", "'distance' gives closer rows more weight.", options=("uniform", "distance"))),
              scale=True, grid={"n_neighbors": [3, 5, 9, 15], "weights": ["uniform", "distance"]}),
    ModelInfo("Decision Tree Classifier", CLASSIFICATION, lambda p, s: DecisionTreeClassifier(**_common(p, s)),
              "Asks a series of yes/no questions and predicts the most common class of each final group.", "n · log n · p",
              (*_TREE, _BALANCE), grid=_TREE_GRID),
    ModelInfo("Random Forest Classifier", CLASSIFICATION, lambda p, s: RandomForestClassifier(**_common(p, s)),
              "Lets many different trees vote. Strong and forgiving, harder to explain.", "trees · n · log n · p",
              (*_FOREST, _BALANCE), grid=_FOREST_GRID),
)
MODELS: dict[str, ModelInfo] = {m.name: m for m in _ALL}


def models_for(task: str) -> list[str]:
    return [m.name for m in _ALL if m.task == task]


def defaults(model: str) -> dict:
    return {p.name: p.default for p in MODELS[model].params}
