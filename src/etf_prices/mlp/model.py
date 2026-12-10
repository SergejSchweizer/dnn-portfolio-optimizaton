"""Fresh fold-local feature scaling and deterministic MLP regressors."""
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import MLPConfig


def fit_model(features, target, config=None):
    config = config or MLPConfig()
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=config.hidden_layer_sizes,
            activation=config.activation,
            solver=config.solver,
            max_iter=config.max_iter,
            early_stopping=config.early_stopping,
            random_state=config.random_state,
            tol=config.tol,
        )),
    ])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features, target)
    return model, [f"{item.category.__name__}: {item.message}" for item in caught]
