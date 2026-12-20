
import pandas as pd
import logging
import mlflow
import mlflow.sklearn
import joblib
from pathlib import Path
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

logger = logging.getLogger(__name__)


# Features
NUMERICAL_FEATURES = [
    'temp', 'rain_1h', 'snow_1h', 'clouds_all',
    'hour', 'day', 'month', 'is_weekend'
]

CATEGORICAL_FEATURES = [
    'holiday', 'weather_main', 'weather_description'
]


# Preprocessing pipelines
numerical_pipeline = Pipeline([
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline([
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numerical_pipeline, NUMERICAL_FEATURES),
    ('cat', categorical_pipeline, CATEGORICAL_FEATURES)
])


# Models
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest Regressor': RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    )
}


def train_models(X_train, X_test, y_train, y_test):

    tscv = TimeSeriesSplit(n_splits=5)

    results = {}
    trained_models = {}

    mlflow.set_experiment("Smart_Traffic_Flow_Prediction")

    for name, estimator in models.items():

        logger.info("Training %s", name)

        with mlflow.start_run(run_name=name):

            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('model', estimator)
            ])

            # Cross-validation
            cv_results = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=tscv,
                scoring={
                    'MAE': 'neg_mean_absolute_error',
                    'RMSE': 'neg_root_mean_squared_error',
                    'R2': 'r2'
                },
                n_jobs=-1
            )

            cv_mae = -cv_results['test_MAE'].mean()
            cv_rmse = -cv_results['test_RMSE'].mean()
            cv_r2 = cv_results['test_R2'].mean()

            # Log CV metrics
            mlflow.log_metrics({
                'CV_MAE': cv_mae,
                'CV_RMSE': cv_rmse,
                'CV_R2': cv_r2
            })

            # Train final model
            pipeline.fit(X_train, y_train)

            trained_models[name] = pipeline

            # Test evaluation
            predictions = pipeline.predict(X_test)

            test_mae = mean_absolute_error(
                y_test, predictions
            )

            test_rmse = mean_squared_error(
                y_test, predictions
            ) ** 0.5

            test_r2 = r2_score(y_test, predictions)

            # Log test metrics
            mlflow.log_metrics({
                'Test_MAE': test_mae,
                'Test_RMSE': test_rmse,
                'Test_R2': test_r2
            })

            # Log parameters
            mlflow.log_params(estimator.get_params())

            # Log model
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                skops_trusted_types=[
                    "sklearn.tree._tree.Tree"
                ]
            )

            # Store results
            results[name] = {
                'CV_MAE': cv_mae,
                'CV_RMSE': cv_rmse,
                'CV_R2': cv_r2,
                'Test_MAE': test_mae,
                'Test_RMSE': test_rmse,
                'Test_R2': test_r2
            }

            logger.info(
                "%s - Test MAE: %.4f | Test RMSE: %.4f | Test R2: %.4f",
                name, test_mae, test_rmse, test_r2
            )

    results_df = pd.DataFrame(results).T
    best_model_name=results_df['CV_RMSE'].idxmin()
    best_model=trained_models[best_model_name]
    model_path=Path('models/best_model.joblib')
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model,model_path)
    logger.info("Best model: %s", best_model_name)

    return trained_models, results_df
