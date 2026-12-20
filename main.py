
import logging

from src.data.data_ingestion import get_data
from src.preprocessing.cleaning import data_cleaning
from src.features.feature_engineering import create_features
from src.data.data_splitting import splitting_data
from src.models.train import train_models
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

input_path=Path('data/raw/metro_data.csv')
def main():

    logger.info("Starting data ingestion")
    data = get_data(input_path)

    logger.info("Starting data cleaning")
    data = data_cleaning(data)
    data = data.dropna(subset=['traffic_volume'])
    logger.info("Starting feature engineering")
    data = create_features(data)

    logger.info("Starting data splitting")

    X_train, X_test, y_train, y_test = splitting_data(data)

    logger.info("Starting model training")

    trained_models, results = train_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    logger.info("Training completed")

    print(results)

    return trained_models, results


if __name__ == "__main__":
    main()
