
import logging
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def splitting_data(data: pd.DataFrame):

    data = data.sort_values('date_time').reset_index(drop=True)

    split_index = int(len(data) * 0.8)

    train = data.iloc[:split_index]
    test = data.iloc[split_index:]

    X_train = train.drop(columns=['traffic_volume', 'date_time'])
    y_train = train['traffic_volume']

    X_test = test.drop(columns=['traffic_volume', 'date_time'])
    y_test = test['traffic_volume']

    logger.info('Training data split completed')
    logger.info('Testing data split completed')

    return X_train, X_test, y_train, y_test
