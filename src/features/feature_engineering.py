import pandas as pd
import logging
logging.basicConfig(format='%(asctime)s-%(levelname)s-%(message)s')
logger=logging.getLogger(__name__)
def create_features(data:pd.DataFrame)-> pd.DataFrame :
    data['date_time']=pd.to_datetime(data['date_time'])
    logger.info('formatting datetime')
    data['hour']=data['date_time'].dt.hour
    logger.info('adding hour column')
    data['day']=data['date_time'].dt.day_of_week
    logger.info('adding day column')
    data['month']=data['date_time'].dt.month
    logger.info('adding month column')
    data['is_weekend']=(
        data['day'].isin([5,6]).astype(int)
        )
    logger.info('adding is_weekend column')
    return data