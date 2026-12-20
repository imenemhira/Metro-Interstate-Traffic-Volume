import pandas as pd 
import logging
logging.basicConfig(format='%(asctime)s-%(levelname)s-%(message)s')
logger=logging.getLogger(__name__)
def data_cleaning(data:pd.DataFrame)-> pd .DataFrame :
    logger.info('start deleting ')
    data=data.drop_duplicates()
    logger.info('deleting done')
    logger.info('start filling')
    data['holiday']=data['holiday'].fillna('None')
    logger.info('filling done')
    return data
