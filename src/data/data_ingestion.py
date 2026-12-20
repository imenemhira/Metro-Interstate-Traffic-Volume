import pandas as pd
import numpy as np
import logging
from pathlib import Path
logging.basicConfig(format='$(asctime)s-%(levelname)s-%(message)s')
logger=logging.getLogger(__name__)
def get_data(input_path: Path)-> pd.DataFrame :
    logger.info('loading data')
    if not input_path.exists():
        raise FileNotFoundError('data not founded')
    else :
        data=pd.read_csv(input_path)
    logger.info('data loaded succeffully')
    return data
