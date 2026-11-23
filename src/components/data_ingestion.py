import os
import sys
from dataclasses import dataclass
from src.logger import logging
from src.exception import CustomException

import pandas as pd
from sklearn.model_selection import train_test_split

@dataclass
class DataIngestionConfig:
    train_data_path: str=os.path.join('artifacts','train_data.csv')
    test_data_path: str=os.path.join('artifacts','test_data.csv')
    raw_data_path: str=os.path.join('artifacts','raw_data.csv')

class DataIngestion:
    def __init__(self):
        self.data_ingestion_config=DataIngestionConfig()

    def initiateDataIngestion(self):
        logging.info("Data ingestion initiated")
        try:
            df=pd.read_csv('notebook/data/Housing.csv')
            logging.info('Read dataset as DataFrame')

            os.makedirs(os.path.dirname(self.data_ingestion_config.train_data_path),exist_ok=True)

            df.to_csv(self.data_ingestion_config.raw_data_path,index=False,header=True)
            logging.info("raw data saved successfully")

            train_data,test_data=train_test_split(df,test_size=0.2,random_state=42)
            logging.info("train test splited")

            train_data.to_csv(self.data_ingestion_config.train_data_path,index=False,header=True)
            test_data.to_csv(self.data_ingestion_config.test_data_path,index=False,header=True)

            logging.info("data ingestion completed")

            return (
                self.data_ingestion_config.train_data_path,
                self.data_ingestion_config.test_data_path
            )
        except Exception as e:
            raise CustomException(e,sys)

if __name__=="__main__":
    obj=DataIngestion()
    train_data_path,test_data_path=obj.initiateDataIngestion()
    print(train_data_path)