import sys
from dataclasses import dataclass

import numpy as np 
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler

from src.exception import CustomException
from src.logger import logging
import os
from src.components.data_ingestion import DataIngestion
from src.utils import save_object

class DataTranformationConfig:
    preprocessor_path=os.path.join('artifacts','preprocessor.pkl')

class DataTransformation:
    def __init__(self):
        self.data_transformation_config=DataTranformationConfig()

    def get_dataTranformer_obj(self):
        try:
            num_columns=['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
            cat_columns=['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea', 'furnishingstatus']

            num_pipeline=Pipeline(
                steps=[
                    ('imputer',SimpleImputer(strategy='median')),
                    ('scaler',StandardScaler())
                ]
            )

            cat_pipeline=Pipeline(
                steps=[
                    ('imputer',SimpleImputer(strategy='most_frequent')),
                    ('encoder',OneHotEncoder()),
                    ('scaler',StandardScaler(with_mean=False))
                ]
            )

            logging.info(f"categorical columns:{cat_columns}")
            logging.info(f"numerical columns:{num_columns}")

            preprocessor=ColumnTransformer([
                ('num_pipeline',num_pipeline,num_columns),
                ('cat_pipeline',cat_pipeline,cat_columns)
                ]
            )

            return preprocessor
        except Exception as e:
            raise CustomException(e,sys)

    def initiate_data_tranformation(self,train_path,test_path):
        try:
            train_df=pd.read_csv(train_path)
            test_df=pd.read_csv(test_path)
            logging.info("read train and test data completed")

            X_train=train_df.drop("price",axis=1)
            y_train=train_df["price"]

            X_test=test_df.drop("price",axis=1)
            y_test=test_df["price"]
            logging.info("train test split completed")


            preprocessor_obj=self.get_dataTranformer_obj()
            X_train_scaled=preprocessor_obj.fit_transform(X_train)
            X_test_scaled=preprocessor_obj.transform(X_test)
            logging.info("applied preprocessor obj on train test dataframes")

            train_arr=np.c_[X_train_scaled,y_train]
            test_arr=np.c_[X_test_scaled,y_test]
            save_object(
                file_path=self.data_transformation_config.preprocessor_path,
                obj=preprocessor_obj
            )
            logging.info("preprocessor object saved")

            return (train_arr,test_arr)
        except Exception as e:
            raise CustomException(e,sys)



if __name__=="__main__":
    obj=DataIngestion()
    train_data_path,test_data_path=obj.initiateDataIngestion()
    dt=DataTransformation()
    preprocessor=dt.get_dataTranformer_obj()
    tranformed_train,test=dt.initiate_data_tranformation(train_data_path,test_data_path)

    print(len(tranformed_train))