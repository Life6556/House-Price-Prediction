
import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

from src.exception import CustomException
from src.logger import logging


class TrainingPipeline:

    def __init__(self):
        pass

    def initiate_training(self):

        try:
            logging.info("Training pipeline started")

            data_ingestion = DataIngestion()

            train_path, test_path = (
                data_ingestion.initiateDataIngestion()
            )

            logging.info("Data ingestion completed")

            data_transformation = DataTransformation()

            train_arr, test_arr = (
                data_transformation.initiate_data_tranformation(
                    train_path,
                    test_path
                )
            )

            logging.info("Data transformation completed")

            model_trainer = ModelTrainer()

            score = model_trainer.initiate_model_traing(
                train_arr,
                test_arr
            )

            logging.info("Model training completed")

            return score

        except Exception as e:
            logging.exception("Training pipeline failed")
            raise CustomException(e, sys)



