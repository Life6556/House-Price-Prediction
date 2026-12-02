import sys,os
import pandas as pd
from src.exception import CustomException
from src.utils import load_object
from src.logger import logging

class PredictPipeline:
    def __init__(self):
        pass

    def predict(self,input_df):
        try:
            model_path=os.path.join("artifacts","model.pkl")
            preprocessor_path=os.path.join('artifacts','processor.pkl')
            model=load_object(model_path)
            preprocessor=load_object(preprocessor_path)
            transformed_input_data=preprocessor.transform(input_df)
            preds=model.predict(transformed_input_data)
            logging.info("prediction successfull")
            return preds
        except Exception as e:
            logging.error(e)
            raise CustomException(e,sys)
            

class CustomData:
    def __init__(self,
                area,
                bedrooms,
                bathrooms,
                stories,
                mainroad,
                guestroom,
                basement,
                hotwaterheating,
                airconditioning,
                parking,
                prefarea,
                furnishingstatus):
        self.area=area
        self.bedrooms=bedrooms
        self.bathrooms=bathrooms
        self.stories=stories
        self.mainroad=mainroad
        self.guestroom=guestroom
        self.basement=basement
        self.hotwaterheating=hotwaterheating
        self.airconditioning=airconditioning
        self.parking=parking
        self.prefarea=prefarea
        self.furnishingstatus=furnishingstatus




    def get_input_data_as_dataFrame(self):
        try:
            custom_data_input_dict = {
                                    "area":[self.area],
                                    "bedrooms":[self.bedrooms],
                                    "bathrooms":[self.bathrooms],
                                    "stories":[self.stories],
                                    "mainroad":[self.mainroad],
                                    "guestroom":[self.guestroom],
                                    "basement":[self.basement],
                                    "hotwaterheating":[self.hotwaterheating],
                                    "airconditioning":[self.airconditioning],
                                    "parking":[self.parking],
                                    "prefarea":[self.prefarea],
                                    "furnishingstatus":[self.furnishingstatus]
                        }
            return pd.DataFrame(custom_data_input_dict)
        except Exception as e:
            logging.exception("an error occured")
            raise CustomException(e,sys)

        
c=CustomData(23.3,3,3,3,3,33,3,3,3,3,33,3)
print(c.get_input_data_as_dataFrame())