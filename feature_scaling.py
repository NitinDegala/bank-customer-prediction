import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import os
import seaborn as sns
import logging
from logging_code import setup_logging
logger= setup_logging("feature_scaling")
import sys
from sklearn.preprocessing import StandardScaler #z_score
from all_models import common
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import pickle

def fs(x_train,y_train,x_test,y_test):
    try:
        logger.info(f"Training data independent size : {x_train.shape}")
        logger.info(f"Training data dependent size : {y_train.shape}")
        logger.info(f"Testing data independent size : {x_test.shape}")
        logger.info(f"Testing data dependent size : {y_test.shape}")
        logger.info(f"Before : {x_train.head(1)}")

        sc = StandardScaler()
        sc.fit(x_train)
        x_train_sc = sc.transform(x_train)
        x_test_sc = sc.transform(x_test)

        with open('standar_scaler.pkl','wb') as f:
            pickle.dump(sc,f)

        logger.info(f"{x_train_sc}")
        #   common(x_train_sc, y_train, x_test_sc , y_test)
        reg = GradientBoostingClassifier()
        reg = reg.fit(x_train_sc,y_train) #training completed
        logger.info(f"Test Accuracy : {accuracy_score(y_test,reg.predict(x_test_sc))}")
        logger.info(f"Test confusion matrix : {confusion_matrix(y_test,reg.predict(x_test_sc))}")
        logger.info(f"classification report : {classification_report(y_test,reg.predict(x_test_sc))}")

        with open('model.pkl','wb') as t:
            pickle.dump(reg,t)


    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in Line no {er_line.tb_lineno} due to {er_msg}")
