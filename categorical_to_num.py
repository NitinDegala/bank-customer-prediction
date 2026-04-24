import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import os
import seaborn as sns
import logging
from logging_code import setup_logging
logger= setup_logging("categorical_to_num")
import sys
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

def c_t_n(x_train_cat, x_test_cat):
    try:
        logger.info(f"Before x_train_cat column : {x_train_cat.shape} : \n : {x_train_cat.columns}")
        logger.info(f"Before x_test_cat column : {x_test_cat.shape} : \n : {x_test_cat.columns}")
        oh = OneHotEncoder(drop='first')
        oh.fit(x_train_cat[["job","marital","default","housing","loan","contact","poutcome"]])
        values_train= oh.transform(x_train_cat[["job","marital","default","housing","loan","contact","poutcome"]]).toarray()
        values_train = oh.transform(
            x_test_cat[["job", "marital", "default", "housing", "loan", "contact", "poutcome"]]).toarray()
        values_test = oh.transform(
            x_test_cat[['job', 'marital', 'default', 'housing', 'loan', 'contact', 'poutcome']]).toarray()
        t1 = pd.DataFrame(values_train)
        t2 = pd.DataFrame(values_test)
        t1.columns = oh.get_feature_names_out()
        t2.columns = oh.get_feature_names_out()
        x_train_cat.reset_index(drop=True, inplace=True)
        x_test_cat.reset_index(drop=True, inplace=True)
        t1.reset_index(drop=True, inplace=True)
        t2.reset_index(drop=True, inplace=True)
        x_train_cat = pd.concat([x_train_cat,t1], axis=1)
        x_test_cat = pd.concat([x_test_cat,t2], axis=1)
        x_train_cat = x_train_cat.drop(["job", "marital", "default", "housing", "loan", "contact", "poutcome"],axis=1)
        x_test_cat = x_test_cat.drop(["job", "marital", "default", "housing", "loan", "contact", "poutcome"],axis=1)
        logger.info(f"After Nominal x_train_cat column : {x_train_cat.shape} : \n : {x_train_cat.columns}")
        logger.info(f"After Nominal x_test_cat column : {x_test_cat.shape} : \n : {x_test_cat.columns}")
        od = OrdinalEncoder()


        od.fit(x_train_cat[["education","month","day_of_week"]])
        results_train = od.transform(x_train_cat[["education","month","day_of_week"]])
        results_test = od.transform(x_test_cat[["education","month","day_of_week"]])
        p1 = pd.DataFrame(results_train)
        p2 = pd.DataFrame(results_test)
        p1.columns = od.get_feature_names_out()+"_od"
        p2.columns = od.get_feature_names_out()+"_od"
        p1.reset_index(drop=True, inplace=True)
        p2.reset_index(drop=True, inplace=True)
        x_train_cat = pd.concat([x_train_cat, p1], axis=1)
        x_test_cat = pd.concat([x_test_cat, p2], axis=1)
        x_train_cat = x_train_cat.drop(["education","month","day_of_week"], axis=1)
        x_test_cat = x_test_cat.drop(["education","month","day_of_week"], axis=1)
        logger.info(f"After Odinal x_train_cat column : {x_train_cat.shape} : \n : {x_train_cat.columns}")
        logger.info(f"After Odinal x_test_cat column : {x_test_cat.shape} : \n : {x_test_cat.columns}")

        return x_train_cat, x_test_cat




    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in Line no {er_line.tb_lineno} due to {er_msg}")
