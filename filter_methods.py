import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import os
import seaborn as sns
import logging
from logging_code import setup_logging
logger= setup_logging("filter_methods")
import sys
from sklearn.feature_selection import VarianceThreshold
from scipy.stats import pearsonr


def fm(x_train_num, x_test_num, y_train, y_test):
    try:
        logger.info(f"Before Train columns: {x_train_num.shape} \n : {x_train_num.columns} \n: {y_train.shape} ")
        logger.info(f"Before Test columns: {x_test_num.shape} \n : {x_test_num.columns} \n : {y_test.shape}")
        reg = VarianceThreshold(threshold=0.01)
        reg.fit(x_train_num)
        logger.info(f"Number of Good Columns : {sum(reg.get_support())}) : {x_train_num.columns[reg.get_support()]}")
        logger.info(f"Number of Bad Columns : {sum(~reg.get_support())} : {x_train_num.columns[~reg.get_support()]} ")
        x_train_num = x_train_num.drop(['pdays_trim', 'previous_trim'],axis=1)
        x_test_num = x_test_num.drop(['pdays_trim', 'previous_trim'],axis=1)
        logger.info(f"After Train columns: {x_train_num.shape} \n : {x_train_num.columns}")
        logger.info(f"After Test columns: {x_test_num.shape} \n : {x_test_num.columns}")
        logger.info(f"================Hypothesis Testing=======================")
        c=[]
        #y_train = y_train.squeeze()
        for i in x_train_num.columns:
            results= pearsonr(x_train_num[i], y_train)
            c.append(results)
        t=np.array(c)
        p_value = pd.Series(t[: , 1 ], index = x_train_num.columns )
        # plt.figure(figsize = (10,10))
        # p_value.plot.bar()
        # plt.show()
        x_train_num= x_train_num.drop(["age_trim"],axis=1)
        x_test_num= x_test_num.drop(["age_trim"],axis=1)
        return x_train_num, x_test_num

    except Exception as e:
        er_type, er_msg, er_line = sys.exc_info()
        logger.info(f"Error in Line no {er_line.tb_lineno} due to {er_msg}")