'''
In this file i am going to call all related functions for data cleaning and model development
'''
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import os
import seaborn as sns
import logging
from logging_code import setup_logging
logger= setup_logging("main")
import sys
from sklearn.model_selection import train_test_split
from var_out import vt_outliers
from filter_methods import fm
from categorical_to_num import c_t_n
from imblearn.over_sampling import SMOTE
from feature_scaling import fs

class BANKING:
    def __init__(self,path):
        try:
            self.path = path
            self.df = pd.read_csv(self.path) #Loading data into variable
            logger.info(f"Total data_size: {self.df.shape}")
            self.df= self.df.drop(['duration'],axis=1)
            logger.info(f"Total null values {self.df.isnull().sum()}")
            self.x=self.df.iloc[: , :-1] #Independent
            self.y=self.df.iloc[: , -1]
            self.x_train,self.x_test,self.y_train,self.y_test = train_test_split(self.x,self.y,test_size=0.2,random_state=42)
            self.y_train = self.y_train.map({'Good':1, 'Bad':0}).astype(int)
            self.y_test = self.y_test.map({'Good':1, 'Bad':0}).astype(int)
            logger.info(f"Train data size: {len(self.x_train)} : {len(self.y_train)} \n total train data : {self.x_train.shape}")
            logger.info(f"Test data size: {len(self.x_test)} : {len(self.y_test)} \n total test data : {self.x_test .shape}")
        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in Line no {er_line.tb_lineno} due to {er_msg}")

    def data_separation(self):
        try:
            self.x_train_num_cols = self.x_train.select_dtypes(exclude=['object'])
            self.x_test_num_cols = self.x_test.select_dtypes(exclude=['object'])

            self.x_train_cat_cols = self.x_train.select_dtypes(include=['object'])
            self.x_test_cat_cols = self.x_test.select_dtypes(include=['object'])

            logger.info(f"{self.x_train_num_cols.columns} : {self.x_train_num_cols.shape}")
            logger.info(f"{self.x_test_num_cols.columns} : {self.x_test_num_cols.shape}")
            logger.info(f"{self.x_train_cat_cols.columns} : {self.x_train_cat_cols.shape}")
            logger.info(f"{self.x_test_cat_cols.columns} : {self.x_test_cat_cols.shape}")

        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in Line no {er_line.tb_lineno} due to {er_msg}")


    def variable_transformation(self):
        try:
            logger.info(f'Before train column name: {self.x_train_num_cols.columns}')
            logger.info(f'Before test column name: {self.x_test_num_cols.columns}')
            self.x_train_num_cols, self.x_test_num_cols = vt_outliers(self.x_train_num_cols , self.x_test_num_cols)
            logger.info(f'After train column name: {self.x_train_num_cols.columns}')
            logger.info(f'After test column name: {self.x_test_num_cols.columns}')
        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in Line no {er_line.tb_lineno} due to {er_msg}")


    def feature_selection(self):
        try:
           self.x_train_num_cols, self.x_test_num_cols = fm(self.x_train_num_cols, self.x_test_num_cols, self.y_train, self.y_test)


        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in Line no {er_line.tb_lineno} due to {er_msg}")


    def cat_to_num(self):
        try:
            self.x_train_cat_cols, self.x_test_cat_cols = c_t_n(self.x_train_cat_cols, self.x_test_cat_cols)
            #combine the data
            self.x_train_num_cols.reset_index(drop=True, inplace=True)
            self.x_train_cat_cols.reset_index(drop=True, inplace=True)
            self.x_test_num_cols.reset_index(drop=True, inplace=True)
            self.x_test_cat_cols.reset_index(drop=True, inplace=True)

            self.training_data = pd.concat([self.x_train_num_cols, self.x_train_cat_cols], axis=1)
            self.testing_data = pd.concat([self.x_test_num_cols, self.x_test_cat_cols], axis=1)

            logger.info(f"=========================================================================")
            logger.info(f"Final training data : {self.training_data.shape}")
            logger.info(f"{self.training_data.columns}")
            logger.info(f"{self.training_data.isnull().sum()}")

            logger.info(f"Final testing data : {self.testing_data.shape}")
            logger.info(f"{self.testing_data.columns}")
            logger.info(f"{self.testing_data.isnull().sum()}")

        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in Line no {er_line.tb_lineno} due to {er_msg}")


    def data_balancing(self):
        try:
            logger.info(f"Number of rows for Good Customer {1} : {sum(self.y_train==1)}")
            logger.info(f"Number of rows for Bad Customer {0} : {sum(self.y_train==0)}")
            logger.info(f"Training data size : {self.training_data.shape}" )

            self.training_data = self.training_data.fillna(0)

            sm = SMOTE(random_state=42)

            self.training_data_bal, self.y_train_bal = sm.fit_resample(self.training_data , self.y_train)

            logger.info(f"Number of rows for Good Customer {1} : {sum(self.y_train_bal == 1)}")
            logger.info(f"Number of rows for Bad Customer {0} : {sum(self.y_train_bal == 0)}")

            logger.info(f"Training data size : {self.training_data_bal.shape}")

            fs(self.training_data_bal,self.y_train_bal,self.testing_data,self.y_test)



        except Exception as e:
            er_type, er_msg, er_line = sys.exc_info()
            logger.info(f"Error in Line no {er_line.tb_lineno} due to {er_msg}")




if __name__ == "__main__":
    try:
        obj=BANKING('banking.csv')
        obj.data_separation()
        obj.variable_transformation()
        obj.feature_selection()
        obj.cat_to_num()
        obj.data_balancing()
    except Exception as e:
        er_type,er_msg,er_line = sys.exc_info()
        logger.info(f"Error in Line no {er_line.tb_lineno} due to {er_msg}")
