# -*- coding: utf-8 -*-
import os
import sys
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime
from utils.log import Logger
from utils.common import data_preprocessing
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import r2_score
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['font.size'] = 15


def ana_data(data):
    """
    进行数据分析和数据处理
    """
    data = data.copy()
    le_salt = LabelEncoder()

    data['salt_encoded'] = le_salt.fit_transform(data['salt'].astype(str))
    print("========== salt 编码映射 ==========")
    # for original, encoded in zip(le_salt.classes_, range(len(le_salt.classes_))):
    #     print(f"'{original}' -> {encoded}")
    return data, le_salt

def define_features(data,logger):
    logger.info("===============开始进行特征工程处理===============")
    feature_cols = ['T', 'c', 'salt_encoded','EC','PC','DMC','EMC','DEC','DME','TFP','EA']
    x=data[feature_cols].values
    y=data['k'].values
    # 划分数据集
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)
    y_train_transformed = np.log1p(y_train)
    logger.info("===============特征工程处理完成===============")
    return x_train, x_test, y_train, y_test, y_train_transformed,scaler, feature_cols
def train_xgboost(x_train, y_train, x_test, y_test, y_train_transformed, scaler, feature_cols, logger):
    logger.info("===============开始进行模型训练===============")
    model = XGBRegressor(n_estimators=450, learning_rate=0.1, subsample=0.95, colsample_bytree=0.65 ,max_depth=5,min_child_weight=1,gamma=0)
    model.fit(x_train, y_train_transformed)
    logger.info("===============模型训练完成===============")
    #网格搜索
    param_grid = {'n_estimators': [250,350, 450],
        'max_depth': [2,4,  6],
        'subsample': [ 0.9, 0.95, 1.0],
        'colsample_bytree': [0.5,0.65, 0.7],
        'min_child_weight': [1, 2, 3] }
    grid_search = GridSearchCV(model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=4,verbose=1,return_train_score=True)
    grid_search.fit(x_train, y_train)
    joblib.dump(model, '../model/xgb.pkl')
    print('模型保存成功！')
    logger.info("===============模型保存完成===============")
    y_pred_transformed = model.predict(x_test)
    y_pred = np.expm1(y_pred_transformed)
    print(f'MAE: {mean_absolute_error(y_test, y_pred):.4f}')
    print(f'最佳参数：{grid_search.best_params_}')
    print(f'准确率为：{-grid_search.best_score_:.4f}')
    r2 = r2_score(y_test, y_pred)
    print(f'R² 分数：{r2:.4f}')

    #特征重要性（可选）
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1][:10]
    print(f'\n========== 特征重要性 Top 10 ==========')
    for i, idx in enumerate(sorted_idx):
        print(f"{i + 1}. {feature_cols[idx]}: {importances[idx]:.4f}")


if __name__ == '__main__':
    # 1.配置日志记录
    input_file = os.path.join(project_root, 'data', 'CALiSol-23 Dataset.csv')
    logfile_name = "train_" + datetime.datetime.now().strftime('%Y%m%d%H%M%S')
    logger = Logger(project_root, logfile_name).get_logger()
    
    # 2.加载数据集
    data = data_preprocessing(input_file)
    
    # 3.数据分析与特征提取
    data, le_salt = ana_data(data)
    
    # 4.特征工程
    x_train, x_test, y_train, y_test, y_train_transformed ,scaler, feature_cols= define_features(data, logger)
    
    # 5.模型训练、模型评价与模型保存
    train_xgboost(x_train, y_train, x_test, y_test, y_train_transformed, scaler, feature_cols, logger)

