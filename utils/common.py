import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
"""
数据预处理，书简格式化，按照时间升序排列
拆分数据集，训练集，
test文件-模拟项目上线后，真实的测试集，不参与训练，全新数据
#定义函数，data_proprecessing,数据预处理
"""
def data_preprocessing(file_path='../data/CALiSol-23 Dataset.csv'):
    data=pd.read_csv(file_path)         #读取数据
    # unit_counts = data['c units'].value_counts()#统计数据中c units列中不同值的个数
    # min_unit = unit_counts.idxmin()#获取最小值的索引
    # data_filtered = data[data['c units'] != min_unit]#删除最小值的行
    # data_filtered.to_csv(file_path, index=False)#保存数据
    # data=data_filtered#赋值给data
    return  data



if __name__ == '__main__':
    data_preprocessing()