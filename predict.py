#NEW_FILE_CODE
# -*- coding: utf-8 -*-
import os
import sys
import pandas as pd
import numpy as np
import joblib
import datetime
from sklearn.preprocessing import LabelEncoder
# 1. 设置项目根目录，确保能正确导入 utils 和找到模型路径
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.abspath(current_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from utils.log import Logger



def predict_electrolyte_conductivity(input_data,logger):
    """
    根据输入的电解液参数预测电导率
    :param input_data: 字典或 DataFrame，包含必要的物理化学参数
    :return: 预测的电导率值
    """
    model = joblib.load('../model/xgb.pkl')
    logger.info("模型加载成功")
    #如果未找到模型，请检查模型路径是否正确
    if model is  None:
        raise FileNotFoundError("未找到模型文件。请检查模型路径是否正确。")
    # --- 第二步：数据预处理与特征工程 (与 train.py 保持一致) ---
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    else:
        df = input_data.copy()

    # 生成衍生特征
    df['T_inv'] = 1.0 / (df['T'] + 273.15)
    df['log_c'] = np.log1p(df['c'])
    df['c_sq'] = df['c'] ** 2
    df['T_c'] = df['T'] * df['c']

    # 定义特征列顺序 (必须与训练时完全一致)
    feature_cols = ['T', 'c',
                    'salt_encoded', 'EC', 'PC', 'DMC', 'EMC', 'DEC', 'DME', 'TFP', 'EA']

    # 检查是否所有特征都存在
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"输入数据缺少以下特征列: {missing_cols}")

    x_input = df[feature_cols].values

    # --- 第三步：进行预测 ---
    predictions = model.predict(x_input)
    return predictions


if __name__ == '__main__':
    logfile_name = 'predict_' + datetime.datetime.now().strftime('%Y%m%d%H%M%S')
    logger = Logger(project_root, logfile_name).get_logger()
    print("========== 电解液电导率预测系统 ==========")
    logger.info("开始进行预测")
    # 示例：构造一条新的测试数据
    sample_input = {
        'T': 293,
        'c': 2.31,
        'salt_encoded': 3,
        'EC': 0, 'PC': 0.5, 'DMC': 0.5, 'EMC': 0, 'DEC': 0.5, 'DME':0, 'TFP': 0, 'EA': 0
    }

    try:
        result = predict_electrolyte_conductivity(sample_input, logger)
        print(f"输入参数: {sample_input}")
        print(f"预测电导率 (k): {result[0]:.4f} mS/cm")
    except Exception as e:
        print(f"预测出错: {e}")
