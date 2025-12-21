import joblib
import numpy as np
import pandas as pd
class MoisturePredictor:
    """含水量预测器 - 生产级"""
    def __init__(self, model_path='../模型构造/moisture_content_predictor.pkl'):
        """加载固化模型"""
        self.pipeline = joblib.load(model_path)
        self.model = self.pipeline['model']
        self.scaler = self.pipeline['scaler']
        self.feature_names = self.pipeline['feature_names']
    def predict(self, input_data):
        """
        输入一次数据，输出水分含量

        参数:
        input_data: dict或DataFrame，包含10个特征的值

        返回:
        float: 预测的含水量值
        """
        # 1. 验证输入
        if isinstance(input_data, dict):
            # 确保特征顺序正确
            input_array = np.array([[input_data[feature] for feature in self.feature_names]])
        elif isinstance(input_data, pd.DataFrame):
            input_array = input_data[self.feature_names].values
        else:
            raise ValueError("输入格式错误，应为dict或DataFrame")

        # 2. 标准化
        input_scaled = self.scaler.transform(input_array)

        # 3. 预测
        prediction = self.model.predict(input_scaled)[0]

        # 4. 添加置信度（基于训练误差）
        confidence = 1 - (0.0281 / 6.56)  # 基于MAE和平均含水量

        return {
            'moisture_content': round(prediction, 4),
            'prediction_time': pd.Timestamp.now(),
            'confidence': round(confidence, 3),
            'error_estimate': 0.0281  # 基于测试MAE
        }

    def batch_predict(self, input_list):
        """批量预测"""
        return [self.predict(data) for data in input_list]