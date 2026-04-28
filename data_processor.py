import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List, Dict, Optional
import os


class DataProcessor:
    """数据处理类，负责气象数据的导入、清洗、归一化和时序重构"""

    def __init__(self):
        self.scalers = {}
        self.raw_data = {}
        self.processed_data = {}

    def load_data(self, file_paths: List[str], location_names: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """
        从多个文件加载气象数据

        参数:
            file_paths: 数据文件路径列表
            location_names: 地点名称列表，用于标识不同地点的数据

        返回:
            包含所有地点数据的字典
        """
        if location_names is None:
            location_names = [f"location_{i+1}" for i in range(len(file_paths))]

        for path, name in zip(file_paths, location_names):
            if not os.path.exists(path):
                raise FileNotFoundError(f"文件不存在: {path}")

            if path.endswith('.csv'):
                df = pd.read_csv(path)
            elif path.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(path)
            else:
                raise ValueError(f"不支持的文件格式: {path}")

            self.raw_data[name] = df
            print(f"已加载数据: {name}, 形状: {df.shape}")

        return self.raw_data

    def clean_data(self, df: pd.DataFrame,
                    date_column: str = 'date',
                    temp_column: str = 'temperature',
                    method: str = 'interpolate') -> pd.DataFrame:
        """
        清洗数据：处理缺失值和异常值

        参数:
            df: 原始数据框
            date_column: 日期列名
            temp_column: 温度列名
            method: 缺失值填充方法 ('interpolate', 'ffill', 'bfill', 'mean')

        返回:
            清洗后的数据框
        """
        df = df.copy()

        if date_column in df.columns:
            df[date_column] = pd.to_datetime(df[date_column])
            df = df.sort_values(date_column)

        missing_before = df[temp_column].isnull().sum()

        if method == 'interpolate':
            df[temp_column] = df[temp_column].interpolate(method='time')
        elif method == 'ffill':
            df[temp_column] = df[temp_column].ffill()
        elif method == 'bfill':
            df[temp_column] = df[temp_column].bfill()
        elif method == 'mean':
            df[temp_column] = df[temp_column].fillna(df[temp_column].mean())

        df[temp_column] = self._detect_and_fix_outliers(df[temp_column])

        missing_after = df[temp_column].isnull().sum()
        print(f"数据清洗完成，处理了 {missing_before - missing_after} 个缺失值")

        return df

    def _detect_and_fix_outliers(self, series: pd.Series,
                                  method: str = 'iqr',
                                  threshold: float = 1.5) -> pd.Series:
        """
        检测并修复异常值

        参数:
            series: 数据序列
            method: 检测方法 ('iqr', 'zscore')
            threshold: 阈值

        返回:
            修复后的数据序列
        """
        series = series.copy()

        if method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR

            outliers_mask = (series < lower_bound) | (series > upper_bound)
            series[outliers_mask] = np.nan
            series = series.interpolate()

        elif method == 'zscore':
            mean = series.mean()
            std = series.std()
            z_scores = np.abs((series - mean) / std)
            outliers_mask = z_scores > threshold
            series[outliers_mask] = np.nan
            series = series.interpolate()

        return series

    def normalize_data(self, df: pd.DataFrame,
                       columns: List[str],
                       location_name: str) -> Tuple[pd.DataFrame, MinMaxScaler]:
        """
        对数据进行归一化处理

        参数:
            df: 数据框
            columns: 需要归一化的列名列表
            location_name: 地点名称，用于存储缩放器

        返回:
            归一化后的数据框和缩放器
        """
        df = df.copy()
        scaler = MinMaxScaler(feature_range=(0, 1))

        for col in columns:
            if col in df.columns:
                df[col] = scaler.fit_transform(df[[col]])

        self.scalers[location_name] = scaler
        return df, scaler

    def inverse_transform(self, data: np.ndarray, location_name: str) -> np.ndarray:
        """
        反归一化数据

        参数:
            data: 归一化后的数据
            location_name: 地点名称

        返回:
            原始尺度的数据
        """
        if location_name not in self.scalers:
            raise ValueError(f"未找到地点 {location_name} 的缩放器")

        scaler = self.scalers[location_name]
        return scaler.inverse_transform(data.reshape(-1, 1)).flatten()

    def create_sequences(self, data: np.ndarray,
                         seq_length: int,
                         pred_length: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        构建时序样本，将数据转换为LSTM所需的输入格式

        参数:
            data: 时间序列数据
            seq_length: 输入序列长度（历史天数）
            pred_length: 预测序列长度（未来天数）

        返回:
            X: 输入样本 (样本数, 序列长度, 特征数)
            y: 目标值 (样本数, 预测长度)
        """
        X, y = [], []

        for i in range(len(data) - seq_length - pred_length + 1):
            X.append(data[i:(i + seq_length)])
            y.append(data[(i + seq_length):(i + seq_length + pred_length)])

        return np.array(X), np.array(y)

    def split_data(self, X: np.ndarray,
                   y: np.ndarray,
                   train_ratio: float = 0.8,
                   time_based: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        划分训练集和测试集

        参数:
            X: 输入样本
            y: 目标值
            train_ratio: 训练集比例
            time_based: 是否按时间顺序划分（对于时间序列必须为True）

        返回:
            X_train, X_test, y_train, y_test
        """
        if time_based:
            split_index = int(len(X) * train_ratio)
            X_train = X[:split_index]
            X_test = X[split_index:]
            y_train = y[:split_index]
            y_test = y[split_index:]
        else:
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, train_size=train_ratio, shuffle=False
            )

        print(f"数据划分完成: 训练集 {X_train.shape[0]} 样本, 测试集 {X_test.shape[0]} 样本")
        return X_train, X_test, y_train, y_test

    def prepare_full_pipeline(self, df: pd.DataFrame,
                               location_name: str,
                               temp_column: str = 'temperature',
                               seq_length: int = 30,
                               pred_length: int = 1,
                               train_ratio: float = 0.8) -> Dict:
        """
        完整的数据处理流水线

        参数:
            df: 原始数据框
            location_name: 地点名称
            temp_column: 温度列名
            seq_length: 输入序列长度
            pred_length: 预测长度
            train_ratio: 训练集比例

        返回:
            包含所有处理结果的字典
        """
        print(f"\n开始处理 {location_name} 的数据...")

        df_clean = self.clean_data(df, temp_column=temp_column)

        df_normalized, scaler = self.normalize_data(
            df_clean, [temp_column], location_name
        )

        temp_data = df_normalized[temp_column].values.reshape(-1, 1)
        X, y = self.create_sequences(temp_data, seq_length, pred_length)

        X_train, X_test, y_train, y_test = self.split_data(X, y, train_ratio)

        self.processed_data[location_name] = {
            'df_clean': df_clean,
            'df_normalized': df_normalized,
            'scaler': scaler,
            'X': X,
            'y': y,
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'seq_length': seq_length,
            'pred_length': pred_length
        }

        print(f"{location_name} 数据处理完成")
        return self.processed_data[location_name]
