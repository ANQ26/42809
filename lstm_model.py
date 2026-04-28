import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
from typing import Dict, Optional, Tuple
import os


class LSTMTemperaturePredictor:
    """LSTM温度预测模型类"""

    def __init__(self, seq_length: int = 30, pred_length: int = 1, n_features: int = 1):
        """
        初始化模型

        参数:
            seq_length: 输入序列长度
            pred_length: 预测序列长度
            n_features: 特征数量
        """
        self.seq_length = seq_length
        self.pred_length = pred_length
        self.n_features = n_features
        self.model = None
        self.history = None
        self.model_config = {}

    def build_model(self,
                    lstm_units: list = [64, 32],
                    dropout_rate: float = 0.2,
                    bidirectional: bool = False,
                    learning_rate: float = 0.001) -> Sequential:
        """
        构建LSTM模型

        参数:
            lstm_units: LSTM层神经元数量列表，每层对应一个数值
            dropout_rate: Dropout层比率
            bidirectional: 是否使用双向LSTM
            learning_rate: 学习率

        返回:
            构建好的Keras模型
        """
        model = Sequential()

        for i, units in enumerate(lstm_units):
            return_sequences = i < len(lstm_units) - 1

            if i == 0:
                input_shape = (self.seq_length, self.n_features)
            else:
                input_shape = None

            if bidirectional:
                lstm_layer = Bidirectional(
                    LSTM(units, return_sequences=return_sequences),
                    input_shape=input_shape if input_shape else None
                )
            else:
                lstm_layer = LSTM(
                    units,
                    return_sequences=return_sequences,
                    input_shape=input_shape
                )

            model.add(lstm_layer)

            if dropout_rate > 0:
                model.add(Dropout(dropout_rate))

        model.add(Dense(self.pred_length))

        optimizer = Adam(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

        self.model = model
        self.model_config = {
            'lstm_units': lstm_units,
            'dropout_rate': dropout_rate,
            'bidirectional': bidirectional,
            'learning_rate': learning_rate
        }

        print(f"模型构建完成:")
        print(f"  - LSTM单元: {lstm_units}")
        print(f"  - 双向LSTM: {bidirectional}")
        print(f"  - Dropout: {dropout_rate}")
        print(f"  - 学习率: {learning_rate}")

        return model

    def summary(self):
        """打印模型结构"""
        if self.model is not None:
            self.model.summary()
        else:
            print("模型尚未构建，请先调用 build_model()")

    def train(self,
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              epochs: int = 100,
              batch_size: int = 32,
              early_stopping: bool = True,
              patience: int = 10,
              verbose: int = 1) -> Dict:
        """
        训练模型

        参数:
            X_train: 训练集输入
            y_train: 训练集目标
            X_val: 验证集输入
            y_val: 验证集目标
            epochs: 训练轮数
            batch_size: 批次大小
            early_stopping: 是否使用早停
            patience: 早停耐心值
            verbose: 训练过程显示模式

        返回:
            训练历史记录
        """
        if self.model is None:
            raise ValueError("模型尚未构建，请先调用 build_model()")

        callbacks = []

        if early_stopping:
            early_stop = tf.keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stop)

        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)

        print(f"\n开始训练模型...")
        print(f"  - 训练样本数: {X_train.shape[0]}")
        print(f"  - 批次大小: {batch_size}")
        print(f"  - 最大轮数: {epochs}")
        print(f"  - 早停: {'启用' if early_stopping else '禁用'}")

        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=verbose
        )

        print("训练完成！")
        return self.history.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        进行预测

        参数:
            X: 输入数据

        返回:
            预测结果
        """
        if self.model is None:
            raise ValueError("模型尚未构建或加载")

        return self.model.predict(X, verbose=0)

    def predict_future(self,
                        last_sequence: np.ndarray,
                        future_steps: int,
                        step_by_step: bool = True) -> np.ndarray:
        """
        预测未来多天的温度

        参数:
            last_sequence: 最新的序列数据
            future_steps: 需要预测的未来天数
            step_by_step: 是否逐步预测（每次预测一天，然后将预测结果加入序列）

        返回:
            未来温度预测序列
        """
        if self.model is None:
            raise ValueError("模型尚未构建或加载")

        predictions = []
        current_sequence = last_sequence.copy()

        if step_by_step:
            for _ in range(future_steps):
                pred = self.model.predict(
                    current_sequence.reshape(1, self.seq_length, self.n_features),
                    verbose=0
                )[0][0]

                predictions.append(pred)

                current_sequence = np.roll(current_sequence, -1)
                current_sequence[-1] = pred
        else:
            predictions = self.model.predict(
                current_sequence.reshape(1, self.seq_length, self.n_features),
                verbose=0
            )[0]

        return np.array(predictions)

    def save_model(self, filepath: str):
        """
        保存模型

        参数:
            filepath: 保存路径
        """
        if self.model is None:
            raise ValueError("模型尚未构建，无法保存")

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"模型已保存到: {filepath}")

    def load_model(self, filepath: str):
        """
        加载模型

        参数:
            filepath: 模型文件路径
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"模型文件不存在: {filepath}")

        self.model = load_model(filepath)
        print(f"模型已从 {filepath} 加载")

    def get_model_info(self) -> Dict:
        """
        获取模型信息

        返回:
            模型配置信息字典
        """
        info = {
            'seq_length': self.seq_length,
            'pred_length': self.pred_length,
            'n_features': self.n_features,
            'model_config': self.model_config
        }

        if self.history is not None:
            info['training_history'] = {
                'final_loss': self.history.history['loss'][-1],
                'final_mae': self.history.history['mae'][-1],
                'epochs_trained': len(self.history.history['loss'])
            }

            if 'val_loss' in self.history.history:
                info['training_history']['final_val_loss'] = self.history.history['val_loss'][-1]
                info['training_history']['final_val_mae'] = self.history.history['val_mae'][-1]

        return info
