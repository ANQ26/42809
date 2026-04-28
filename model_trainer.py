import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from lstm_model import LSTMTemperaturePredictor
import os
import json


class ModelTrainer:
    """模型训练与优化类"""

    def __init__(self, model: LSTMTemperaturePredictor):
        """
        初始化训练器

        参数:
            model: LSTMTemperaturePredictor实例
        """
        self.model = model
        self.best_params = {}
        self.training_history = {}

    def train_single_model(self,
                           X_train: np.ndarray,
                           y_train: np.ndarray,
                           X_val: Optional[np.ndarray] = None,
                           y_val: Optional[np.ndarray] = None,
                           epochs: int = 100,
                           batch_size: int = 32,
                           early_stopping: bool = True,
                           patience: int = 10) -> Dict:
        """
        训练单个模型

        参数:
            X_train: 训练集输入
            y_train: 训练集目标
            X_val: 验证集输入
            y_val: 验证集目标
            epochs: 最大训练轮数
            batch_size: 批次大小
            early_stopping: 是否使用早停
            patience: 早停耐心值

        返回:
            训练结果
        """
        history = self.model.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=epochs,
            batch_size=batch_size,
            early_stopping=early_stopping,
            patience=patience
        )

        self.training_history = history

        result = {
            'history': history,
            'final_loss': history['loss'][-1],
            'final_mae': history['mae'][-1]
        }

        if 'val_loss' in history:
            result['final_val_loss'] = history['val_loss'][-1]
            result['final_val_mae'] = history['val_mae'][-1]

        return result

    def hyperparameter_tuning(self,
                              X_train: np.ndarray,
                              y_train: np.ndarray,
                              X_val: np.ndarray,
                              y_val: np.ndarray,
                              param_grid: Dict[str, List],
                              epochs: int = 100,
                              batch_size: int = 32,
                              metric: str = 'val_loss') -> Dict:
        """
        简单网格搜索超参数调优

        参数:
            X_train: 训练集输入
            y_train: 训练集目标
            X_val: 验证集输入
            y_val: 验证集目标
            param_grid: 参数网格字典
            epochs: 训练轮数
            batch_size: 批次大小
            metric: 优化指标 ('val_loss', 'val_mae')

        返回:
            最佳参数和结果
        """
        from itertools import product

        print("开始超参数调优...")

        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())

        best_score = float('inf')
        best_params = None
        results = []

        for combination in product(*param_values):
            params = dict(zip(param_names, combination))
            print(f"\n测试参数: {params}")

            lstm_units = params.get('lstm_units', [64, 32])
            dropout_rate = params.get('dropout_rate', 0.2)
            bidirectional = params.get('bidirectional', False)
            learning_rate = params.get('learning_rate', 0.001)

            self.model.build_model(
                lstm_units=lstm_units,
                dropout_rate=dropout_rate,
                bidirectional=bidirectional,
                learning_rate=learning_rate
            )

            history = self.model.train(
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                epochs=epochs,
                batch_size=batch_size,
                early_stopping=True,
                patience=10,
                verbose=0
            )

            final_score = history[metric][-1]
            results.append({
                'params': params,
                'score': final_score,
                'epochs_trained': len(history['loss'])
            })

            print(f"  结果: {metric} = {final_score:.6f}")

            if final_score < best_score:
                best_score = final_score
                best_params = params.copy()
                print(f"  ✓ 发现更好的参数组合!")

        print(f"\n超参数调优完成!")
        print(f"最佳参数: {best_params}")
        print(f"最佳得分: {best_score:.6f}")

        self.best_params = best_params

        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': results
        }

    def evaluate_model(self,
                       X_test: np.ndarray,
                       y_test: np.ndarray,
                       scaler=None,
                       inverse_transform: bool = False) -> Dict:
        """
        评估模型性能

        参数:
            X_test: 测试集输入
            y_test: 测试集目标
            scaler: 缩放器，用于反归一化
            inverse_transform: 是否反归一化后再计算指标

        返回:
            评估指标字典
        """
        y_pred = self.model.predict(X_test)

        if inverse_transform and scaler is not None:
            y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            y_pred_original = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
        else:
            y_test_original = y_test.flatten()
            y_pred_original = y_pred.flatten()

        mse = mean_squared_error(y_test_original, y_pred_original)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test_original, y_pred_original)
        r2 = r2_score(y_test_original, y_pred_original)

        mape = self._calculate_mape(y_test_original, y_pred_original)

        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape
        }

        print("\n模型评估结果:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.6f}")

        return metrics

    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算平均绝对百分比误差 (MAPE)

        参数:
            y_true: 真实值
            y_pred: 预测值

        返回:
            MAPE值
        """
        y_true, y_pred = np.array(y_true), np.array(y_pred)

        mask = y_true != 0
        if not np.any(mask):
            return 0.0

        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        return mape

    def cross_validate(self,
                       X: np.ndarray,
                       y: np.ndarray,
                       n_splits: int = 5,
                       epochs: int = 100,
                       batch_size: int = 32) -> Dict:
        """
        时间序列交叉验证

        参数:
            X: 输入数据
            y: 目标数据
            n_splits: 折数
            epochs: 训练轮数
            batch_size: 批次大小

        返回:
            交叉验证结果
        """
        print(f"\n开始时间序列交叉验证 (n_splits={n_splits})...")

        fold_size = len(X) // (n_splits + 1)
        results = []

        for i in range(n_splits):
            train_end = fold_size * (i + 1)
            test_start = train_end
            test_end = test_start + fold_size

            if test_end > len(X):
                test_end = len(X)

            X_train_fold = X[:train_end]
            y_train_fold = y[:train_end]
            X_test_fold = X[test_start:test_end]
            y_test_fold = y[test_start:test_end]

            print(f"\n第 {i+1}/{n_splits} 折:")
            print(f"  训练集: 0-{train_end-1}")
            print(f"  测试集: {test_start}-{test_end-1}")

            self.model.build_model(
                lstm_units=self.model.model_config.get('lstm_units', [64, 32]),
                dropout_rate=self.model.model_config.get('dropout_rate', 0.2),
                bidirectional=self.model.model_config.get('bidirectional', False),
                learning_rate=self.model.model_config.get('learning_rate', 0.001)
            )

            history = self.model.train(
                X_train=X_train_fold,
                y_train=y_train_fold,
                epochs=epochs,
                batch_size=batch_size,
                early_stopping=True,
                patience=10,
                verbose=0
            )

            metrics = self.evaluate_model(X_test_fold, y_test_fold)
            metrics['fold'] = i + 1
            metrics['epochs_trained'] = len(history['loss'])
            results.append(metrics)

        print("\n交叉验证完成!")

        summary = {
            'fold_results': results,
            'mean_MSE': np.mean([r['MSE'] for r in results]),
            'mean_RMSE': np.mean([r['RMSE'] for r in results]),
            'mean_MAE': np.mean([r['MAE'] for r in results]),
            'mean_R2': np.mean([r['R2'] for r in results]),
            'mean_MAPE': np.mean([r['MAPE'] for r in results]),
            'std_MSE': np.std([r['MSE'] for r in results]),
            'std_RMSE': np.std([r['RMSE'] for r in results]),
            'std_MAE': np.std([r['MAE'] for r in results])
        }

        print("\n交叉验证汇总:")
        print(f"  平均 MSE: {summary['mean_MSE']:.6f} (±{summary['std_MSE']:.6f})")
        print(f"  平均 RMSE: {summary['mean_RMSE']:.6f} (±{summary['std_RMSE']:.6f})")
        print(f"  平均 MAE: {summary['mean_MAE']:.6f} (±{summary['std_MAE']:.6f})")
        print(f"  平均 R2: {summary['mean_R2']:.6f}")
        print(f"  平均 MAPE: {summary['mean_MAPE']:.4f}%")

        return summary

    def save_training_results(self, filepath: str, metrics: Dict, history: Dict = None):
        """
        保存训练结果

        参数:
            filepath: 保存路径
            metrics: 评估指标
            history: 训练历史
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        results = {
            'metrics': metrics,
            'model_info': self.model.get_model_info()
        }

        if history is not None:
            results['training_history'] = {
                'loss': history.get('loss', []),
                'mae': history.get('mae', []),
                'val_loss': history.get('val_loss', []),
                'val_mae': history.get('val_mae', [])
            }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"训练结果已保存到: {filepath}")
