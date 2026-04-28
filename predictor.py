import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
from typing import Dict, List, Tuple, Optional
import os
from datetime import datetime, timedelta


class TemperaturePredictor:
    """温度预测与结果展示类"""

    def __init__(self, model, data_processor):
        """
        初始化预测器

        参数:
            model: LSTMTemperaturePredictor实例
            data_processor: DataProcessor实例
        """
        self.model = model
        self.data_processor = data_processor
        self.predictions = {}
        self.evaluation_results = {}

    def predict_test_set(self,
                         X_test: np.ndarray,
                         y_test: np.ndarray,
                         location_name: str,
                         dates: Optional[pd.Series] = None) -> Dict:
        """
        对测试集进行预测

        参数:
            X_test: 测试集输入
            y_test: 测试集真实值
            location_name: 地点名称
            dates: 日期序列

        返回:
            预测结果字典
        """
        print(f"\n开始预测 {location_name} 的测试集...")

        y_pred_normalized = self.model.predict(X_test)

        scaler = self.data_processor.scalers.get(location_name)
        if scaler is not None:
            y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            y_pred_original = scaler.inverse_transform(y_pred_normalized.reshape(-1, 1)).flatten()
        else:
            y_test_original = y_test.flatten()
            y_pred_original = y_pred_normalized.flatten()

        result = {
            'y_test_normalized': y_test.flatten(),
            'y_pred_normalized': y_pred_normalized.flatten(),
            'y_test_original': y_test_original,
            'y_pred_original': y_pred_original,
            'dates': dates
        }

        self.predictions[location_name] = result

        print("预测完成!")
        return result

    def predict_future_days(self,
                            last_sequence: np.ndarray,
                            location_name: str,
                            future_days: int = 7,
                            start_date: Optional[datetime] = None,
                            step_by_step: bool = True) -> Dict:
        """
        预测未来几天的温度

        参数:
            last_sequence: 最新的序列数据
            location_name: 地点名称
            future_days: 预测天数
            start_date: 开始日期
            step_by_step: 是否逐步预测

        返回:
            未来预测结果
        """
        print(f"\n开始预测 {location_name} 未来 {future_days} 天的温度...")

        pred_normalized = self.model.predict_future(
            last_sequence=last_sequence,
            future_steps=future_days,
            step_by_step=step_by_step
        )

        scaler = self.data_processor.scalers.get(location_name)
        if scaler is not None:
            pred_original = scaler.inverse_transform(pred_normalized.reshape(-1, 1)).flatten()
        else:
            pred_original = pred_normalized

        if start_date is None:
            start_date = datetime.now()

        future_dates = [start_date + timedelta(days=i) for i in range(future_days)]

        result = {
            'predictions_normalized': pred_normalized,
            'predictions_original': pred_original,
            'dates': future_dates,
            'future_days': future_days
        }

        if f'{location_name}_future' not in self.predictions:
            self.predictions[f'{location_name}_future'] = []
        self.predictions[f'{location_name}_future'].append(result)

        print("\n未来温度预测结果:")
        for date, temp in zip(future_dates, pred_original):
            print(f"  {date.strftime('%Y-%m-%d')}: {temp:.2f}°C")

        return result

    def evaluate_predictions(self,
                             location_name: str) -> Dict:
        """
        评估预测结果

        参数:
            location_name: 地点名称

        返回:
            评估指标字典
        """
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

        if location_name not in self.predictions:
            raise ValueError(f"未找到 {location_name} 的预测结果")

        pred_data = self.predictions[location_name]
        y_true = pred_data['y_test_original']
        y_pred = pred_data['y_pred_original']

        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        mape = self._calculate_mape(y_true, y_pred)

        metrics = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape
        }

        self.evaluation_results[location_name] = metrics

        print(f"\n{location_name} 预测评估结果:")
        print(f"  MSE (均方误差): {mse:.4f}")
        print(f"  RMSE (均方根误差): {rmse:.4f}")
        print(f"  MAE (平均绝对误差): {mae:.4f}")
        print(f"  R² (决定系数): {r2:.4f}")
        print(f"  MAPE (平均绝对百分比误差): {mape:.2f}%")

        return metrics

    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算平均绝对百分比误差
        """
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        mask = y_true != 0
        if not np.any(mask):
            return 0.0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    def plot_predictions(self,
                         location_name: str,
                         save_path: Optional[str] = None,
                         show: bool = True,
                         figsize: Tuple[int, int] = (14, 7)):
        """
        绘制预测结果对比图

        参数:
            location_name: 地点名称
            save_path: 保存路径
            show: 是否显示图表
            figsize: 图表大小
        """
        if location_name not in self.predictions:
            raise ValueError(f"未找到 {location_name} 的预测结果")

        pred_data = self.predictions[location_name]
        y_true = pred_data['y_test_original']
        y_pred = pred_data['y_pred_original']

        fig, axes = plt.subplots(2, 1, figsize=figsize)

        ax1 = axes[0]
        indices = range(len(y_true))
        ax1.plot(indices, y_true, 'b-', label='真实值', linewidth=1.5)
        ax1.plot(indices, y_pred, 'r-', label='预测值', linewidth=1.5, alpha=0.8)
        ax1.set_title(f'{location_name} - 温度预测结果对比', fontsize=14, fontweight='bold')
        ax1.set_xlabel('样本索引', fontsize=12)
        ax1.set_ylabel('温度 (°C)', fontsize=12)
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)

        ax2 = axes[1]
        ax2.scatter(y_true, y_pred, alpha=0.5, s=20, c='blue')
        min_val = min(min(y_true), min(y_pred))
        max_val = max(max(y_true), max(y_pred))
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想预测线')
        ax2.set_title(f'{location_name} - 预测值 vs 真实值', fontsize=14, fontweight='bold')
        ax2.set_xlabel('真实温度 (°C)', fontsize=12)
        ax2.set_ylabel('预测温度 (°C)', fontsize=12)
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')

        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_training_history(self,
                              history: Dict,
                              save_path: Optional[str] = None,
                              show: bool = True,
                              figsize: Tuple[int, int] = (12, 5)):
        """
        绘制训练历史图

        参数:
            history: 训练历史字典
            save_path: 保存路径
            show: 是否显示
            figsize: 图表大小
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        ax1 = axes[0]
        ax1.plot(history['loss'], 'b-', label='训练损失', linewidth=1.5)
        if 'val_loss' in history:
            ax1.plot(history['val_loss'], 'r-', label='验证损失', linewidth=1.5)
        ax1.set_title('训练过程 - 损失变化', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('MSE Loss', fontsize=12)
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)

        ax2 = axes[1]
        ax2.plot(history['mae'], 'b-', label='训练 MAE', linewidth=1.5)
        if 'val_mae' in history:
            ax2.plot(history['val_mae'], 'r-', label='验证 MAE', linewidth=1.5)
        ax2.set_title('训练过程 - 平均绝对误差', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('MAE', fontsize=12)
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"训练历史图已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def plot_future_predictions(self,
                                 location_name: str,
                                 historical_data: Optional[np.ndarray] = None,
                                 historical_dates: Optional[List] = None,
                                 save_path: Optional[str] = None,
                                 show: bool = True,
                                 figsize: Tuple[int, int] = (14, 6)):
        """
        绘制未来预测结果图

        参数:
            location_name: 地点名称
            historical_data: 历史数据
            historical_dates: 历史日期
            save_path: 保存路径
            show: 是否显示
            figsize: 图表大小
        """
        future_key = f'{location_name}_future'
        if future_key not in self.predictions:
            raise ValueError(f"未找到 {location_name} 的未来预测结果")

        future_predictions = self.predictions[future_key][-1]
        pred_temps = future_predictions['predictions_original']
        pred_dates = future_predictions['dates']

        fig, ax = plt.subplots(figsize=figsize)

        if historical_data is not None and historical_dates is not None:
            ax.plot(historical_dates, historical_data, 'b-', label='历史数据', linewidth=1.5, alpha=0.7)

        ax.plot(pred_dates, pred_temps, 'r-o', label='预测值', linewidth=2, markersize=6)

        for date, temp in zip(pred_dates, pred_temps):
            ax.annotate(f'{temp:.1f}°C',
                        (date, temp),
                        textcoords="offset points",
                        xytext=(0, 10),
                        ha='center',
                        fontsize=10,
                        bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

        ax.set_title(f'{location_name} - 未来温度预测', fontsize=14, fontweight='bold')
        ax.set_xlabel('日期', fontsize=12)
        ax.set_ylabel('温度 (°C)', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        date_form = DateFormatter("%m-%d")
        ax.xaxis.set_major_formatter(date_form)
        plt.xticks(rotation=45)

        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"未来预测图已保存到: {save_path}")

        if show:
            plt.show()
        else:
            plt.close()

    def export_predictions_to_csv(self,
                                   location_name: str,
                                   save_path: str,
                                   include_metrics: bool = True):
        """
        导出预测结果到CSV文件

        参数:
            location_name: 地点名称
            save_path: 保存路径
            include_metrics: 是否包含评估指标
        """
        if location_name not in self.predictions:
            raise ValueError(f"未找到 {location_name} 的预测结果")

        pred_data = self.predictions[location_name]

        df = pd.DataFrame({
            'index': range(len(pred_data['y_test_original'])),
            '真实温度': pred_data['y_test_original'],
            '预测温度': pred_data['y_pred_original'],
            '误差': pred_data['y_test_original'] - pred_data['y_pred_original']
        })

        if pred_data['dates'] is not None:
            df['日期'] = pred_data['dates'][-len(df):].reset_index(drop=True)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        if include_metrics and location_name in self.evaluation_results:
            metrics = self.evaluation_results[location_name]
            metrics_df = pd.DataFrame({
                '指标': list(metrics.keys()),
                '值': list(metrics.values())
            })

            with pd.ExcelWriter(save_path.replace('.csv', '.xlsx')) as writer:
                df.to_excel(writer, sheet_name='预测结果', index=False)
                metrics_df.to_excel(writer, sheet_name='评估指标', index=False)
            print(f"预测结果已保存到: {save_path.replace('.csv', '.xlsx')}")
        else:
            df.to_csv(save_path, index=False, encoding='utf-8-sig')
            print(f"预测结果已保存到: {save_path}")

    def get_summary_report(self, location_name: str) -> str:
        """
        生成预测结果摘要报告

        参数:
            location_name: 地点名称

        返回:
            摘要报告字符串
        """
        if location_name not in self.predictions:
            return f"未找到 {location_name} 的预测结果"

        pred_data = self.predictions[location_name]
        y_true = pred_data['y_test_original']
        y_pred = pred_data['y_pred_original']

        report = f"\n{'='*60}\n"
        report += f"{'温度预测结果摘要报告':^60}\n"
        report += f"{'='*60}\n\n"

        report += f"【地点】{location_name}\n\n"

        report += f"【数据统计】\n"
        report += f"  - 样本数量: {len(y_true)}\n"
        report += f"  - 真实温度范围: {min(y_true):.2f} ~ {max(y_true):.2f} °C\n"
        report += f"  - 预测温度范围: {min(y_pred):.2f} ~ {max(y_pred):.2f} °C\n\n"

        if location_name in self.evaluation_results:
            metrics = self.evaluation_results[location_name]
            report += f"【评估指标】\n"
            report += f"  - 均方误差 (MSE): {metrics['MSE']:.4f}\n"
            report += f"  - 均方根误差 (RMSE): {metrics['RMSE']:.4f}\n"
            report += f"  - 平均绝对误差 (MAE): {metrics['MAE']:.4f}\n"
            report += f"  - 决定系数 (R²): {metrics['R2']:.4f}\n"
            report += f"  - 平均绝对百分比误差 (MAPE): {metrics['MAPE']:.2f}%\n\n"

        errors = y_true - y_pred
        report += f"【误差分析】\n"
        report += f"  - 平均误差: {np.mean(errors):.4f} °C\n"
        report += f"  - 最大正误差: {max(errors):.4f} °C\n"
        report += f"  - 最大负误差: {min(errors):.4f} °C\n"
        report += f"  - 误差标准差: {np.std(errors):.4f}\n\n"

        report += f"{'='*60}\n"

        return report
