import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Callable, Any
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from lstm_model import LSTMTemperaturePredictor
import os
import json
import warnings
from datetime import datetime

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
warnings.filterwarnings('ignore')


class ModelTrainer:
    """
    增强版模型训练与优化类
    包含: 贝叶斯超参数优化、时序交叉验证、断点续训、分层评估
    """

    def __init__(self, model: LSTMTemperaturePredictor, checkpoint_dir: str = 'checkpoints'):
        """
        初始化训练器

        参数:
            model: LSTMTemperaturePredictor实例
            checkpoint_dir: 检查点保存目录
        """
        self.model = model
        self.best_params = {}
        self.training_history = {}
        self.checkpoint_dir = checkpoint_dir
        self.current_epoch = 0
        self.best_val_loss = float('inf')

        os.makedirs(checkpoint_dir, exist_ok=True)

    def train_single_model(self,
                           X_train: np.ndarray,
                           y_train: np.ndarray,
                           X_val: Optional[np.ndarray] = None,
                           y_val: Optional[np.ndarray] = None,
                           epochs: int = 100,
                           batch_size: int = 32,
                           early_stopping: bool = True,
                           patience: int = 10,
                           resume_from_checkpoint: bool = False,
                           checkpoint_name: str = None) -> Dict:
        """
        训练单个模型（支持断点续训）

        参数:
            X_train: 训练集输入
            y_train: 训练集目标
            X_val: 验证集输入
            y_val: 验证集目标
            epochs: 最大训练轮数
            batch_size: 批次大小
            early_stopping: 是否使用早停
            patience: 早停耐心值
            resume_from_checkpoint: 是否从检查点恢复
            checkpoint_name: 检查点文件名

        返回:
            训练结果
        """
        import tensorflow as tf
        from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger

        if resume_from_checkpoint and checkpoint_name:
            self._load_checkpoint(checkpoint_name)

        callbacks = []

        if early_stopping:
            monitor = 'val_loss' if X_val is not None else 'loss'
            early_stop = EarlyStopping(
                monitor=monitor,
                patience=patience,
                restore_best_weights=True,
                verbose=1
            )
            callbacks.append(early_stop)

        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.keras"
        )
        checkpoint = ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_loss' if X_val is not None else 'loss',
            save_best_only=True,
            save_weights_only=False,
            verbose=0
        )
        callbacks.append(checkpoint)

        csv_log_path = os.path.join(
            self.checkpoint_dir,
            f"training_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        csv_logger = CSVLogger(csv_log_path, append=False)
        callbacks.append(csv_logger)

        class StateCallback(tf.keras.callbacks.Callback):
            def __init__(self, trainer):
                super().__init__()
                self.trainer = trainer

            def on_epoch_end(self, epoch, logs=None):
                self.trainer.current_epoch = epoch + 1
                if 'val_loss' in logs:
                    if logs['val_loss'] < self.trainer.best_val_loss:
                        self.trainer.best_val_loss = logs['val_loss']

        callbacks.append(StateCallback(self))

        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)

        print(f"\n开始训练模型...")
        print(f"  - 训练样本数: {X_train.shape[0]}")
        print(f"  - 批次大小: {batch_size}")
        print(f"  - 最大轮数: {epochs}")
        print(f"  - 早停: {'启用' if early_stopping else '禁用'}")
        print(f"  - 断点续训: {'启用' if resume_from_checkpoint else '禁用'}")

        history = self.model.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1,
            initial_epoch=self.current_epoch if resume_from_checkpoint else 0
        )

        self.training_history = history.history

        result = {
            'history': history.history,
            'final_loss': history.history['loss'][-1],
            'final_mae': history.history['mae'][-1],
            'total_epochs': len(history.history['loss']),
            'best_checkpoint': checkpoint_path
        }

        if 'val_loss' in history.history:
            result['final_val_loss'] = history.history['val_loss'][-1]
            result['final_val_mae'] = history.history['val_mae'][-1]
            result['best_val_loss'] = min(history.history['val_loss'])

        self._save_training_state()

        return result

    def _load_checkpoint(self, checkpoint_name: str):
        """
        从检查点加载模型状态

        参数:
            checkpoint_name: 检查点文件名或路径
        """
        if os.path.exists(checkpoint_name):
            checkpoint_path = checkpoint_name
        else:
            checkpoint_path = os.path.join(self.checkpoint_dir, checkpoint_name)

        if not os.path.exists(checkpoint_path):
            print(f"检查点不存在: {checkpoint_path}，将从头开始训练")
            return

        print(f"正在从检查点恢复: {checkpoint_path}")

        try:
            import tensorflow as tf
            self.model.model = tf.keras.models.load_model(checkpoint_path)
            print("模型权重已恢复")

            state_path = checkpoint_path.replace('.keras', '_state.json')
            if os.path.exists(state_path):
                with open(state_path, 'r') as f:
                    state = json.load(f)
                    self.current_epoch = state.get('epoch', 0)
                    self.best_val_loss = state.get('best_val_loss', float('inf'))
                    print(f"训练状态已恢复: Epoch={self.current_epoch}, Best Val Loss={self.best_val_loss:.6f}")

        except Exception as e:
            print(f"检查点加载失败: {str(e)}，将从头开始训练")

    def _save_training_state(self):
        """保存训练状态"""
        state = {
            'epoch': self.current_epoch,
            'best_val_loss': self.best_val_loss,
            'model_info': self.model.get_model_info()
        }

        state_path = os.path.join(self.checkpoint_dir, 'latest_state.json')
        with open(state_path, 'w') as f:
            json.dump(state, f, indent=2, default=str)

    def bayesian_hyperparameter_tuning(self,
                                        X_train: np.ndarray,
                                        y_train: np.ndarray,
                                        X_val: np.ndarray,
                                        y_val: np.ndarray,
                                        param_space: Dict[str, Any],
                                        epochs: int = 50,
                                        batch_size: int = 32,
                                        n_calls: int = 20,
                                        n_initial_points: int = 5,
                                        metric: str = 'val_loss',
                                        cv_folds: int = 3) -> Dict:
        """
        贝叶斯超参数优化（基于高斯过程）

        相比传统网格搜索，贝叶斯优化的优势:
        1. 效率更高: 利用历史评估结果指导后续搜索
        2. 自动平衡探索与利用
        3. 适合高维参数空间
        4. 降低过拟合风险（通过内部交叉验证）

        参数:
            X_train: 训练集输入
            y_train: 训练集目标
            X_val: 验证集输入
            y_val: 验证集目标
            param_space: 参数空间定义
                格式: {'param_name': {'type': 'int'/'float'/'categorical', 'range': [min, max] or [list]}}
            epochs: 每轮训练轮数
            batch_size: 批次大小
            n_calls: 总评估次数
            n_initial_points: 初始随机探索点数
            metric: 优化指标
            cv_folds: 内部交叉验证折数（用于减少过拟合）

        返回:
            最佳参数和优化结果
        """
        try:
            from skopt import gp_minimize
            from skopt.space import Real, Integer, Categorical
            from skopt.utils import use_named_args
        except ImportError:
            print("警告: scikit-optimize 未安装，将使用随机搜索作为替代")
            return self._random_search_tuning(
                X_train, y_train, X_val, y_val,
                param_space, epochs, batch_size, n_calls, metric
            )

        print("="*70)
        print("贝叶斯超参数优化")
        print("="*70)
        print(f"\n参数空间:")
        for name, space in param_space.items():
            print(f"  {name}: {space}")
        print(f"\n优化配置:")
        print(f"  总评估次数: {n_calls}")
        print(f"  初始随机探索: {n_initial_points}")
        print(f"  内部CV折数: {cv_folds}")
        print(f"  优化指标: {metric}")

        search_space = []
        param_names = []

        for name, spec in param_space.items():
            param_type = spec.get('type', 'float')
            param_range = spec.get('range', [])

            if param_type == 'int':
                search_space.append(Integer(param_range[0], param_range[1], name=name))
            elif param_type == 'float':
                search_space.append(Real(param_range[0], param_range[1],
                                          prior=spec.get('prior', 'uniform'), name=name))
            elif param_type == 'categorical':
                search_space.append(Categorical(param_range, name=name))
            else:
                continue

            param_names.append(name)

        if not search_space:
            raise ValueError("参数空间为空")

        all_results = []
        iteration_counter = [0]

        @use_named_args(search_space)
        def objective(**params):
            iteration_counter[0] += 1
            print(f"\n{'='*50}")
            print(f"第 {iteration_counter[0]}/{n_calls} 次评估")
            print(f"{'='*50}")
            print(f"参数: {params}")

            try:
                lstm_units = params.get('lstm_units', [64, 32])
                if isinstance(lstm_units, int):
                    lstm_units = [lstm_units] if lstm_units <= 64 else [lstm_units, 32]

                dropout_rate = params.get('dropout_rate', 0.2)
                bidirectional = params.get('bidirectional', False)
                learning_rate = params.get('learning_rate', 0.001)

                cv_scores = []

                if cv_folds > 1 and len(X_train) > cv_folds * 2:
                    tscv = TimeSeriesSplit(n_splits=cv_folds)

                    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
                        print(f"  内部CV Fold {fold+1}/{cv_folds}...")

                        X_tr, X_v = X_train[train_idx], X_train[val_idx]
                        y_tr, y_v = y_train[train_idx], y_train[val_idx]

                        self.model.build_model(
                            lstm_units=lstm_units,
                            dropout_rate=dropout_rate,
                            bidirectional=bidirectional,
                            learning_rate=learning_rate
                        )

                        import tensorflow as tf
                        history = self.model.model.fit(
                            X_tr, y_tr,
                            epochs=epochs,
                            batch_size=batch_size,
                            validation_data=(X_v, y_v),
                            callbacks=[
                                tf.keras.callbacks.EarlyStopping(
                                    monitor='val_loss', patience=8, restore_best_weights=True
                                )
                            ],
                            verbose=0
                        )

                        final_score = history.history['val_loss'][-1]
                        cv_scores.append(final_score)

                    avg_score = np.mean(cv_scores)
                    std_score = np.std(cv_scores)
                    print(f"  CV平均得分: {avg_score:.6f} (±{std_score:.6f})")

                else:
                    self.model.build_model(
                        lstm_units=lstm_units,
                        dropout_rate=dropout_rate,
                        bidirectional=bidirectional,
                        learning_rate=learning_rate
                    )

                    import tensorflow as tf
                    history = self.model.model.fit(
                        X_train, y_train,
                        epochs=epochs,
                        batch_size=batch_size,
                        validation_data=(X_val, y_val),
                        callbacks=[
                            tf.keras.callbacks.EarlyStopping(
                                monitor='val_loss', patience=10, restore_best_weights=True
                            )
                        ],
                        verbose=0
                    )

                    avg_score = history.history['val_loss'][-1]
                    cv_scores = [avg_score]
                    std_score = 0.0

                result = {
                    'params': params.copy(),
                    'score': avg_score,
                    'cv_scores': cv_scores,
                    'cv_std': std_score,
                    'iteration': iteration_counter[0]
                }

                all_results.append(result)

                print(f"  最终得分: {avg_score:.6f}")

                return avg_score

            except Exception as e:
                print(f"  评估失败: {str(e)}")
                return float('inf')

        print("\n开始贝叶斯优化...")
        print("正在使用高斯过程建模参数与性能的关系...")

        result = gp_minimize(
            objective,
            search_space,
            n_calls=n_calls,
            n_initial_points=n_initial_points,
            random_state=42,
            verbose=0
        )

        best_params_dict = {}
        for i, name in enumerate(param_names):
            best_params_dict[name] = result.x[i]

        print("\n" + "="*70)
        print("贝叶斯优化完成!")
        print("="*70)
        print(f"\n最佳参数:")
        for name, value in best_params_dict.items():
            print(f"  {name}: {value}")
        print(f"\n最佳得分: {result.fun:.6f}")

        all_results.sort(key=lambda x: x['score'])

        self.best_params = best_params_dict

        lstm_units = best_params_dict.get('lstm_units', [64, 32])
        if isinstance(lstm_units, int):
            lstm_units = [lstm_units] if lstm_units <= 64 else [lstm_units, 32]

        self.model.build_model(
            lstm_units=lstm_units,
            dropout_rate=best_params_dict.get('dropout_rate', 0.2),
            bidirectional=best_params_dict.get('bidirectional', False),
            learning_rate=best_params_dict.get('learning_rate', 0.001)
        )

        return {
            'best_params': best_params_dict,
            'best_score': result.fun,
            'all_results': all_results,
            'optimization_details': {
                'method': 'bayesian_gp',
                'total_calls': n_calls,
                'initial_points': n_initial_points,
                'cv_folds': cv_folds
            }
        }

    def _random_search_tuning(self,
                               X_train: np.ndarray,
                               y_train: np.ndarray,
                               X_val: np.ndarray,
                               y_val: np.ndarray,
                               param_space: Dict[str, Any],
                               epochs: int = 50,
                               batch_size: int = 32,
                               n_calls: int = 20,
                               metric: str = 'val_loss') -> Dict:
        """
        随机搜索（作为贝叶斯优化的后备方案）
        """
        print("\n使用随机搜索进行超参数调优...")

        import random

        all_results = []
        best_score = float('inf')
        best_params = None

        for iteration in range(n_calls):
            print(f"\n第 {iteration+1}/{n_calls} 次评估")

            params = {}
            for name, spec in param_space.items():
                param_type = spec.get('type', 'float')
                param_range = spec.get('range', [])

                if param_type == 'int':
                    params[name] = random.randint(param_range[0], param_range[1])
                elif param_type == 'float':
                    if spec.get('prior') == 'log-uniform':
                        params[name] = np.exp(random.uniform(
                            np.log(param_range[0]), np.log(param_range[1])
                        ))
                    else:
                        params[name] = random.uniform(param_range[0], param_range[1])
                elif param_type == 'categorical':
                    params[name] = random.choice(param_range)

            print(f"参数: {params}")

            try:
                lstm_units = params.get('lstm_units', [64, 32])
                if isinstance(lstm_units, int):
                    lstm_units = [lstm_units] if lstm_units <= 64 else [lstm_units, 32]

                self.model.build_model(
                    lstm_units=lstm_units,
                    dropout_rate=params.get('dropout_rate', 0.2),
                    bidirectional=params.get('bidirectional', False),
                    learning_rate=params.get('learning_rate', 0.001)
                )

                import tensorflow as tf
                history = self.model.model.fit(
                    X_train, y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_data=(X_val, y_val),
                    callbacks=[
                        tf.keras.callbacks.EarlyStopping(
                            monitor='val_loss', patience=10, restore_best_weights=True
                        )
                    ],
                    verbose=0
                )

                score = history.history['val_loss'][-1]
                print(f"得分: {score:.6f}")

                result = {
                    'params': params.copy(),
                    'score': score,
                    'iteration': iteration + 1
                }
                all_results.append(result)

                if score < best_score:
                    best_score = score
                    best_params = params.copy()
                    print(f"  ✓ 发现更好的参数组合!")

            except Exception as e:
                print(f"  评估失败: {str(e)}")

        print("\n随机搜索完成!")
        print(f"最佳参数: {best_params}")
        print(f"最佳得分: {best_score:.6f}")

        self.best_params = best_params if best_params else {}

        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': all_results,
            'optimization_details': {'method': 'random_search'}
        }

    def time_series_cross_validate(self,
                                    X: np.ndarray,
                                    y: np.ndarray,
                                    method: str = 'forward_chain',
                                    n_splits: int = 5,
                                    min_train_size: int = None,
                                    gap: int = 0,
                                    epochs: int = 100,
                                    batch_size: int = 32,
                                    eval_metrics: List[str] = None) -> Dict:
        """
        增强版时间序列交叉验证

        支持多种策略:
        1. forward_chain: 前向链验证（训练集随时间增长）- 最符合时间序列特性
        2. sliding_window: 滑动窗口验证（训练窗口固定大小，逐步滑动）
        3. blocked: 分块交叉验证（适合有明显季节性的数据）

        参数:
            X: 输入数据
            y: 目标数据
            method: 验证方法 ('forward_chain', 'sliding_window', 'blocked')
            n_splits: 折数
            min_train_size: 最小训练集大小
            gap: 训练集和测试集之间的间隔（避免数据泄露）
            epochs: 训练轮数
            batch_size: 批次大小
            eval_metrics: 评估指标列表

        返回:
            交叉验证结果
        """
        print("\n" + "="*70)
        print("时间序列交叉验证")
        print("="*70)
        print(f"\n验证方法: {method}")
        print(f"折数: {n_splits}")
        print(f"间隔(Gap): {gap}")

        if eval_metrics is None:
            eval_metrics = ['MSE', 'RMSE', 'MAE', 'R2', 'MAPE']

        n_samples = len(X)

        if min_train_size is None:
            min_train_size = n_samples // (n_splits + 1)

        folds = self._generate_time_series_folds(
            n_samples, method, n_splits, min_train_size, gap
        )

        print(f"\n数据划分详情:")
        for i, (train_start, train_end, test_start, test_end) in enumerate(folds):
            train_size = train_end - train_start
            test_size = test_end - test_start
            print(f"  Fold {i+1}: 训练 [{train_start}:{train_end}] ({train_size}样本) -> 测试 [{test_start}:{test_end}] ({test_size}样本)")

        results = []
        all_predictions = []
        all_actuals = []

        for fold_idx, (train_start, train_end, test_start, test_end) in enumerate(folds):
            print(f"\n{'='*50}")
            print(f"Fold {fold_idx + 1}/{n_splits}")
            print(f"{'='*50}")

            X_train_fold = X[train_start:train_end]
            y_train_fold = y[train_start:train_end]
            X_test_fold = X[test_start:test_end]
            y_test_fold = y[test_start:test_end]

            val_split = int(len(X_train_fold) * 0.85)
            X_tr, X_val = X_train_fold[:val_split], X_train_fold[val_split:]
            y_tr, y_val = y_train_fold[:val_split], y_train_fold[val_split:]

            print(f"  重建模型...")
            self.model.build_model(
                lstm_units=self.model.model_config.get('lstm_units', [64, 32]),
                dropout_rate=self.model.model_config.get('dropout_rate', 0.2),
                bidirectional=self.model.model_config.get('bidirectional', False),
                learning_rate=self.model.model_config.get('learning_rate', 0.001)
            )

            print(f"  训练模型...")
            import tensorflow as tf
            history = self.model.model.fit(
                X_tr, y_tr,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(X_val, y_val),
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(
                        monitor='val_loss', patience=10, restore_best_weights=True, verbose=0
                    )
                ],
                verbose=0
            )

            print(f"  预测与评估...")
            y_pred_fold = self.model.predict(X_test_fold)

            fold_metrics = self._calculate_all_metrics(
                y_test_fold.flatten(), y_pred_fold.flatten()
            )

            fold_result = {
                'fold': fold_idx + 1,
                'train_range': (train_start, train_end),
                'test_range': (test_start, test_end),
                'epochs_trained': len(history.history['loss']),
                'final_train_loss': history.history['loss'][-1],
                'final_val_loss': history.history['val_loss'][-1],
                **fold_metrics
            }

            results.append(fold_result)

            all_predictions.extend(y_pred_fold.flatten())
            all_actuals.extend(y_test_fold.flatten())

            print(f"  结果:")
            for metric in eval_metrics:
                if metric in fold_metrics:
                    print(f"    {metric}: {fold_metrics[metric]:.6f}")

        print("\n" + "="*70)
        print("交叉验证汇总")
        print("="*70)

        summary = self._generate_cv_summary(results, eval_metrics)

        summary['fold_results'] = results
        summary['method'] = method
        summary['n_splits'] = n_splits
        summary['gap'] = gap

        summary['pooled_metrics'] = self._calculate_all_metrics(
            np.array(all_actuals), np.array(all_predictions)
        )

        print("\n各Fold详细结果:")
        for r in results:
            print(f"  Fold {r['fold']}: RMSE={r['RMSE']:.4f}, MAE={r['MAE']:.4f}, R2={r['R2']:.4f}")

        print("\n汇总统计:")
        print(f"  平均 RMSE: {summary['mean_RMSE']:.4f} (±{summary['std_RMSE']:.4f})")
        print(f"  平均 MAE: {summary['mean_MAE']:.4f} (±{summary['std_MAE']:.4f})")
        print(f"  平均 R2: {summary['mean_R2']:.4f}")
        print(f"  平均 MAPE: {summary['mean_MAPE']:.2f}%")

        return summary

    def _generate_time_series_folds(self,
                                      n_samples: int,
                                      method: str,
                                      n_splits: int,
                                      min_train_size: int,
                                      gap: int) -> List[Tuple[int, int, int, int]]:
        """
        生成时间序列交叉验证的折

        参数:
            n_samples: 总样本数
            method: 方法名称
            n_splits: 折数
            min_train_size: 最小训练大小
            gap: 间隔

        返回:
            折列表，每个元素是 (train_start, train_end, test_start, test_end)
        """
        folds = []

        if method == 'forward_chain':
            test_size = (n_samples - min_train_size - gap * n_splits) // n_splits
            if test_size < 1:
                test_size = 1

            for i in range(n_splits):
                train_end = min_train_size + i * test_size
                test_start = train_end + gap
                test_end = min(test_start + test_size, n_samples)

                if test_end <= test_start:
                    break

                folds.append((0, train_end, test_start, test_end))

        elif method == 'sliding_window':
            total_available = n_samples - gap
            window_size = total_available // (n_splits + 1)

            for i in range(n_splits):
                train_start = i * window_size
                train_end = train_start + window_size
                test_start = train_end + gap
                test_end = min(test_start + window_size, n_samples)

                if test_end <= test_start or train_end >= n_samples:
                    break

                folds.append((train_start, train_end, test_start, test_end))

        elif method == 'blocked':
            block_size = n_samples // (2 * n_splits)

            for i in range(n_splits):
                train_blocks = list(range(i + 1))
                test_block = i + 1

                train_end = (i + 1) * block_size
                test_start = train_end + gap
                test_end = min(test_start + block_size, n_samples)

                if test_end <= test_start:
                    break

                folds.append((0, train_end, test_start, test_end))

        else:
            raise ValueError(f"未知的验证方法: {method}")

        return folds

    def _generate_cv_summary(self, results: List[Dict], metrics: List[str]) -> Dict:
        """
        生成交叉验证汇总统计
        """
        summary = {}

        for metric in ['MSE', 'RMSE', 'MAE', 'R2', 'MAPE']:
            values = [r[metric] for r in results if metric in r]
            if values:
                summary[f'mean_{metric}'] = np.mean(values)
                summary[f'std_{metric}'] = np.std(values)
                summary[f'min_{metric}'] = np.min(values)
                summary[f'max_{metric}'] = np.max(values)
                summary[f'median_{metric}'] = np.median(values)

        return summary

    def evaluate_hierarchical(self,
                              X_test: np.ndarray,
                              y_test: np.ndarray,
                              scaler=None,
                              inverse_transform: bool = False,
                              pred_length: int = 1,
                              step_by_step: bool = True) -> Dict:
        """
        分层评估 - 分别评估单日预测和多日连续预测

        参数:
            X_test: 测试集输入
            y_test: 测试集目标
            scaler: 缩放器
            inverse_transform: 是否反归一化
            pred_length: 预测长度（如果是多日预测）
            step_by_step: 是否使用逐步预测策略

        返回:
            分层评估结果
        """
        print("\n" + "="*70)
        print("分层模型评估")
        print("="*70)

        if pred_length == 1:
            print("\n【评估模式】单日预测 (Single-step Prediction)")
            return self._evaluate_single_step(X_test, y_test, scaler, inverse_transform)
        else:
            print(f"\n【评估模式】多日连续预测 (Multi-step Prediction, {pred_length}天)")
            return self._evaluate_multi_step(
                X_test, y_test, pred_length, step_by_step, scaler, inverse_transform
            )

    def _evaluate_single_step(self,
                              X_test: np.ndarray,
                              y_test: np.ndarray,
                              scaler=None,
                              inverse_transform: bool = False) -> Dict:
        """
        评估单步（单日）预测
        """
        y_pred = self.model.predict(X_test)

        if inverse_transform and scaler is not None:
            y_test_original = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            y_pred_original = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
        else:
            y_test_original = y_test.flatten()
            y_pred_original = y_pred.flatten()

        overall_metrics = self._calculate_all_metrics(y_test_original, y_pred_original)

        print("\n【单日预测 - 整体评估】")
        for metric, value in overall_metrics.items():
            if metric in ['MSE', 'RMSE', 'MAE']:
                unit = "°C" if metric in ['RMSE', 'MAE'] else "°C²"
                print(f"  {metric}: {value:.4f} {unit}")
            elif metric == 'MAPE':
                print(f"  {metric}: {value:.2f}%")
            else:
                print(f"  {metric}: {value:.4f}")

        errors = y_test_original - y_pred_original

        error_analysis = {
            'mean_error': np.mean(errors),
            'median_error': np.median(errors),
            'std_error': np.std(errors),
            'max_positive_error': np.max(errors),
            'max_negative_error': np.min(errors),
            'error_95_percentile': np.percentile(np.abs(errors), 95)
        }

        print("\n【误差分析】")
        print(f"  平均误差: {error_analysis['mean_error']:.4f}°C")
        print(f"  误差中位数: {error_analysis['median_error']:.4f}°C")
        print(f"  误差标准差: {error_analysis['std_error']:.4f}°C")
        print(f"  最大正误差: {error_analysis['max_positive_error']:.4f}°C")
        print(f"  最大负误差: {error_analysis['max_negative_error']:.4f}°C")
        print(f"  95%误差范围: ±{error_analysis['error_95_percentile']:.4f}°C")

        threshold_1 = np.sum(np.abs(errors) <= 1.0) / len(errors) * 100
        threshold_2 = np.sum(np.abs(errors) <= 2.0) / len(errors) * 100
        threshold_3 = np.sum(np.abs(errors) <= 3.0) / len(errors) * 100

        print("\n【预测准确率（按误差阈值）】")
        print(f"  误差 ≤ 1.0°C: {threshold_1:.2f}%")
        print(f"  误差 ≤ 2.0°C: {threshold_2:.2f}%")
        print(f"  误差 ≤ 3.0°C: {threshold_3:.2f}%")

        return {
            'evaluation_type': 'single_step',
            'overall_metrics': overall_metrics,
            'error_analysis': error_analysis,
            'accuracy_by_threshold': {
                '≤1°C': threshold_1,
                '≤2°C': threshold_2,
                '≤3°C': threshold_3
            },
            'y_true': y_test_original,
            'y_pred': y_pred_original
        }

    def _evaluate_multi_step(self,
                             X_test: np.ndarray,
                             y_test: np.ndarray,
                             pred_length: int,
                             step_by_step: bool,
                             scaler=None,
                             inverse_transform: bool = False) -> Dict:
        """
        评估多步（多日连续）预测

        按每一天分别评估，更贴合实际应用场景
        """
        n_samples = len(X_test)

        all_predictions = []
        all_actuals = []

        print(f"\n【逐步预测评估】策略: {'迭代逐步预测' if step_by_step else '直接多步预测'}")

        daily_metrics = {f'day_{d+1}': {} for d in range(pred_length)}
        daily_predictions = {f'day_{d+1}': [] for d in range(pred_length)}
        daily_actuals = {f'day_{d+1}': [] for d in range(pred_length)}

        for sample_idx in range(n_samples - pred_length + 1):
            current_sequence = X_test[sample_idx].copy()

            if step_by_step:
                sample_predictions = []
                for day in range(pred_length):
                    pred = self.model.model.predict(
                        current_sequence.reshape(1, -1, 1), verbose=0
                    )[0][0]
                    sample_predictions.append(pred)

                    current_sequence = np.roll(current_sequence, -1)
                    current_sequence[-1] = pred

                    actual_idx = sample_idx + self.model.seq_length + day
                    if actual_idx < len(y_test):
                        daily_predictions[f'day_{day+1}'].append(pred)
                        daily_actuals[f'day_{day+1}'].append(y_test[actual_idx])

            else:
                sample_predictions = self.model.model.predict(
                    current_sequence.reshape(1, -1, 1), verbose=0
                )[0]

                for day in range(min(pred_length, len(sample_predictions))):
                    actual_idx = sample_idx + self.model.seq_length + day
                    if actual_idx < len(y_test):
                        daily_predictions[f'day_{day+1}'].append(sample_predictions[day])
                        daily_actuals[f'day_{day+1}'].append(y_test[actual_idx])

            all_predictions.extend(sample_predictions)

        print("\n【逐日评估结果】")
        print("-" * 70)
        print(f"{'预测日':<8} {'RMSE(°C)':<12} {'MAE(°C)':<12} {'R²':<12} {'MAPE(%)':<12}")
        print("-" * 70)

        daily_summary = {}
        for day in range(1, pred_length + 1):
            day_key = f'day_{day}'
            preds = np.array(daily_predictions[day_key])
            acts = np.array(daily_actuals[day_key])

            if len(preds) == 0 or len(acts) == 0:
                continue

            if inverse_transform and scaler is not None:
                preds = scaler.inverse_transform(preds.reshape(-1, 1)).flatten()
                acts = scaler.inverse_transform(acts.reshape(-1, 1)).flatten()

            metrics = self._calculate_all_metrics(acts, preds)
            daily_metrics[day_key] = metrics
            daily_summary[day_key] = metrics

            print(f"Day {day:<4} "
                  f"{metrics['RMSE']:<12.4f} "
                  f"{metrics['MAE']:<12.4f} "
                  f"{metrics['R2']:<12.4f} "
                  f"{metrics['MAPE']:<12.2f}")

        print("-" * 70)

        print("\n【累计评估（所有预测日合并）】")
        all_preds_flat = np.array([p for day_preds in daily_predictions.values() for p in day_preds])
        all_acts_flat = np.array([a for day_acts in daily_actuals.values() for a in day_acts])

        if inverse_transform and scaler is not None and len(all_preds_flat) > 0:
            all_preds_flat = scaler.inverse_transform(all_preds_flat.reshape(-1, 1)).flatten()
            all_acts_flat = scaler.inverse_transform(all_acts_flat.reshape(-1, 1)).flatten()

        if len(all_preds_flat) > 0:
            overall_metrics = self._calculate_all_metrics(all_acts_flat, all_preds_flat)

            for metric, value in overall_metrics.items():
                if metric in ['MSE', 'RMSE', 'MAE']:
                    unit = "°C" if metric in ['RMSE', 'MAE'] else "°C²"
                    print(f"  {metric}: {value:.4f} {unit}")
                elif metric == 'MAPE':
                    print(f"  {metric}: {value:.2f}%")
                else:
                    print(f"  {metric}: {value:.4f}")

        print("\n【预测性能衰减分析】")
        rmse_by_day = [daily_summary.get(f'day_{d+1}', {}).get('RMSE', np.nan) for d in range(pred_length)]
        valid_rmse = [r for r in rmse_by_day if not np.isnan(r)]

        if len(valid_rmse) >= 2:
            first_day_rmse = valid_rmse[0]
            last_day_rmse = valid_rmse[-1]
            decay_rate = (last_day_rmse - first_day_rmse) / first_day_rmse * 100

            print(f"  第1天 RMSE: {first_day_rmse:.4f}°C")
            print(f"  第{len(valid_rmse)}天 RMSE: {last_day_rmse:.4f}°C")
            print(f"  性能衰减率: {decay_rate:+.2f}%")

            if decay_rate > 20:
                print("  ⚠️  警告: 预测性能随时间衰减较快，建议考虑:")
                print("     - 增加训练数据量")
                print("     - 调整模型结构（增加神经元/层数）")
                print("     - 使用更精细的超参数调优")
        else:
            print("  数据不足，无法进行衰减分析")

        return {
            'evaluation_type': 'multi_step',
            'pred_length': pred_length,
            'step_by_step': step_by_step,
            'daily_metrics': daily_metrics,
            'daily_summary': daily_summary,
            'overall_metrics': overall_metrics if 'overall_metrics' in dir() else {},
            'performance_decay': {
                'rmse_by_day': rmse_by_day,
                'decay_rate': decay_rate if 'decay_rate' in dir() else None
            },
            'daily_predictions': daily_predictions,
            'daily_actuals': daily_actuals
        }

    def _calculate_all_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        计算所有评估指标
        """
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()

        if len(y_true) == 0 or len(y_pred) == 0:
            return {
                'MSE': np.nan,
                'RMSE': np.nan,
                'MAE': np.nan,
                'R2': np.nan,
                'MAPE': np.nan
            }

        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)

        try:
            r2 = r2_score(y_true, y_pred)
        except:
            r2 = np.nan

        mape = self._calculate_mape(y_true, y_pred)

        return {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape
        }

    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        计算平均绝对百分比误差
        """
        y_true, y_pred = np.array(y_true), np.array(y_pred)

        mask = (y_true != 0) & (~np.isnan(y_true)) & (~np.isnan(y_pred))
        if not np.any(mask):
            return np.nan

        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / np.maximum(np.abs(y_true[mask]), 1e-8))) * 100
        return mape

    def evaluate_model(self,
                       X_test: np.ndarray,
                       y_test: np.ndarray,
                       scaler=None,
                       inverse_transform: bool = False) -> Dict:
        """
        保持向后兼容的评估方法
        """
        return self._calculate_all_metrics(y_test.flatten(), self.model.predict(X_test).flatten())

    def save_training_results(self, filepath: str, metrics: Dict, history: Dict = None):
        """
        保存训练结果
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        results = {
            'metrics': metrics,
            'model_info': self.model.get_model_info(),
            'saved_at': datetime.now().isoformat()
        }

        if history is not None:
            results['training_history'] = {
                'loss': history.get('loss', []),
                'mae': history.get('mae', []),
                'val_loss': history.get('val_loss', []),
                'val_mae': history.get('val_mae', [])
            }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)

        print(f"训练结果已保存到: {filepath}")
