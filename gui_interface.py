import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import os
from datetime import datetime
from typing import List, Dict, Optional

from data_processor import DataProcessor
from lstm_model import LSTMTemperaturePredictor
from model_trainer import ModelTrainer
from predictor import TemperaturePredictor


class LSTMWeatherGUI:
    """LSTM天气预测交互界面"""

    def __init__(self, root):
        self.root = root
        self.root.title("LSTM天气温度预测系统")
        self.root.geometry("900x700")
        self.root.resizable(True, True)

        self.data_processor = DataProcessor()
        self.model = None
        self.trainer = None
        self.predictor = None
        self.processed_data = {}
        self.current_location = None

        self._create_widgets()

    def _create_widgets(self):
        """创建界面组件"""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=10, pady=10)

        self._create_data_tab()
        self._create_model_tab()
        self._create_training_tab()
        self._create_prediction_tab()
        self._create_results_tab()

        self.status_var = tk.StringVar()
        self.status_var.set("就绪")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief='sunken')
        status_bar.pack(side='bottom', fill='x')

    def _create_data_tab(self):
        """创建数据处理标签页"""
        data_frame = ttk.Frame(self.notebook)
        self.notebook.add(data_frame, text="数据处理")

        load_frame = ttk.LabelFrame(data_frame, text="数据导入", padding=10)
        load_frame.pack(fill='x', padx=10, pady=5)

        ttk.Button(load_frame, text="选择数据文件", command=self._load_data_files).pack(side='left', padx=5)

        self.file_listbox = tk.Listbox(load_frame, height=3)
        self.file_listbox.pack(side='left', fill='x', expand=True, padx=5)

        params_frame = ttk.LabelFrame(data_frame, text="数据处理参数", padding=10)
        params_frame.pack(fill='x', padx=10, pady=5)

        row1 = ttk.Frame(params_frame)
        row1.pack(fill='x', pady=5)

        ttk.Label(row1, text="温度列名:").pack(side='left', padx=5)
        self.temp_column_var = tk.StringVar(value='temperature')
        ttk.Entry(row1, textvariable=self.temp_column_var, width=15).pack(side='left', padx=5)

        ttk.Label(row1, text="日期列名:").pack(side='left', padx=5)
        self.date_column_var = tk.StringVar(value='date')
        ttk.Entry(row1, textvariable=self.date_column_var, width=15).pack(side='left', padx=5)

        row2 = ttk.Frame(params_frame)
        row2.pack(fill='x', pady=5)

        ttk.Label(row2, text="序列长度(天):").pack(side='left', padx=5)
        self.seq_length_var = tk.IntVar(value=30)
        ttk.Spinbox(row2, from_=7, to=90, textvariable=self.seq_length_var, width=10).pack(side='left', padx=5)

        ttk.Label(row2, text="预测长度(天):").pack(side='left', padx=5)
        self.pred_length_var = tk.IntVar(value=1)
        ttk.Spinbox(row2, from_=1, to=30, textvariable=self.pred_length_var, width=10).pack(side='left', padx=5)

        ttk.Label(row2, text="训练集比例:").pack(side='left', padx=5)
        self.train_ratio_var = tk.DoubleVar(value=0.8)
        ttk.Spinbox(row2, from_=0.5, to=0.95, increment=0.05, textvariable=self.train_ratio_var, width=10).pack(side='left', padx=5)

        ttk.Button(params_frame, text="开始数据处理", command=self._process_data).pack(pady=10)

        preview_frame = ttk.LabelFrame(data_frame, text="数据预览", padding=10)
        preview_frame.pack(fill='both', expand=True, padx=10, pady=5)

        self.data_text = tk.Text(preview_frame, height=15)
        self.data_text.pack(fill='both', expand=True)

    def _create_model_tab(self):
        """创建模型构建标签页"""
        model_frame = ttk.Frame(self.notebook)
        self.notebook.add(model_frame, text="模型构建")

        config_frame = ttk.LabelFrame(model_frame, text="LSTM模型配置", padding=10)
        config_frame.pack(fill='x', padx=10, pady=5)

        row1 = ttk.Frame(config_frame)
        row1.pack(fill='x', pady=5)

        ttk.Label(row1, text="LSTM层神经元数:").pack(side='left', padx=5)
        self.lstm_units_var = tk.StringVar(value='64,32')
        ttk.Entry(row1, textvariable=self.lstm_units_var, width=15).pack(side='left', padx=5)
        ttk.Label(row1, text="(用逗号分隔多层)").pack(side='left', padx=2)

        row2 = ttk.Frame(config_frame)
        row2.pack(fill='x', pady=5)

        ttk.Label(row2, text="Dropout率:").pack(side='left', padx=5)
        self.dropout_var = tk.DoubleVar(value=0.2)
        ttk.Spinbox(row2, from_=0.0, to=0.5, increment=0.1, textvariable=self.dropout_var, width=10).pack(side='left', padx=5)

        ttk.Label(row2, text="学习率:").pack(side='left', padx=5)
        self.lr_var = tk.DoubleVar(value=0.001)
        ttk.Entry(row2, textvariable=self.lr_var, width=10).pack(side='left', padx=5)

        self.bidirectional_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(config_frame, text="使用双向LSTM", variable=self.bidirectional_var).pack(anchor='w', pady=5)

        ttk.Button(config_frame, text="构建模型", command=self._build_model).pack(pady=10)

        model_info_frame = ttk.LabelFrame(model_frame, text="模型信息", padding=10)
        model_info_frame.pack(fill='both', expand=True, padx=10, pady=5)

        self.model_text = tk.Text(model_info_frame, height=15)
        self.model_text.pack(fill='both', expand=True)

        load_save_frame = ttk.Frame(model_frame)
        load_save_frame.pack(fill='x', padx=10, pady=5)

        ttk.Button(load_save_frame, text="加载模型", command=self._load_saved_model).pack(side='left', padx=5)
        ttk.Button(load_save_frame, text="保存模型", command=self._save_current_model).pack(side='left', padx=5)

    def _create_training_tab(self):
        """创建训练标签页"""
        train_frame = ttk.Frame(self.notebook)
        self.notebook.add(train_frame, text="模型训练")

        params_frame = ttk.LabelFrame(train_frame, text="训练参数", padding=10)
        params_frame.pack(fill='x', padx=10, pady=5)

        row1 = ttk.Frame(params_frame)
        row1.pack(fill='x', pady=5)

        ttk.Label(row1, text="最大轮数:").pack(side='left', padx=5)
        self.epochs_var = tk.IntVar(value=100)
        ttk.Spinbox(row1, from_=10, to=500, textvariable=self.epochs_var, width=10).pack(side='left', padx=5)

        ttk.Label(row1, text="批次大小:").pack(side='left', padx=5)
        self.batch_size_var = tk.IntVar(value=32)
        ttk.Spinbox(row1, from_=8, to=256, textvariable=self.batch_size_var, width=10).pack(side='left', padx=5)

        self.early_stopping_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(params_frame, text="启用早停", variable=self.early_stopping_var).pack(anchor='w', pady=5)

        row2 = ttk.Frame(params_frame)
        row2.pack(fill='x', pady=5)

        ttk.Label(row2, text="早停耐心值:").pack(side='left', padx=5)
        self.patience_var = tk.IntVar(value=10)
        ttk.Spinbox(row2, from_=3, to=50, textvariable=self.patience_var, width=10).pack(side='left', padx=5)

        ttk.Button(params_frame, text="开始训练", command=self._train_model).pack(pady=10)

        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(train_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill='x', padx=10, pady=5)

        log_frame = ttk.LabelFrame(train_frame, text="训练日志", padding=10)
        log_frame.pack(fill='both', expand=True, padx=10, pady=5)

        self.train_log = tk.Text(log_frame, height=15)
        self.train_log.pack(fill='both', expand=True)

    def _create_prediction_tab(self):
        """创建预测标签页"""
        pred_frame = ttk.Frame(self.notebook)
        self.notebook.add(pred_frame, text="预测分析")

        location_frame = ttk.LabelFrame(pred_frame, text="选择地点", padding=10)
        location_frame.pack(fill='x', padx=10, pady=5)

        self.location_combo = ttk.Combobox(location_frame, state='readonly', width=30)
        self.location_combo.pack(side='left', padx=5)
        ttk.Button(location_frame, text="刷新列表", command=self._refresh_locations).pack(side='left', padx=5)

        future_frame = ttk.LabelFrame(pred_frame, text="未来预测设置", padding=10)
        future_frame.pack(fill='x', padx=10, pady=5)

        row1 = ttk.Frame(future_frame)
        row1.pack(fill='x', pady=5)

        ttk.Label(row1, text="预测未来天数:").pack(side='left', padx=5)
        self.future_days_var = tk.IntVar(value=7)
        ttk.Spinbox(row1, from_=1, to=30, textvariable=self.future_days_var, width=10).pack(side='left', padx=5)

        self.step_by_step_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(future_frame, text="逐步预测(推荐)", variable=self.step_by_step_var).pack(anchor='w', pady=5)

        btn_frame = ttk.Frame(pred_frame)
        btn_frame.pack(fill='x', padx=10, pady=5)

        ttk.Button(btn_frame, text="测试集预测", command=self._predict_test_set).pack(side='left', padx=5)
        ttk.Button(btn_frame, text="未来预测", command=self._predict_future).pack(side='left', padx=5)
        ttk.Button(btn_frame, text="评估模型", command=self._evaluate_model).pack(side='left', padx=5)

        result_frame = ttk.LabelFrame(pred_frame, text="预测结果", padding=10)
        result_frame.pack(fill='both', expand=True, padx=10, pady=5)

        self.pred_text = tk.Text(result_frame, height=15)
        self.pred_text.pack(fill='both', expand=True)

    def _create_results_tab(self):
        """创建结果展示标签页"""
        result_frame = ttk.Frame(self.notebook)
        self.notebook.add(result_frame, text="结果展示")

        btn_frame = ttk.Frame(result_frame)
        btn_frame.pack(fill='x', padx=10, pady=10)

        ttk.Button(btn_frame, text="显示预测对比图", command=self._plot_predictions).pack(side='left', padx=5)
        ttk.Button(btn_frame, text="显示训练历史图", command=self._plot_training_history).pack(side='left', padx=5)
        ttk.Button(btn_frame, text="显示未来预测图", command=self._plot_future_predictions).pack(side='left', padx=5)
        ttk.Button(btn_frame, text="导出结果", command=self._export_results).pack(side='left', padx=5)

        summary_frame = ttk.LabelFrame(result_frame, text="结果摘要", padding=10)
        summary_frame.pack(fill='both', expand=True, padx=10, pady=5)

        self.summary_text = tk.Text(summary_frame, height=20)
        self.summary_text.pack(fill='both', expand=True)

    def _update_status(self, message):
        """更新状态条"""
        self.status_var.set(message)
        self.root.update()

    def _load_data_files(self):
        """加载数据文件"""
        files = filedialog.askopenfilenames(
            title="选择数据文件",
            filetypes=[("CSV文件", "*.csv"), ("Excel文件", "*.xlsx *.xls"), ("所有文件", "*.*")]
        )

        if files:
            self.file_listbox.delete(0, tk.END)
            for f in files:
                self.file_listbox.insert(tk.END, f)
            self._update_status(f"已选择 {len(files)} 个文件")

    def _process_data(self):
        """处理数据"""
        files = self.file_listbox.get(0, tk.END)
        if not files:
            messagebox.showwarning("警告", "请先选择数据文件")
            return

        try:
            self._update_status("正在处理数据...")
            self.data_text.delete(1.0, tk.END)

            temp_column = self.temp_column_var.get()
            date_column = self.date_column_var.get()
            seq_length = self.seq_length_var.get()
            pred_length = self.pred_length_var.get()
            train_ratio = self.train_ratio_var.get()

            location_names = []
            for i, file_path in enumerate(files):
                loc_name = f"地点_{i+1}_{os.path.basename(file_path).split('.')[0]}"
                location_names.append(loc_name)

            self.data_processor.load_data(list(files), location_names)

            for name in location_names:
                df = self.data_processor.raw_data[name]
                processed = self.data_processor.prepare_full_pipeline(
                    df, name,
                    temp_column=temp_column,
                    seq_length=seq_length,
                    pred_length=pred_length,
                    train_ratio=train_ratio
                )
                self.processed_data[name] = processed

                info = f"\n{'='*50}\n"
                info += f"【{name}】数据处理完成\n"
                info += f"{'='*50}\n"
                info += f"原始数据形状: {df.shape}\n"
                info += f"训练集样本数: {processed['X_train'].shape[0]}\n"
                info += f"测试集样本数: {processed['X_test'].shape[0]}\n"
                info += f"输入形状: {processed['X_train'].shape}\n"
                info += f"输出形状: {processed['y_train'].shape}\n"

                self.data_text.insert(tk.END, info)

            self._update_status("数据处理完成")
            messagebox.showinfo("成功", "数据处理完成")

        except Exception as e:
            self._update_status(f"错误: {str(e)}")
            messagebox.showerror("错误", f"数据处理失败: {str(e)}")

    def _build_model(self):
        """构建模型"""
        try:
            self._update_status("正在构建模型...")

            seq_length = self.seq_length_var.get()
            pred_length = self.pred_length_var.get()

            lstm_units_str = self.lstm_units_var.get()
            lstm_units = [int(x.strip()) for x in lstm_units_str.split(',')]
            dropout = self.dropout_var.get()
            lr = self.lr_var.get()
            bidirectional = self.bidirectional_var.get()

            self.model = LSTMTemperaturePredictor(
                seq_length=seq_length,
                pred_length=pred_length,
                n_features=1
            )

            self.model.build_model(
                lstm_units=lstm_units,
                dropout_rate=dropout,
                bidirectional=bidirectional,
                learning_rate=lr
            )

            self.trainer = ModelTrainer(self.model)
            self.predictor = TemperaturePredictor(self.model, self.data_processor)

            self.model_text.delete(1.0, tk.END)
            info = "模型构建成功！\n\n"
            info += f"LSTM单元: {lstm_units}\n"
            info += f"Dropout率: {dropout}\n"
            info += f"学习率: {lr}\n"
            info += f"双向LSTM: {bidirectional}\n\n"
            info += "模型结构:\n"

            import io
            import sys
            old_stdout = sys.stdout
            sys.stdout = buffer = io.StringIO()
            self.model.summary()
            sys.stdout = old_stdout
            info += buffer.getvalue()

            self.model_text.insert(tk.END, info)
            self._update_status("模型构建完成")
            messagebox.showinfo("成功", "模型构建完成")

        except Exception as e:
            self._update_status(f"错误: {str(e)}")
            messagebox.showerror("错误", f"模型构建失败: {str(e)}")

    def _train_model(self):
        """训练模型"""
        if self.model is None:
            messagebox.showwarning("警告", "请先构建模型")
            return

        if not self.processed_data:
            messagebox.showwarning("警告", "请先处理数据")
            return

        try:
            self._update_status("正在训练模型...")
            self.train_log.delete(1.0, tk.END)

            location = self.location_combo.get()
            if not location and self.processed_data:
                location = list(self.processed_data.keys())[0]

            if location not in self.processed_data:
                messagebox.showwarning("警告", "请选择有效的地点")
                return

            data = self.processed_data[location]
            epochs = self.epochs_var.get()
            batch_size = self.batch_size_var.get()
            early_stopping = self.early_stopping_var.get()
            patience = self.patience_var.get()

            split_idx = int(len(data['X']) * 0.7)
            X_train_part = data['X_train'][:split_idx] if split_idx < len(data['X_train']) else data['X_train']
            y_train_part = data['y_train'][:split_idx] if split_idx < len(data['y_train']) else data['y_train']
            X_val_part = data['X_train'][split_idx:]
            y_val_part = data['y_train'][split_idx:]

            class TextRedirector:
                def __init__(self, text_widget):
                    self.text_widget = text_widget

                def write(self, text):
                    self.text_widget.insert(tk.END, text)
                    self.text_widget.see(tk.END)

            import sys
            old_stdout = sys.stdout
            sys.stdout = TextRedirector(self.train_log)

            history = self.trainer.train_single_model(
                X_train=data['X_train'],
                y_train=data['y_train'],
                X_val=X_val_part if len(X_val_part) > 0 else None,
                y_val=y_val_part if len(y_val_part) > 0 else None,
                epochs=epochs,
                batch_size=batch_size,
                early_stopping=early_stopping,
                patience=patience
            )

            sys.stdout = old_stdout

            final_loss = history['history']['loss'][-1]
            self.train_log.insert(tk.END, f"\n{'='*50}\n")
            self.train_log.insert(tk.END, f"训练完成！\n")
            self.train_log.insert(tk.END, f"最终训练损失: {final_loss:.6f}\n")

            if 'val_loss' in history['history']:
                self.train_log.insert(tk.END, f"最终验证损失: {history['history']['val_loss'][-1]:.6f}\n")

            self._update_status("模型训练完成")
            messagebox.showinfo("成功", "模型训练完成")

        except Exception as e:
            self._update_status(f"错误: {str(e)}")
            messagebox.showerror("错误", f"训练失败: {str(e)}")

    def _predict_test_set(self):
        """预测测试集"""
        if self.predictor is None:
            messagebox.showwarning("警告", "请先构建并训练模型")
            return

        location = self.location_combo.get()
        if not location or location not in self.processed_data:
            messagebox.showwarning("警告", "请选择有效的地点")
            return

        try:
            self._update_status("正在进行测试集预测...")

            data = self.processed_data[location]
            result = self.predictor.predict_test_set(
                X_test=data['X_test'],
                y_test=data['y_test'],
                location_name=location
            )

            metrics = self.predictor.evaluate_predictions(location)

            self.pred_text.delete(1.0, tk.END)
            self.pred_text.insert(tk.END, "测试集预测完成！\n\n")
            self.pred_text.insert(tk.END, "评估指标:\n")
            for metric, value in metrics.items():
                self.pred_text.insert(tk.END, f"  {metric}: {value:.6f}\n")

            self.pred_text.insert(tk.END, "\n部分预测结果:\n")
            for i in range(min(10, len(result['y_test_original']))):
                true_val = result['y_test_original'][i]
                pred_val = result['y_pred_original'][i]
                error = true_val - pred_val
                self.pred_text.insert(tk.END,
                    f"  样本{i+1}: 真实={true_val:.2f}°C, 预测={pred_val:.2f}°C, 误差={error:.2f}°C\n")

            self._update_status("测试集预测完成")

        except Exception as e:
            self._update_status(f"错误: {str(e)}")
            messagebox.showerror("错误", f"预测失败: {str(e)}")

    def _predict_future(self):
        """预测未来"""
        if self.predictor is None:
            messagebox.showwarning("警告", "请先构建并训练模型")
            return

        location = self.location_combo.get()
        if not location or location not in self.processed_data:
            messagebox.showwarning("警告", "请选择有效的地点")
            return

        try:
            self._update_status("正在进行未来预测...")

            data = self.processed_data[location]
            future_days = self.future_days_var.get()
            step_by_step = self.step_by_step_var.get()

            last_sequence = data['X_test'][-1] if len(data['X_test']) > 0 else data['X'][-1]

            result = self.predictor.predict_future_days(
                last_sequence=last_sequence,
                location_name=location,
                future_days=future_days,
                step_by_step=step_by_step
            )

            self.pred_text.delete(1.0, tk.END)
            self.pred_text.insert(tk.END, f"未来{future_days}天温度预测:\n\n")

            for date, temp in zip(result['dates'], result['predictions_original']):
                self.pred_text.insert(tk.END,
                    f"  {date.strftime('%Y-%m-%d')}: {temp:.2f}°C\n")

            self._update_status("未来预测完成")

        except Exception as e:
            self._update_status(f"错误: {str(e)}")
            messagebox.showerror("错误", f"未来预测失败: {str(e)}")

    def _evaluate_model(self):
        """评估模型"""
        location = self.location_combo.get()
        if not location:
            try:
                metrics = self.predictor.evaluate_predictions(location)
                report = self.predictor.get_summary_report(location)

                self.summary_text.delete(1.0, tk.END)
                self.summary_text.insert(tk.END, report)

                self._update_status("模型评估完成")
            except Exception as e:
                messagebox.showerror("错误", f"评估失败: {str(e)}")

    def _refresh_locations(self):
        """刷新地点列表"""
        locations = list(self.processed_data.keys())
        self.location_combo['values'] = locations
        if locations:
            self.location_combo.set(locations[0])

    def _plot_predictions(self):
        """绘制预测图"""
        location = self.location_combo.get()
        if location and location in self.predictor.predictions:
            try:
                self.predictor.plot_predictions(location, show=True)
            except Exception as e:
                messagebox.showerror("错误", f"绘图失败: {str(e)}")
        else:
            messagebox.showwarning("警告", "请先进行测试集预测")

    def _plot_training_history(self):
        """绘制训练历史"""
        if self.model and self.model.history:
            try:
                self.predictor.plot_training_history(self.model.history.history, show=True)
            except Exception as e:
                messagebox.showerror("错误", f"绘图失败: {str(e)}")
        else:
            messagebox.showwarning("警告", "请先训练模型")

    def _plot_future_predictions(self):
        """绘制未来预测图"""
        location = self.location_combo.get()
        future_key = f'{location}_future' if location else None

        if future_key and future_key in self.predictor.predictions:
            try:
                self.predictor.plot_future_predictions(location, show=True)
            except Exception as e:
                messagebox.showerror("错误", f"绘图失败: {str(e)}")
        else:
            messagebox.showwarning("警告", "请先进行未来预测")

    def _export_results(self):
        """导出结果"""
        location = self.location_combo.get()
        if location and location in self.predictor.predictions:
            save_path = filedialog.asksaveasfilename(
                title="保存结果",
                defaultextension=".csv",
                filetypes=[("CSV文件", "*.csv"), ("Excel文件", "*.xlsx")]
            )
            if save_path:
                try:
                    self.predictor.export_predictions_to_csv(location, save_path)
                    messagebox.showinfo("成功", f"结果已导出到: {save_path}")
                except Exception as e:
                    messagebox.showerror("错误", f"导出失败: {str(e)}")
        else:
            messagebox.showwarning("警告", "没有可导出的预测结果")

    def _load_saved_model(self):
        """加载已保存的模型"""
        file_path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[("Keras模型", "*.keras *.h5"), ("所有文件", "*.*")]
        )
        if file_path:
            try:
                seq_length = self.seq_length_var.get()
                pred_length = self.pred_length_var.get()

                self.model = LSTMTemperaturePredictor(
                    seq_length=seq_length,
                    pred_length=pred_length,
                    n_features=1
                )
                self.model.load_model(file_path)

                self.trainer = ModelTrainer(self.model)
                self.predictor = TemperaturePredictor(self.model, self.data_processor)

                self.model_text.delete(1.0, tk.END)
                self.model_text.insert(tk.END, f"模型已从 {file_path} 加载\n")

                self._update_status("模型加载完成")
                messagebox.showinfo("成功", "模型加载完成")

            except Exception as e:
                messagebox.showerror("错误", f"模型加载失败: {str(e)}")

    def _save_current_model(self):
        """保存当前模型"""
        if self.model is None:
            messagebox.showwarning("警告", "没有可保存的模型")
            return

        save_path = filedialog.asksaveasfilename(
            title="保存模型",
            defaultextension=".keras",
            filetypes=[("Keras模型", "*.keras")]
        )
        if save_path:
            try:
                self.model.save_model(save_path)
                messagebox.showinfo("成功", f"模型已保存到: {save_path}")
            except Exception as e:
                messagebox.showerror("错误", f"模型保存失败: {str(e)}")


def run_gui():
    """启动GUI界面"""
    root = tk.Tk()
    app = LSTMWeatherGUI(root)
    root.mainloop()


if __name__ == "__main__":
    run_gui()
