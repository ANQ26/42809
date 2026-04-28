import argparse
import sys
import os
from datetime import datetime
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


def run_gui_mode():
    """运行GUI模式"""
    from gui_interface import run_gui
    print("启动LSTM天气温度预测系统 - GUI模式...")
    run_gui()


def run_cli_demo():
    """运行命令行演示模式"""
    print("="*70)
    print("LSTM天气温度预测系统 - 命令行演示模式")
    print("="*70)

    print("\n正在初始化各模块...")

    from sample_data_generator import get_default_locations, generate_multiple_locations
    from data_processor import DataProcessor
    from lstm_model import LSTMTemperaturePredictor
    from model_trainer import ModelTrainer
    from predictor import TemperaturePredictor

    print("\n【1/6】生成示例数据...")
    locations = get_default_locations()[:2]
    start_date = datetime(2021, 1, 1)

    data_dict = generate_multiple_locations(
        locations=locations,
        start_date=start_date,
        days=730,
        save_dir='data_demo'
    )

    print("\n【2/6】数据处理...")
    data_processor = DataProcessor()

    seq_length = 30
    pred_length = 1
    train_ratio = 0.8

    processed_data = {}
    for name, df in data_dict.items():
        print(f"\n处理 {name} 的数据...")
        processed = data_processor.prepare_full_pipeline(
            df, name,
            temp_column='temperature',
            seq_length=seq_length,
            pred_length=pred_length,
            train_ratio=train_ratio
        )
        processed_data[name] = processed

    first_location = list(processed_data.keys())[0]
    data = processed_data[first_location]

    print(f"\n【3/6】构建LSTM模型...")
    model = LSTMTemperaturePredictor(
        seq_length=seq_length,
        pred_length=pred_length,
        n_features=1
    )

    model.build_model(
        lstm_units=[64, 32],
        dropout_rate=0.2,
        bidirectional=False,
        learning_rate=0.001
    )

    model.summary()

    print("\n【4/6】训练模型...")
    trainer = ModelTrainer(model)

    split_idx = int(len(data['X_train']) * 0.85)
    X_train_part = data['X_train'][:split_idx]
    y_train_part = data['y_train'][:split_idx]
    X_val_part = data['X_train'][split_idx:]
    y_val_part = data['y_train'][split_idx:]

    history = trainer.train_single_model(
        X_train=X_train_part,
        y_train=y_train_part,
        X_val=X_val_part,
        y_val=y_val_part,
        epochs=50,
        batch_size=32,
        early_stopping=True,
        patience=10
    )

    print("\n【5/6】模型预测与评估...")
    predictor = TemperaturePredictor(model, data_processor)

    pred_result = predictor.predict_test_set(
        X_test=data['X_test'],
        y_test=data['y_test'],
        location_name=first_location
    )

    metrics = predictor.evaluate_predictions(first_location)

    print("\n【6/6】未来温度预测...")
    last_sequence = data['X_test'][-1]
    future_result = predictor.predict_future_days(
        last_sequence=last_sequence,
        location_name=first_location,
        future_days=7,
        step_by_step=True
    )

    print("\n" + "="*70)
    print("演示完成！")
    print("="*70)

    print(f"\n【{first_location}】预测结果摘要:")
    print(f"  测试集样本数: {len(data['X_test'])}")
    print(f"  RMSE: {metrics['RMSE']:.4f}")
    print(f"  MAE: {metrics['MAE']:.4f}")
    print(f"  R²: {metrics['R2']:.4f}")
    print(f"  MAPE: {metrics['MAPE']:.2f}%")

    print("\n建议:")
    print("  1. 运行 'python main.py --gui' 启动图形界面进行完整操作")
    print("  2. 运行 'python sample_data_generator.py' 生成更多示例数据")
    print("  3. 调整模型参数以获得更好的预测效果")

    return metrics


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='LSTM天气温度预测系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  python main.py                    启动GUI界面
  python main.py --gui              启动GUI界面
  python main.py --demo             运行命令行演示
  python main.py --generate-data    生成示例数据
        '''
    )

    parser.add_argument('--gui', action='store_true', help='启动GUI界面（默认）')
    parser.add_argument('--demo', action='store_true', help='运行命令行演示')
    parser.add_argument('--generate-data', action='store_true', help='生成示例数据')

    args = parser.parse_args()

    if args.generate_data:
        print("生成示例数据...")
        from sample_data_generator import get_default_locations, generate_multiple_locations
        from datetime import datetime

        locations = get_default_locations()
        generate_multiple_locations(
            locations=locations,
            start_date=datetime(2021, 1, 1),
            days=1095,
            save_dir='data'
        )
        return

    if args.demo:
        run_cli_demo()
        return

    run_gui_mode()


if __name__ == "__main__":
    main()
