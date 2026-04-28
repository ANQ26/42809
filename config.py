"""
LSTM天气温度预测系统配置文件
"""

DATA_CONFIG = {
    'date_column': 'date',
    'temp_column': 'temperature',
    'location_column': 'location',

    'seq_length': 30,
    'pred_length': 1,

    'train_ratio': 0.8,

    'cleaning_method': 'interpolate',
    'outlier_method': 'iqr',
    'outlier_threshold': 1.5,

    'scaler_feature_range': (0, 1)
}

MODEL_CONFIG = {
    'lstm_units': [64, 32],
    'dropout_rate': 0.2,
    'bidirectional': False,
    'learning_rate': 0.001,
    'n_features': 1
}

TRAINING_CONFIG = {
    'epochs': 100,
    'batch_size': 32,
    'early_stopping': True,
    'patience': 10,
    'validation_split': 0.15,
    'verbose': 1
}

PREDICTION_CONFIG = {
    'future_days': 7,
    'step_by_step': True
}

LOCATION_CONFIG = {
    'default_locations': [
        {
            'name': '北京',
            'base_temp': 12.0,
            'temp_amplitude': 18.0,
            'noise_level': 2.5
        },
        {
            'name': '上海',
            'base_temp': 16.5,
            'temp_amplitude': 14.0,
            'noise_level': 2.0
        },
        {
            'name': '广州',
            'base_temp': 22.0,
            'temp_amplitude': 8.0,
            'noise_level': 1.5
        },
        {
            'name': '成都',
            'base_temp': 16.0,
            'temp_amplitude': 12.0,
            'noise_level': 1.8
        },
        {
            'name': '哈尔滨',
            'base_temp': 3.5,
            'temp_amplitude': 25.0,
            'noise_level': 3.0
        }
    ]
}

OUTPUT_CONFIG = {
    'model_dir': 'models',
    'result_dir': 'results',
    'data_dir': 'data',
    'figure_format': 'png',
    'figure_dpi': 300
}


def get_config(section: str = None) -> dict:
    """
    获取配置

    参数:
        section: 配置部分名称，为None时返回所有配置

    返回:
        配置字典
    """
    config_dict = {
        'data': DATA_CONFIG,
        'model': MODEL_CONFIG,
        'training': TRAINING_CONFIG,
        'prediction': PREDICTION_CONFIG,
        'location': LOCATION_CONFIG,
        'output': OUTPUT_CONFIG
    }

    if section:
        return config_dict.get(section, {})
    return config_dict


def update_config(section: str, updates: dict):
    """
    更新配置

    参数:
        section: 配置部分名称
        updates: 更新内容字典
    """
    config_map = {
        'data': DATA_CONFIG,
        'model': MODEL_CONFIG,
        'training': TRAINING_CONFIG,
        'prediction': PREDICTION_CONFIG,
        'location': LOCATION_CONFIG,
        'output': OUTPUT_CONFIG
    }

    if section in config_map:
        config_map[section].update(updates)
