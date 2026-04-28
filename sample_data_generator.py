import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os
from typing import Dict, List


def generate_weather_data(location_name: str,
                           start_date: datetime,
                           days: int = 1095,
                           base_temp: float = 15.0,
                           temp_amplitude: float = 15.0,
                           noise_level: float = 2.0,
                           missing_rate: float = 0.02,
                           anomaly_rate: float = 0.01) -> pd.DataFrame:
    """
    生成模拟气象温度数据

    参数:
        location_name: 地点名称
        start_date: 开始日期
        days: 生成天数
        base_temp: 基础温度
        temp_amplitude: 温度季节性波动幅度
        noise_level: 噪声水平
        missing_rate: 缺失值比例
        anomaly_rate: 异常值比例

    返回:
        包含日期、温度等信息的数据框
    """
    dates = [start_date + timedelta(days=i) for i in range(days)]

    day_of_year = np.array([d.timetuple().tm_yday for d in dates])
    seasonal_temp = base_temp + temp_amplitude * np.sin(2 * np.pi * (day_of_year - 80) / 365)

    trend = np.linspace(0, 1.5, days)

    noise = np.random.normal(0, noise_level, days)

    temperatures = seasonal_temp + trend + noise

    num_missing = int(days * missing_rate)
    if num_missing > 0:
        missing_indices = np.random.choice(days, num_missing, replace=False)
        temperatures[missing_indices] = np.nan

    num_anomalies = int(days * anomaly_rate)
    if num_anomalies > 0:
        anomaly_indices = np.random.choice(days, num_anomalies, replace=False)
        for idx in anomaly_indices:
            if not np.isnan(temperatures[idx]):
                temperatures[idx] += np.random.choice([-1, 1]) * np.random.uniform(8, 15)

    df = pd.DataFrame({
        'date': dates,
        'temperature': temperatures,
        'location': location_name,
        'day_of_year': day_of_year
    })

    return df


def generate_multiple_locations(locations: List[Dict],
                                 start_date: datetime = None,
                                 days: int = 1095,
                                 save_dir: str = 'data') -> Dict[str, pd.DataFrame]:
    """
    生成多个地点的气象数据

    参数:
        locations: 地点配置列表，每个元素是包含name, base_temp, temp_amplitude等的字典
        start_date: 开始日期
        days: 生成天数
        save_dir: 保存目录

    返回:
        包含所有地点数据的字典
    """
    if start_date is None:
        start_date = datetime(2021, 1, 1)

    os.makedirs(save_dir, exist_ok=True)

    all_data = {}

    for loc_config in locations:
        loc_name = loc_config.get('name', 'Unknown')
        base_temp = loc_config.get('base_temp', 15.0)
        temp_amplitude = loc_config.get('temp_amplitude', 15.0)
        noise_level = loc_config.get('noise_level', 2.0)

        print(f"正在生成 {loc_name} 的数据...")

        df = generate_weather_data(
            location_name=loc_name,
            start_date=start_date,
            days=days,
            base_temp=base_temp,
            temp_amplitude=temp_amplitude,
            noise_level=noise_level
        )

        all_data[loc_name] = df

        save_path = os.path.join(save_dir, f'{loc_name}_weather_data.csv')
        df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"  已保存到: {save_path}")

    print(f"\n共生成 {len(all_data)} 个地点的气象数据")
    return all_data


def get_default_locations() -> List[Dict]:
    """
    获取默认的地点配置

    返回:
        地点配置列表
    """
    return [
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


if __name__ == "__main__":
    print("="*60)
    print("气象数据生成器")
    print("="*60)

    locations = get_default_locations()

    print("\n将为以下地点生成数据:")
    for loc in locations:
        print(f"  - {loc['name']}: 基础温度 {loc['base_temp']}°C, 季节性波动 {loc['temp_amplitude']}°C")

    print("\n正在生成数据...")

    data = generate_multiple_locations(
        locations=locations,
        start_date=datetime(2021, 1, 1),
        days=1095,
        save_dir='data'
    )

    print("\n数据统计:")
    for name, df in data.items():
        print(f"\n{name}:")
        print(f"  数据条数: {len(df)}")
        print(f"  日期范围: {df['date'].min()} 到 {df['date'].max()}")
        print(f"  温度范围: {df['temperature'].min():.2f} ~ {df['temperature'].max():.2f} °C")
        print(f"  平均温度: {df['temperature'].mean():.2f} °C")
        print(f"  缺失值数量: {df['temperature'].isnull().sum()}")

    print("\n" + "="*60)
    print("数据生成完成！")
    print("="*60)
