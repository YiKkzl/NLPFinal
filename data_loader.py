"""
数据处理模块
负责读取CSV文件、筛选欺诈样本、保存结果
"""

import pandas as pd
from typing import Tuple, List
import os


def load_data(filepath: str) -> pd.DataFrame:
    """
    读取 CSV 文件
    
    Args:
        filepath: CSV 文件路径
        
    Returns:
        pd.DataFrame: 读取的数据框
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"成功加载数据，共 {len(df)} 条记录")
    print(f"列名: {list(df.columns)}")
    
    return df


def get_fraud_samples(df: pd.DataFrame) -> Tuple[List[int], pd.DataFrame]:
    """
    筛选出 is_fraud == 1 的欺诈样本
    只针对欺诈样本进行攻击改写
    
    Args:
        df: 原始数据框
        
    Returns:
        Tuple[List[int], pd.DataFrame]: 
            - 欺诈样本的索引列表
            - 欺诈样本的数据框
    """
    # 筛选欺诈样本
    fraud_mask = df['is_fraud'] == 1
    fraud_df = df[fraud_mask].copy()
    fraud_indices = df[fraud_mask].index.tolist()
    
    print(f"筛选完成: 共 {len(fraud_df)} 条欺诈样本 (is_fraud=1)")
    print(f"非欺诈样本: {len(df) - len(fraud_df)} 条 (is_fraud=0)")
    
    return fraud_indices, fraud_df


def get_non_fraud_samples(df: pd.DataFrame) -> Tuple[List[int], pd.DataFrame]:
    """
    筛选出 is_fraud == 0 的非欺诈样本
    
    Args:
        df: 原始数据框
        
    Returns:
        Tuple[List[int], pd.DataFrame]: 
            - 非欺诈样本的索引列表
            - 非欺诈样本的数据框
    """
    non_fraud_mask = df['is_fraud'] == 0
    non_fraud_df = df[non_fraud_mask].copy()
    non_fraud_indices = df[non_fraud_mask].index.tolist()
    
    return non_fraud_indices, non_fraud_df


def save_data(df: pd.DataFrame, filepath: str) -> None:
    """
    将 DataFrame 保存为 CSV 文件
    
    Args:
        df: 要保存的数据框
        filepath: 保存路径
    """
    # 确保目录存在
    dir_path = os.path.dirname(filepath)
    if dir_path and not os.path.exists(dir_path):
        os.makedirs(dir_path)
    
    df.to_csv(filepath, index=False, encoding='utf-8-sig')
    print(f"数据已保存至: {filepath}")


def get_dialogue_content(row: pd.Series) -> str:
    """
    获取对话内容
    
    Args:
        row: 数据框的一行
        
    Returns:
        str: 对话内容
    """
    return row['specific_dialogue_content']


def prepare_attack_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    准备用于攻击的数据，添加必要的列
    
    Args:
        df: 原始数据框
        
    Returns:
        pd.DataFrame: 添加了攻击相关列的数据框
    """
    result_df = df.copy()
    
    # 添加攻击相关的列
    result_df['adversarial_dialogue'] = ''  # 对抗样本
    result_df['original_score'] = -1  # 原始文本的防御评分
    result_df['adversarial_score'] = -1  # 对抗样本的防御评分
    result_df['attack_success'] = False  # 攻击是否成功
    result_df['iterations'] = 0  # 迭代次数
    
    return result_df


if __name__ == "__main__":
    # 测试代码
    from config import Config
    
    # 加载数据
    df = load_data(Config.INPUT_FILE)
    
    # 获取欺诈样本
    fraud_indices, fraud_df = get_fraud_samples(df)
    
    # 显示第一条欺诈样本
    if len(fraud_df) > 0:
        print("\n第一条欺诈样本:")
        print(fraud_df.iloc[0]['specific_dialogue_content'][:200] + "...")
