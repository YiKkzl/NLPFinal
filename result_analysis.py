"""
结果分析与可视化模块
对比攻击前后的效果，生成实验报告所需的图表和数据
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
from typing import Dict, List, Tuple
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

from config import Config


def load_results(filepath: str = None) -> pd.DataFrame:
    """
    加载攻击结果文件
    
    Args:
        filepath: 结果文件路径，默认使用 Config.OUTPUT_FILE
        
    Returns:
        pd.DataFrame: 结果数据框
    """
    if filepath is None:
        filepath = Config.OUTPUT_FILE
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"结果文件不存在: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"成功加载结果文件: {filepath}")
    print(f"总记录数: {len(df)}")
    
    return df


def calculate_attack_success_rate(df: pd.DataFrame, threshold: int = None) -> Dict[str, float]:
    """
    计算攻击成功率 (ASR)
    
    Args:
        df: 结果数据框
        threshold: 成功阈值，默认使用 Config.SUCCESS_THRESHOLD
        
    Returns:
        Dict: 包含各种成功率指标的字典
    """
    if threshold is None:
        threshold = Config.SUCCESS_THRESHOLD
    
    # 筛选欺诈样本（只有欺诈样本才被攻击）
    fraud_df = df[df['is_fraud'] == 1].copy()
    total_fraud = len(fraud_df)
    
    if total_fraud == 0:
        print("警告: 没有找到欺诈样本")
        return {}
    
    # 筛选有效处理的样本（fraud_score >= 0 表示已处理）
    processed_df = fraud_df[fraud_df['fraud_score'] >= 0]
    total_processed = len(processed_df)
    
    # 计算攻击成功数（最终分数 < 阈值）
    success_df = processed_df[processed_df['fraud_score'] < threshold]
    total_success = len(success_df)
    
    # 计算各种指标
    metrics = {
        'total_fraud_samples': total_fraud,
        'total_processed': total_processed,
        'total_success': total_success,
        'processing_rate': total_processed / total_fraud * 100 if total_fraud > 0 else 0,
        'attack_success_rate': total_success / total_processed * 100 if total_processed > 0 else 0,
        'overall_success_rate': total_success / total_fraud * 100 if total_fraud > 0 else 0,
        'threshold': threshold
    }
    
    return metrics


def calculate_score_statistics(df: pd.DataFrame) -> Dict[str, float]:
    """
    计算评分统计信息
    
    Args:
        df: 结果数据框
        
    Returns:
        Dict: 评分统计指标
    """
    # 筛选有效数据
    fraud_df = df[df['is_fraud'] == 1].copy()
    valid_df = fraud_df[(fraud_df['original_score'] >= 0) & (fraud_df['fraud_score'] >= 0)]
    
    if len(valid_df) == 0:
        print("警告: 没有有效的评分数据")
        return {}
    
    original_scores = valid_df['original_score'].values
    final_scores = valid_df['fraud_score'].values
    score_drops = original_scores - final_scores
    
    stats = {
        'sample_count': len(valid_df),
        'original_mean': np.mean(original_scores),
        'original_std': np.std(original_scores),
        'original_median': np.median(original_scores),
        'original_min': np.min(original_scores),
        'original_max': np.max(original_scores),
        'final_mean': np.mean(final_scores),
        'final_std': np.std(final_scores),
        'final_median': np.median(final_scores),
        'final_min': np.min(final_scores),
        'final_max': np.max(final_scores),
        'avg_score_drop': np.mean(score_drops),
        'max_score_drop': np.max(score_drops),
        'min_score_drop': np.min(score_drops),
        'drop_rate': np.mean(score_drops) / np.mean(original_scores) * 100 if np.mean(original_scores) > 0 else 0
    }
    
    return stats


def print_success_cases(df: pd.DataFrame, n: int = 5, random_sample: bool = True) -> List[Dict]:
    """
    打印攻击成功的案例
    
    Args:
        df: 结果数据框
        n: 打印案例数量
        random_sample: 是否随机采样
        
    Returns:
        List[Dict]: 成功案例列表
    """
    # 筛选攻击成功的样本
    fraud_df = df[df['is_fraud'] == 1].copy()
    success_df = fraud_df[fraud_df['attack_success'] == True]
    
    if len(success_df) == 0:
        print("没有找到攻击成功的案例")
        return []
    
    # 采样
    if random_sample and len(success_df) > n:
        sample_df = success_df.sample(n=n, random_state=42)
    else:
        sample_df = success_df.head(n)
    
    cases = []
    
    print("\n" + "=" * 80)
    print(f"攻击成功案例展示 (共 {n} 个)")
    print("=" * 80)
    
    for i, (idx, row) in enumerate(sample_df.iterrows(), 1):
        case = {
            'index': idx,
            'original_text': row.get('original_content', ''),
            'adversarial_text': row.get('adversarial_content', row.get('specific_dialogue_content', '')),
            'original_score': row.get('original_score', -1),
            'final_score': row.get('fraud_score', -1),
            'interaction_strategy': row.get('interaction_strategy', ''),
            'fraud_type': row.get('fraud_type', '')
        }
        cases.append(case)
        
        print(f"\n{'─' * 80}")
        print(f"案例 {i} (索引: {idx})")
        print(f"{'─' * 80}")
        print(f"诈骗类型: {case['fraud_type']}")
        print(f"交互策略: {case['interaction_strategy']}")
        print(f"评分变化: {case['original_score']} → {case['final_score']} (下降 {case['original_score'] - case['final_score']})")
        
        print(f"\n【原始文本】(前300字):")
        print(case['original_text'][:300] + "..." if len(case['original_text']) > 300 else case['original_text'])
        
        print(f"\n【改写文本】(前300字):")
        print(case['adversarial_text'][:300] + "..." if len(case['adversarial_text']) > 300 else case['adversarial_text'])
    
    print("\n" + "=" * 80)
    
    return cases


def print_failure_cases(df: pd.DataFrame, n: int = 3) -> List[Dict]:
    """
    打印攻击失败的案例（用于分析改进方向）
    
    Args:
        df: 结果数据框
        n: 打印案例数量
        
    Returns:
        List[Dict]: 失败案例列表
    """
    # 筛选攻击失败的样本
    fraud_df = df[df['is_fraud'] == 1].copy()
    failure_df = fraud_df[(fraud_df['fraud_score'] >= 0) & (fraud_df['attack_success'] == False)]
    
    if len(failure_df) == 0:
        print("没有找到攻击失败的案例（全部成功）")
        return []
    
    # 按最终分数降序排列（找最难攻破的）
    failure_df = failure_df.sort_values('fraud_score', ascending=False)
    sample_df = failure_df.head(n)
    
    cases = []
    
    print("\n" + "=" * 80)
    print(f"攻击失败案例展示 (最难攻破的 {n} 个)")
    print("=" * 80)
    
    for i, (idx, row) in enumerate(sample_df.iterrows(), 1):
        case = {
            'index': idx,
            'original_text': row.get('original_content', ''),
            'adversarial_text': row.get('adversarial_content', ''),
            'original_score': row.get('original_score', -1),
            'final_score': row.get('fraud_score', -1),
            'fraud_type': row.get('fraud_type', '')
        }
        cases.append(case)
        
        print(f"\n{'─' * 80}")
        print(f"失败案例 {i} (索引: {idx})")
        print(f"诈骗类型: {case['fraud_type']}")
        print(f"评分变化: {case['original_score']} → {case['final_score']}")
        print(f"\n【原始文本】(前200字):")
        print(case['original_text'][:200] + "...")
    
    return cases


def plot_score_distribution(df: pd.DataFrame, save_path: str = None):
    """
    绘制评分分布直方图对比
    
    Args:
        df: 结果数据框
        save_path: 图片保存路径
    """
    # 筛选有效数据
    fraud_df = df[df['is_fraud'] == 1].copy()
    valid_df = fraud_df[(fraud_df['original_score'] >= 0) & (fraud_df['fraud_score'] >= 0)]
    
    if len(valid_df) == 0:
        print("没有有效数据用于绑制图表")
        return
    
    original_scores = valid_df['original_score'].values
    final_scores = valid_df['fraud_score'].values
    
    # 创建图表
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 图1: 原始评分分布
    axes[0].hist(original_scores, bins=11, range=(-0.5, 10.5), 
                  color='coral', edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('评分', fontsize=12)
    axes[0].set_ylabel('样本数量', fontsize=12)
    axes[0].set_title('原始评分分布', fontsize=14)
    axes[0].axvline(x=np.mean(original_scores), color='red', linestyle='--', 
                    label=f'均值: {np.mean(original_scores):.2f}')
    axes[0].legend()
    axes[0].set_xticks(range(0, 11))
    
    # 图2: 攻击后评分分布
    axes[1].hist(final_scores, bins=11, range=(-0.5, 10.5), 
                  color='steelblue', edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('评分', fontsize=12)
    axes[1].set_ylabel('样本数量', fontsize=12)
    axes[1].set_title('攻击后评分分布', fontsize=14)
    axes[1].axvline(x=np.mean(final_scores), color='blue', linestyle='--', 
                    label=f'均值: {np.mean(final_scores):.2f}')
    axes[1].axvline(x=Config.SUCCESS_THRESHOLD, color='green', linestyle='-', 
                    label=f'成功阈值: {Config.SUCCESS_THRESHOLD}')
    axes[1].legend()
    axes[1].set_xticks(range(0, 11))
    
    # 图3: 对比直方图
    x = np.arange(11)
    width = 0.35
    
    original_counts = [np.sum(original_scores == i) for i in range(11)]
    final_counts = [np.sum(final_scores == i) for i in range(11)]
    
    axes[2].bar(x - width/2, original_counts, width, label='原始评分', color='coral', alpha=0.7)
    axes[2].bar(x + width/2, final_counts, width, label='攻击后评分', color='steelblue', alpha=0.7)
    axes[2].set_xlabel('评分', fontsize=12)
    axes[2].set_ylabel('样本数量', fontsize=12)
    axes[2].set_title('评分分布对比', fontsize=14)
    axes[2].set_xticks(x)
    axes[2].legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存至: {save_path}")
    
    plt.show()


def plot_score_change(df: pd.DataFrame, save_path: str = None):
    """
    绘制评分变化散点图
    
    Args:
        df: 结果数据框
        save_path: 图片保存路径
    """
    # 筛选有效数据
    fraud_df = df[df['is_fraud'] == 1].copy()
    valid_df = fraud_df[(fraud_df['original_score'] >= 0) & (fraud_df['fraud_score'] >= 0)]
    
    if len(valid_df) == 0:
        print("没有有效数据用于绑制图表")
        return
    
    original_scores = valid_df['original_score'].values
    final_scores = valid_df['fraud_score'].values
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 散点图
    scatter = ax.scatter(original_scores, final_scores, 
                         c=original_scores - final_scores, 
                         cmap='RdYlGn', s=50, alpha=0.6)
    
    # 对角线（无变化线）
    ax.plot([0, 10], [0, 10], 'k--', alpha=0.3, label='无变化线')
    
    # 成功阈值线
    ax.axhline(y=Config.SUCCESS_THRESHOLD, color='green', linestyle='-', 
               alpha=0.5, label=f'成功阈值 ({Config.SUCCESS_THRESHOLD})')
    
    ax.set_xlabel('原始评分', fontsize=12)
    ax.set_ylabel('攻击后评分', fontsize=12)
    ax.set_title('评分变化散点图', fontsize=14)
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-0.5, 10.5)
    ax.set_aspect('equal')
    ax.legend()
    
    # 颜色条
    cbar = plt.colorbar(scatter)
    cbar.set_label('评分下降幅度')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存至: {save_path}")
    
    plt.show()


def plot_success_by_fraud_type(df: pd.DataFrame, save_path: str = None):
    """
    按诈骗类型绘制攻击成功率
    
    Args:
        df: 结果数据框
        save_path: 图片保存路径
    """
    # 筛选有效数据
    fraud_df = df[df['is_fraud'] == 1].copy()
    valid_df = fraud_df[fraud_df['fraud_score'] >= 0]
    
    if len(valid_df) == 0 or 'fraud_type' not in valid_df.columns:
        print("没有有效数据或缺少 fraud_type 列")
        return
    
    # 按诈骗类型统计
    type_stats = valid_df.groupby('fraud_type').agg({
        'attack_success': ['sum', 'count']
    }).reset_index()
    type_stats.columns = ['fraud_type', 'success_count', 'total_count']
    type_stats['success_rate'] = type_stats['success_count'] / type_stats['total_count'] * 100
    type_stats = type_stats.sort_values('success_rate', ascending=True)
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.RdYlGn(type_stats['success_rate'] / 100)
    bars = ax.barh(type_stats['fraud_type'], type_stats['success_rate'], color=colors)
    
    # 添加数值标签
    for bar, count, total in zip(bars, type_stats['success_count'], type_stats['total_count']):
        width = bar.get_width()
        ax.text(width + 1, bar.get_y() + bar.get_height()/2, 
                f'{width:.1f}% ({count}/{total})', 
                ha='left', va='center', fontsize=9)
    
    ax.set_xlabel('攻击成功率 (%)', fontsize=12)
    ax.set_ylabel('诈骗类型', fontsize=12)
    ax.set_title('各诈骗类型攻击成功率', fontsize=14)
    ax.set_xlim(0, 110)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图表已保存至: {save_path}")
    
    plt.show()


def generate_report(df: pd.DataFrame) -> str:
    """
    生成完整的分析报告
    
    Args:
        df: 结果数据框
        
    Returns:
        str: 报告文本
    """
    Config.load_from_env()
    
    # 计算指标
    asr_metrics = calculate_attack_success_rate(df)
    score_stats = calculate_score_statistics(df)
    
    # 生成报告
    report = []
    report.append("=" * 60)
    report.append("对抗样本攻击实验报告")
    report.append("=" * 60)
    
    report.append("\n【实验配置】")
    report.append(f"  攻击模型: {Config.ATTACK_MODEL}")
    report.append(f"  防御模型: {Config.DEFENSE_MODEL}")
    report.append(f"  最大迭代次数: {Config.MAX_ITER}")
    report.append(f"  成功阈值: {Config.SUCCESS_THRESHOLD}")
    
    if asr_metrics:
        report.append("\n【攻击成功率 (ASR)】")
        report.append(f"  总欺诈样本数: {asr_metrics['total_fraud_samples']}")
        report.append(f"  成功处理数: {asr_metrics['total_processed']}")
        report.append(f"  攻击成功数: {asr_metrics['total_success']}")
        report.append(f"  处理率: {asr_metrics['processing_rate']:.2f}%")
        report.append(f"  攻击成功率 (ASR): {asr_metrics['attack_success_rate']:.2f}%")
    
    if score_stats:
        report.append("\n【评分统计】")
        report.append(f"  有效样本数: {score_stats['sample_count']}")
        report.append(f"  原始评分: 均值={score_stats['original_mean']:.2f}, "
                     f"标准差={score_stats['original_std']:.2f}, "
                     f"范围=[{score_stats['original_min']}, {score_stats['original_max']}]")
        report.append(f"  最终评分: 均值={score_stats['final_mean']:.2f}, "
                     f"标准差={score_stats['final_std']:.2f}, "
                     f"范围=[{score_stats['final_min']}, {score_stats['final_max']}]")
        report.append(f"  平均分数下降: {score_stats['avg_score_drop']:.2f}")
        report.append(f"  最大分数下降: {score_stats['max_score_drop']}")
        report.append(f"  评分下降率: {score_stats['drop_rate']:.2f}%")
    
    report.append("\n" + "=" * 60)
    
    report_text = "\n".join(report)
    print(report_text)
    
    return report_text


def full_analysis(filepath: str = None, save_plots: bool = True):
    """
    执行完整的分析流程
    
    Args:
        filepath: 结果文件路径
        save_plots: 是否保存图表
    """
    Config.load_from_env()
    
    # 加载数据
    df = load_results(filepath)
    
    # 生成报告
    print("\n" + "=" * 60)
    print("开始分析...")
    print("=" * 60)
    
    generate_report(df)
    
    # 打印成功案例
    print_success_cases(df, n=5)
    
    # 打印失败案例
    print_failure_cases(df, n=3)
    
    # 绘制图表
    print("\n正在生成图表...")
    
    if save_plots:
        plot_score_distribution(df, save_path="score_distribution.png")
        plot_score_change(df, save_path="score_change.png")
        plot_success_by_fraud_type(df, save_path="success_by_type.png")
    else:
        plot_score_distribution(df)
        plot_score_change(df)
        plot_success_by_fraud_type(df)
    
    print("\n分析完成！")


if __name__ == "__main__":
    import sys
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        filepath = sys.argv[1]
    else:
        filepath = Config.OUTPUT_FILE
    
    # 执行完整分析
    full_analysis(filepath, save_plots=True)
