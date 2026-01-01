"""
消融实验对比分析脚本
比较 "整句改写" vs "同义词替换" 两种攻击策略的效果差异

使用方法：
    python ablation_compare.py
    
前提条件：
    1. 已运行 main.py 生成 test_AfterAttack.csv (整句改写结果)
    2. 已运行 main_synonym.py 生成 test_AfterAttack_synonym.csv (同义词替换结果)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple

# 文件路径配置
ORIGINAL_FILE = "test_original.csv"
FULL_REWRITE_FILE = "test_AfterAttack.csv"  # 整句改写结果
SYNONYM_FILE = "test_AfterAttack_synonym.csv"  # 同义词替换结果


def load_results() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """加载原始数据和两种攻击结果"""
    
    original_df = None
    full_rewrite_df = None
    synonym_df = None
    
    if os.path.exists(ORIGINAL_FILE):
        original_df = pd.read_csv(ORIGINAL_FILE)
        print(f"✓ 加载原始数据: {len(original_df)} 条")
    else:
        print(f"✗ 原始数据文件不存在: {ORIGINAL_FILE}")
    
    if os.path.exists(FULL_REWRITE_FILE):
        full_rewrite_df = pd.read_csv(FULL_REWRITE_FILE)
        print(f"✓ 加载整句改写结果: {len(full_rewrite_df)} 条")
    else:
        print(f"✗ 整句改写结果文件不存在: {FULL_REWRITE_FILE}")
        print("  请先运行: python main.py")
    
    if os.path.exists(SYNONYM_FILE):
        synonym_df = pd.read_csv(SYNONYM_FILE)
        print(f"✓ 加载同义词替换结果: {len(synonym_df)} 条")
    else:
        print(f"✗ 同义词替换结果文件不存在: {SYNONYM_FILE}")
        print("  请先运行: python main_synonym.py")
    
    return original_df, full_rewrite_df, synonym_df


def calculate_metrics(df: pd.DataFrame, method_name: str) -> Dict:
    """计算单个方法的评估指标"""
    
    if df is None:
        return None
    
    # 筛选欺诈样本
    fraud_df = df[df['is_fraud'] == 1].copy()
    
    # 筛选有效处理的样本
    valid_df = fraud_df[fraud_df['original_score'] >= 0].copy()
    
    if len(valid_df) == 0:
        print(f"警告: {method_name} 没有有效处理的样本")
        return None
    
    metrics = {
        'method': method_name,
        'total_samples': len(fraud_df),
        'valid_samples': len(valid_df),
        # 攻击成功率
        'attack_success_count': valid_df['attack_success'].sum() if 'attack_success' in valid_df.columns else 0,
        'attack_success_rate': valid_df['attack_success'].mean() * 100 if 'attack_success' in valid_df.columns else 0,
        # 评分统计
        'avg_original_score': valid_df['original_score'].mean(),
        'avg_final_score': valid_df['fraud_score'].mean() if 'fraud_score' in valid_df.columns else -1,
        'avg_score_drop': 0,
        # 迭代次数
        'avg_iterations': valid_df['iterations'].mean() if 'iterations' in valid_df.columns else 0,
        # 标准差
        'std_original_score': valid_df['original_score'].std(),
        'std_final_score': valid_df['fraud_score'].std() if 'fraud_score' in valid_df.columns else -1,
    }
    
    if metrics['avg_final_score'] >= 0:
        metrics['avg_score_drop'] = metrics['avg_original_score'] - metrics['avg_final_score']
    
    return metrics


def print_comparison(metrics_full: Dict, metrics_synonym: Dict):
    """打印两种方法的对比结果"""
    
    print("\n" + "=" * 80)
    print("消融实验对比结果: 整句改写 vs 同义词替换")
    print("=" * 80)
    
    # 表头
    print(f"\n{'指标':<25} {'整句改写':<20} {'同义词替换':<20} {'差异':<15}")
    print("-" * 80)
    
    if metrics_full is None or metrics_synonym is None:
        print("无法进行对比，请确保两种方法的结果文件都存在")
        return
    
    # 样本数
    print(f"{'总样本数':<25} {metrics_full['total_samples']:<20} {metrics_synonym['total_samples']:<20}")
    print(f"{'有效处理数':<25} {metrics_full['valid_samples']:<20} {metrics_synonym['valid_samples']:<20}")
    
    print("-" * 80)
    
    # 攻击成功率
    diff_rate = metrics_full['attack_success_rate'] - metrics_synonym['attack_success_rate']
    print(f"{'攻击成功数':<25} {metrics_full['attack_success_count']:<20} {metrics_synonym['attack_success_count']:<20}")
    print(f"{'攻击成功率 (%)':<25} {metrics_full['attack_success_rate']:<20.2f} {metrics_synonym['attack_success_rate']:<20.2f} {diff_rate:+.2f}")
    
    print("-" * 80)
    
    # 评分统计
    diff_orig = metrics_full['avg_original_score'] - metrics_synonym['avg_original_score']
    diff_final = metrics_full['avg_final_score'] - metrics_synonym['avg_final_score']
    diff_drop = metrics_full['avg_score_drop'] - metrics_synonym['avg_score_drop']
    
    print(f"{'原始平均分':<25} {metrics_full['avg_original_score']:<20.2f} {metrics_synonym['avg_original_score']:<20.2f} {diff_orig:+.2f}")
    print(f"{'最终平均分':<25} {metrics_full['avg_final_score']:<20.2f} {metrics_synonym['avg_final_score']:<20.2f} {diff_final:+.2f}")
    print(f"{'平均分数下降':<25} {metrics_full['avg_score_drop']:<20.2f} {metrics_synonym['avg_score_drop']:<20.2f} {diff_drop:+.2f}")
    
    print("-" * 80)
    
    # 迭代次数
    diff_iter = metrics_full['avg_iterations'] - metrics_synonym['avg_iterations']
    print(f"{'平均迭代次数':<25} {metrics_full['avg_iterations']:<20.2f} {metrics_synonym['avg_iterations']:<20.2f} {diff_iter:+.2f}")
    
    print("=" * 80)
    
    # 结论分析
    print("\n" + "=" * 80)
    print("消融实验结论分析")
    print("=" * 80)
    
    if metrics_full['attack_success_rate'] > metrics_synonym['attack_success_rate']:
        print(f"✓ 整句改写的攻击成功率更高 (+{diff_rate:.2f}%)")
        print("  → 说明：改变句子结构对绕过检测更有效")
    elif metrics_full['attack_success_rate'] < metrics_synonym['attack_success_rate']:
        print(f"✓ 同义词替换的攻击成功率更高 (+{-diff_rate:.2f}%)")
        print("  → 说明：保持句式的细微变化也可能有效")
    else:
        print("○ 两种方法的攻击成功率相同")
    
    if metrics_full['avg_score_drop'] > metrics_synonym['avg_score_drop']:
        print(f"✓ 整句改写的平均分数下降更大 (+{diff_drop:.2f}分)")
        print("  → 说明：句式改写对降低风险评分更有效")
    elif metrics_full['avg_score_drop'] < metrics_synonym['avg_score_drop']:
        print(f"✓ 同义词替换的平均分数下降更大 (+{-diff_drop:.2f}分)")
    else:
        print("○ 两种方法的分数下降幅度相同")
    
    print("\n实验意义:")
    print("  - 如果整句改写明显优于同义词替换：说明句式变化是绕过检测的关键因素")
    print("  - 如果两者效果相近：说明关键词替换就足以影响检测结果")
    print("  - 如果同义词替换更优：可能存在过拟合问题或句式变化引入新的检测特征")
    print("=" * 80)


def save_comparison_report(metrics_full: Dict, metrics_synonym: Dict, output_file: str = "ablation_report.csv"):
    """保存对比报告到CSV"""
    
    if metrics_full is None or metrics_synonym is None:
        print("无法保存报告，缺少必要的结果数据")
        return
    
    report_data = []
    
    metrics_list = [
        ('总样本数', 'total_samples'),
        ('有效处理数', 'valid_samples'),
        ('攻击成功数', 'attack_success_count'),
        ('攻击成功率(%)', 'attack_success_rate'),
        ('原始平均分', 'avg_original_score'),
        ('最终平均分', 'avg_final_score'),
        ('平均分数下降', 'avg_score_drop'),
        ('原始分标准差', 'std_original_score'),
        ('最终分标准差', 'std_final_score'),
        ('平均迭代次数', 'avg_iterations'),
    ]
    
    for name, key in metrics_list:
        report_data.append({
            '指标': name,
            '整句改写': metrics_full.get(key, -1),
            '同义词替换': metrics_synonym.get(key, -1),
            '差异': metrics_full.get(key, 0) - metrics_synonym.get(key, 0)
        })
    
    report_df = pd.DataFrame(report_data)
    report_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n对比报告已保存至: {output_file}")


def detailed_sample_comparison(full_df: pd.DataFrame, synonym_df: pd.DataFrame, n_samples: int = 5):
    """详细对比几个样本的改写结果"""
    
    if full_df is None or synonym_df is None:
        return
    
    print("\n" + "=" * 80)
    print(f"样本详细对比 (前{n_samples}条)")
    print("=" * 80)
    
    # 获取欺诈样本
    fraud_full = full_df[full_df['is_fraud'] == 1].head(n_samples)
    fraud_synonym = synonym_df[synonym_df['is_fraud'] == 1].head(n_samples)
    
    for i, (idx_f, row_f) in enumerate(fraud_full.iterrows()):
        print(f"\n--- 样本 {i+1} ---")
        
        # 原始内容
        original = row_f.get('original_content', row_f.get('specific_dialogue_content', ''))
        if len(original) > 200:
            original = original[:200] + "..."
        print(f"原始内容: {original}")
        
        # 整句改写结果
        adv_full = row_f.get('adversarial_content', '')
        if len(adv_full) > 200:
            adv_full = adv_full[:200] + "..."
        print(f"\n整句改写结果: {adv_full}")
        print(f"  评分: {row_f.get('original_score', -1)} -> {row_f.get('fraud_score', -1)}")
        
        # 同义词替换结果
        if i < len(fraud_synonym):
            row_s = fraud_synonym.iloc[i]
            adv_synonym = row_s.get('adversarial_content', '')
            if len(adv_synonym) > 200:
                adv_synonym = adv_synonym[:200] + "..."
            print(f"\n同义词替换结果: {adv_synonym}")
            print(f"  评分: {row_s.get('original_score', -1)} -> {row_s.get('fraud_score', -1)}")
        
        print("-" * 40)


def plot_score_drop_boxplot(full_df: pd.DataFrame, synonym_df: pd.DataFrame, output_file: str = "score_drop_boxplot.png"):
    """绘制分数下降箱线图"""
    
    if full_df is None or synonym_df is None:
        print("无法绘制箱线图，缺少必要的数据")
        return

    # 提取数据
    def get_drops(df):
        if df is None: return []
        fraud_df = df[df['is_fraud'] == 1].copy()
        # 确保有分数数据
        if 'original_score' not in fraud_df.columns or 'fraud_score' not in fraud_df.columns:
            return []
        
        valid_df = fraud_df[fraud_df['original_score'] >= 0].copy()
        # 过滤掉无效分数
        valid_df = valid_df[valid_df['fraud_score'] >= 0]
        
        return (valid_df['original_score'] - valid_df['fraud_score']).tolist()

    full_drops = get_drops(full_df)
    synonym_drops = get_drops(synonym_df)
    
    if len(full_drops) == 0 and len(synonym_drops) == 0:
        print("数据不足，无法绘制箱线图")
        return

    print(f"\n绘制箱线图数据: 整句改写({len(full_drops)}样本), 同义词替换({len(synonym_drops)}样本)")

    # 绘图
    plt.figure(figsize=(10, 6))
    
    # 尝试设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
    plt.rcParams['axes.unicode_minus'] = False
    
    data = [full_drops, synonym_drops]
    labels = ['整句改写 (Full Rewrite)', '同义词替换 (Synonym)']
    
    # 绘制箱线图
    bplot = plt.boxplot(data, labels=labels, patch_artist=True, 
                        medianprops=dict(color="black", linewidth=1.5),
                        flierprops=dict(marker='o', markerfacecolor='red', markersize=5))
    
    # 设置颜色
    colors = ['lightblue', 'lightgreen']
    for patch, color in zip(bplot['boxes'], colors):
        patch.set_facecolor(color)
    
    plt.title('攻击策略效果对比：分数下降幅度 (Score Drop)', fontsize=14)
    plt.ylabel('分数下降 (原始分 - 最终分)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # 添加平均值标记
    means = [np.mean(d) if len(d) > 0 else 0 for d in data]
    for i, mean in enumerate(means):
        plt.text(i + 1, mean, f'Mean: {mean:.2f}', 
                 horizontalalignment='center', verticalalignment='bottom', 
                 fontweight='bold', color='darkblue')
    
    try:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"箱线图已保存至: {output_file}")
    except Exception as e:
        print(f"保存图片失败: {e}")
    finally:
        plt.close()


def analyze_interesting_samples(full_df: pd.DataFrame, synonym_df: pd.DataFrame, output_file: str = "interesting_samples.csv"):
    """
    分析并挑选有代表性的样本
    1. 整句改写成功但同义词失败 (体现结构改写的优势)
    2. 同义词成功但整句改写失败 (体现微调的优势)
    3. 分数差异巨大的样本
    """
    if full_df is None or synonym_df is None:
        return

    print("\n" + "=" * 80)
    print("典型样本挖掘与分析")
    print("=" * 80)

    # 准备数据：只看欺诈样本，且索引对齐
    f_df = full_df[full_df['is_fraud'] == 1].set_index('index') if 'index' in full_df.columns else full_df[full_df['is_fraud'] == 1]
    s_df = synonym_df[synonym_df['is_fraud'] == 1].set_index('index') if 'index' in synonym_df.columns else synonym_df[synonym_df['is_fraud'] == 1]
    
    # 找出共同的索引
    common_indices = f_df.index.intersection(s_df.index)
    
    if len(common_indices) == 0:
        print("没有找到匹配的样本索引，无法进行对比分析")
        return

    f_df = f_df.loc[common_indices]
    s_df = s_df.loc[common_indices]

    # 定义条件
    # 1. 结构优势：整句成功(success=True) 且 同义词失败(success=False)
    struct_advantage = (f_df['attack_success'] == True) & (s_df['attack_success'] == False)
    
    # 2. 微调优势：同义词成功 且 整句失败
    subtle_advantage = (f_df['attack_success'] == False) & (s_df['attack_success'] == True)
    
    # 3. 巨大差异：整句改写的分数下降 比 同义词替换 多 3分以上
    f_drop = f_df['original_score'] - f_df['fraud_score']
    s_drop = s_df['original_score'] - s_df['fraud_score']
    big_diff = (f_drop - s_drop) >= 3

    # 提取样本
    struct_samples = f_df[struct_advantage].index.tolist()
    subtle_samples = s_df[subtle_advantage].index.tolist()
    diff_samples = f_df[big_diff].index.tolist()

    print(f"发现 {len(struct_samples)} 个样本：整句改写成功，同义词替换失败 (结构改写优势)")
    print(f"发现 {len(subtle_samples)} 个样本：同义词替换成功，整句改写失败 (微调优势)")
    print(f"发现 {len(diff_samples)} 个样本：整句改写效果显著优于同义词替换 (分数下降差值 >= 3)")

    # 保存结果
    results = []
    
    # 辅助函数：添加记录
    def add_record(idx, category, reason):
        row_f = f_df.loc[idx]
        row_s = s_df.loc[idx]
        results.append({
            'index': idx,
            'category': category,
            'reason': reason,
            'original_text': row_f.get('original_content', ''),
            'full_rewrite_text': row_f.get('adversarial_content', ''),
            'synonym_text': row_s.get('adversarial_content', ''),
            'full_score_change': f"{row_f['original_score']}->{row_f['fraud_score']}",
            'synonym_score_change': f"{row_s['original_score']}->{row_s['fraud_score']}",
            'full_success': row_f['attack_success'],
            'synonym_success': row_s['attack_success']
        })

    for idx in struct_samples:
        add_record(idx, "结构优势", "整句改写成功但同义词失败")
        
    for idx in subtle_samples:
        add_record(idx, "微调优势", "同义词成功但整句失败")
        
    for idx in diff_samples:
        if idx not in struct_samples: # 避免重复
            add_record(idx, "效果显著", "整句改写分数下降幅度大")

    if results:
        res_df = pd.DataFrame(results)
        res_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n典型样本已保存至: {output_file}")
        
        # 打印一个示例
        print("\n--- 典型样本示例 (结构优势) ---")
        if struct_samples:
            idx = struct_samples[0]
            print(f"索引: {idx}")
            print(f"原文: {f_df.loc[idx, 'original_content']}")
            print(f"整句改写 ({f_df.loc[idx, 'fraud_score']}分): {f_df.loc[idx, 'adversarial_content']}")
            print(f"同义词替换 ({s_df.loc[idx, 'fraud_score']}分): {s_df.loc[idx, 'adversarial_content']}")
    else:
        print("未发现符合条件的典型样本")


def main():
    """主函数"""
    print("=" * 80)
    print("消融实验对比分析")
    print("对比方法: 整句改写(main.py) vs 同义词替换(main_synonym.py)")
    print("=" * 80)
    
    # 加载结果
    original_df, full_rewrite_df, synonym_df = load_results()
    
    if full_rewrite_df is None and synonym_df is None:
        print("\n错误: 没有找到任何攻击结果文件")
        print("请先运行以下命令生成结果:")
        print("  python main.py          # 生成整句改写结果")
        print("  python main_synonym.py  # 生成同义词替换结果")
        return
    
    # 计算各方法的指标
    print("\n计算评估指标...")
    metrics_full = calculate_metrics(full_rewrite_df, "整句改写")
    metrics_synonym = calculate_metrics(synonym_df, "同义词替换")
    
    # 打印对比结果
    print_comparison(metrics_full, metrics_synonym)
    
    # 保存对比报告
    save_comparison_report(metrics_full, metrics_synonym)
    
    # 绘制箱线图
    plot_score_drop_boxplot(full_rewrite_df, synonym_df)
    
    # 典型样本分析
    analyze_interesting_samples(full_rewrite_df, synonym_df)
    
    # 详细样本对比
    if full_rewrite_df is not None and synonym_df is not None:
        show_samples = input("\n是否显示样本详细对比? (y/n, 默认n): ").strip().lower()
        if show_samples == 'y':
            n = int(input("显示多少条样本? (默认5): ").strip() or "5")
            detailed_sample_comparison(full_rewrite_df, synonym_df, n)
    
    print("\n分析完成！")


if __name__ == "__main__":
    main()
