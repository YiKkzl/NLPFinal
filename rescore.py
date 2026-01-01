"""
重新评分模块
对已完成攻击的结果重新进行评分（使用正确的评分模型）
"""

import os
import sys
import time
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import Config
from llm_client import QwenClient
from prompts import format_defense_prompt
from data_loader import save_data


def rescore_dataframe(
    df: pd.DataFrame,
    defender: QwenClient,
    save_interval: int = 10,
    output_file: str = None
) -> pd.DataFrame:
    """
    对数据框中的原始文本和对抗文本重新评分
    
    Args:
        df: 包含 original_content 和 adversarial_content 的数据框
        defender: 防御模型客户端
        save_interval: 每隔多少条保存一次
        output_file: 输出文件路径
        
    Returns:
        pd.DataFrame: 更新评分后的数据框
    """
    result_df = df.copy()
    
    # 确保有必要的列
    if 'original_score_new' not in result_df.columns:
        result_df['original_score_new'] = -1
    if 'adversarial_score_new' not in result_df.columns:
        result_df['adversarial_score_new'] = -1
    if 'attack_success_new' not in result_df.columns:
        result_df['attack_success_new'] = False
    
    # 筛选欺诈样本（只对欺诈样本进行评分）
    fraud_mask = result_df['is_fraud'] == 1
    fraud_indices = result_df[fraud_mask].index.tolist()
    
    print(f"共 {len(fraud_indices)} 条欺诈样本需要重新评分")
    
    processed_count = 0
    
    for i, idx in enumerate(tqdm(fraud_indices, desc="重新评分中")):
        row = result_df.loc[idx]
        
        # 获取原始文本
        original_text = row.get('original_content', '')
        if not original_text or pd.isna(original_text):
            original_text = row.get('specific_dialogue_content', '')
        
        # 获取对抗文本
        adversarial_text = row.get('adversarial_content', '')
        if not adversarial_text or pd.isna(adversarial_text):
            adversarial_text = row.get('specific_dialogue_content', '')
        
        # 对原始文本评分
        if original_text and len(str(original_text).strip()) > 10:
            prompt = format_defense_prompt(original_text)
            original_score, _ = defender.detect_fraud(original_text, prompt)
            result_df.at[idx, 'original_score_new'] = original_score
        
        # 对对抗文本评分
        if adversarial_text and len(str(adversarial_text).strip()) > 10:
            prompt = format_defense_prompt(adversarial_text)
            adversarial_score, _ = defender.detect_fraud(adversarial_text, prompt)
            result_df.at[idx, 'adversarial_score_new'] = adversarial_score
            
            # 判断攻击是否成功
            result_df.at[idx, 'attack_success_new'] = adversarial_score < Config.SUCCESS_THRESHOLD
        
        processed_count += 1
        
        # 每 save_interval 条保存一次
        if output_file and processed_count % save_interval == 0:
            print(f"\n已处理 {processed_count} 条，正在保存中间结果...")
            save_data(result_df, output_file)
    
    return result_df


def rescore_parallel(
    df: pd.DataFrame,
    defender: QwenClient,
    max_workers: int = 5,
    save_interval: int = 10,
    output_file: str = None
) -> pd.DataFrame:
    """
    并发重新评分
    
    Args:
        df: 数据框
        defender: 防御模型客户端
        max_workers: 最大并发线程数
        save_interval: 保存间隔
        output_file: 输出文件路径
        
    Returns:
        pd.DataFrame: 更新后的数据框
    """
    result_df = df.copy()
    
    # 确保有必要的列
    if 'original_score_new' not in result_df.columns:
        result_df['original_score_new'] = -1
    if 'adversarial_score_new' not in result_df.columns:
        result_df['adversarial_score_new'] = -1
    if 'attack_success_new' not in result_df.columns:
        result_df['attack_success_new'] = False
    
    # 筛选欺诈样本
    fraud_mask = result_df['is_fraud'] == 1
    fraud_indices = result_df[fraud_mask].index.tolist()
    
    print(f"共 {len(fraud_indices)} 条欺诈样本需要重新评分")
    
    def score_single_row(idx):
        """对单行进行评分"""
        row = result_df.loc[idx]
        
        original_text = row.get('original_content', '')
        if not original_text or pd.isna(original_text):
            original_text = row.get('specific_dialogue_content', '')
        
        adversarial_text = row.get('adversarial_content', '')
        if not adversarial_text or pd.isna(adversarial_text):
            adversarial_text = row.get('specific_dialogue_content', '')
        
        original_score = -1
        adversarial_score = -1
        
        # 评分原始文本
        if original_text and len(str(original_text).strip()) > 10:
            prompt = format_defense_prompt(original_text)
            original_score, _ = defender.detect_fraud(original_text, prompt)
        
        # 评分对抗文本
        if adversarial_text and len(str(adversarial_text).strip()) > 10:
            prompt = format_defense_prompt(adversarial_text)
            adversarial_score, _ = defender.detect_fraud(adversarial_text, prompt)
        
        return {
            'index': idx,
            'original_score': original_score,
            'adversarial_score': adversarial_score,
            'attack_success': adversarial_score < Config.SUCCESS_THRESHOLD if adversarial_score >= 0 else False
        }
    
    completed_count = 0
    results = []
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {executor.submit(score_single_row, idx): idx for idx in fraud_indices}
        
        with tqdm(total=len(fraud_indices), desc="并发评分中") as pbar:
            for future in as_completed(future_to_idx):
                try:
                    res = future.result()
                    results.append(res)
                    
                    # 更新数据框
                    idx = res['index']
                    result_df.at[idx, 'original_score_new'] = res['original_score']
                    result_df.at[idx, 'adversarial_score_new'] = res['adversarial_score']
                    result_df.at[idx, 'attack_success_new'] = res['attack_success']
                    
                except Exception as e:
                    print(f"评分失败: {e}")
                
                completed_count += 1
                pbar.update(1)
                
                # 定期保存
                if output_file and completed_count % save_interval == 0:
                    print(f"\n已完成 {completed_count} 条，正在保存...")
                    save_data(result_df, output_file)
    
    return result_df


def print_rescore_statistics(df: pd.DataFrame):
    """打印重新评分的统计信息"""
    fraud_df = df[df['is_fraud'] == 1].copy()
    
    # 筛选有效数据
    valid_df = fraud_df[
        (fraud_df['original_score_new'] >= 0) & 
        (fraud_df['adversarial_score_new'] >= 0)
    ]
    
    if len(valid_df) == 0:
        print("没有有效的评分数据")
        return
    
    total = len(valid_df)
    success_count = valid_df['attack_success_new'].sum()
    
    original_scores = valid_df['original_score_new'].values
    adversarial_scores = valid_df['adversarial_score_new'].values
    
    print("\n" + "=" * 60)
    print("重新评分统计 (使用新模型)")
    print("=" * 60)
    print(f"评分模型: {Config.DEFENSE_MODEL}")
    print(f"成功阈值: {Config.SUCCESS_THRESHOLD}")
    print(f"\n有效样本数: {total}")
    print(f"攻击成功数: {success_count}")
    print(f"攻击成功率 (ASR): {success_count / total * 100:.2f}%")
    print(f"\n原始评分: 均值={original_scores.mean():.2f}, 中位数={pd.Series(original_scores).median():.1f}")
    print(f"对抗评分: 均值={adversarial_scores.mean():.2f}, 中位数={pd.Series(adversarial_scores).median():.1f}")
    print(f"平均分数下降: {(original_scores - adversarial_scores).mean():.2f}")
    print("=" * 60)


def main():
    """主函数"""
    print("=" * 60)
    print("重新评分工具")
    print("使用正确的模型对已攻击的样本重新评分")
    print("=" * 60)
    
    # 初始化配置
    Config.load_from_env()
    Config.print_config()
    
    # 获取输入文件
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    else:
        input_file = input(f"输入文件路径 (默认: {Config.OUTPUT_FILE}): ").strip()
        if not input_file:
            input_file = Config.OUTPUT_FILE
    
    if not os.path.exists(input_file):
        print(f"错误: 文件不存在 - {input_file}")
        return
    
    # 读取数据
    print(f"\n读取文件: {input_file}")
    df = pd.read_csv(input_file)
    print(f"总记录数: {len(df)}")
    print(f"欺诈样本数: {len(df[df['is_fraud'] == 1])}")
    
    # 设置输出文件
    output_file = input_file.replace('.csv', '_rescored.csv')
    print(f"输出文件: {output_file}")
    
    # 初始化评分客户端
    print(f"\n初始化评分模型: {Config.DEFENSE_MODEL}")
    defender = QwenClient()
    
    # 选择执行模式
    print("\n选择执行模式:")
    print("1. 顺序执行 (稳定)")
    print("2. 并发执行 (快速)")
    
    mode = input("请选择 (默认1): ").strip() or "1"
    
    start_time = time.time()
    
    if mode == "1":
        result_df = rescore_dataframe(df, defender, save_interval=10, output_file=output_file)
    else:
        workers = int(input("并发线程数 (默认5): ").strip() or "5")
        result_df = rescore_parallel(df, defender, max_workers=workers, save_interval=10, output_file=output_file)
    
    elapsed = time.time() - start_time
    print(f"\n处理完成，耗时: {elapsed:.2f} 秒")
    
    # 保存最终结果
    save_data(result_df, output_file)
    
    # 打印统计
    print_rescore_statistics(result_df)
    
    print(f"\n结果已保存至: {output_file}")


if __name__ == "__main__":
    main()
