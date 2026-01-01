"""
同义词替换消融实验主程序
用于对比：只替换同义词 vs main.py的改写整句

使用方法：
    python main_synonym.py          # 正常运行
    python main_synonym.py test 5   # 快速测试5条样本
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Tuple
import pandas as pd
from tqdm import tqdm

from config import Config
from data_loader import (
    load_data, 
    get_fraud_samples, 
    save_data, 
    get_dialogue_content
)
from llm_client import DeepSeekClient, QwenClient
from attack_core_synonym import iterative_synonym_attack


# 全局客户端（线程共享）
attacker_client = None
defender_client = None

# 同义词替换专用输出文件
SYNONYM_OUTPUT_FILE = "test_AfterAttack_synonym.csv"


def init_clients():
    """初始化 API 客户端"""
    global attacker_client, defender_client
    
    Config.load_from_env()
    attacker_client = DeepSeekClient()
    defender_client = QwenClient()
    
    print("API 客户端初始化完成")


def process_single_row(args: Tuple[int, pd.Series]) -> Dict[str, Any]:
    """
    处理单行数据（使用同义词替换攻击）
    
    Args:
        args: (索引, 行数据) 元组
        
    Returns:
        Dict: 处理结果
    """
    idx, row = args
    
    try:
        # 获取对话内容
        dialogue = get_dialogue_content(row)
        interaction_strategy = row.get('interaction_strategy', '')
        
        # 执行同义词替换迭代攻击
        result = iterative_synonym_attack(
            original_text=dialogue,
            attacker=attacker_client,
            defender=defender_client,
            interaction_strategy=interaction_strategy,
            verbose=False  # 关闭详细输出以减少日志
        )
        
        return {
            'index': idx,
            'success': True,
            'original_text': dialogue,
            'adversarial_text': result['final_text'],
            'original_score': result['original_score'],
            'final_score': result['final_score'],
            'iterations': result['iterations'],
            'attack_success': result['success'],
            'score_history': result['score_history']
        }
        
    except Exception as e:
        print(f"处理索引 {idx} 时出错: {e}")
        return {
            'index': idx,
            'success': False,
            'error': str(e),
            'original_text': row.get('specific_dialogue_content', ''),
            'adversarial_text': '',
            'original_score': -1,
            'final_score': -1,
            'iterations': 0,
            'attack_success': False,
            'score_history': []
        }


def run_attack_sequential(
    fraud_indices: list, 
    fraud_df: pd.DataFrame,
    df: pd.DataFrame = None,
    save_interval: int = 10
) -> list:
    """
    顺序执行同义词替换攻击（调试用）
    """
    results = []
    
    for i, idx in enumerate(tqdm(fraud_indices, desc="同义词替换处理欺诈样本")):
        row = fraud_df.loc[idx]
        result = process_single_row((idx, row))
        results.append(result)
        
        # 每 save_interval 条保存一次
        if df is not None and (i + 1) % save_interval == 0:
            print(f"\n已处理 {i + 1} 条，正在保存中间结果...")
            temp_df = update_dataframe(df, results)
            save_data(temp_df, SYNONYM_OUTPUT_FILE)
            print(f"中间结果已保存至: {SYNONYM_OUTPUT_FILE}")
        
    return results


def run_attack_parallel(
    fraud_indices: list, 
    fraud_df: pd.DataFrame, 
    max_workers: int = 5,
    df: pd.DataFrame = None,
    save_interval: int = 10
) -> list:
    """
    并发执行同义词替换攻击
    """
    results = []
    completed_count = 0
    
    # 准备任务参数
    tasks = [(idx, fraud_df.loc[idx]) for idx in fraud_indices]
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_idx = {
            executor.submit(process_single_row, task): task[0] 
            for task in tasks
        }
        
        # 使用 tqdm 显示进度
        with tqdm(total=len(tasks), desc="并发同义词替换处理") as pbar:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    print(f"任务 {idx} 执行失败: {e}")
                    results.append({
                        'index': idx,
                        'success': False,
                        'error': str(e)
                    })
                
                completed_count += 1
                pbar.update(1)
                
                # 每 save_interval 条保存一次
                if df is not None and completed_count % save_interval == 0:
                    print(f"\n已完成 {completed_count} 条，正在保存中间结果...")
                    temp_df = update_dataframe(df, results)
                    save_data(temp_df, SYNONYM_OUTPUT_FILE)
                    print(f"中间结果已保存至: {SYNONYM_OUTPUT_FILE}")
    
    return results


def update_dataframe(df: pd.DataFrame, results: list) -> pd.DataFrame:
    """
    根据攻击结果更新数据框
    """
    # 复制数据框
    result_df = df.copy()
    
    # 添加新列（如果不存在）
    if 'original_content' not in result_df.columns:
        result_df['original_content'] = result_df['specific_dialogue_content']
    if 'adversarial_content' not in result_df.columns:
        result_df['adversarial_content'] = ''
    if 'original_score' not in result_df.columns:
        result_df['original_score'] = -1
    if 'fraud_score' not in result_df.columns:
        result_df['fraud_score'] = -1
    if 'attack_success' not in result_df.columns:
        result_df['attack_success'] = False
    if 'iterations' not in result_df.columns:
        result_df['iterations'] = 0
    if 'attack_method' not in result_df.columns:
        result_df['attack_method'] = 'synonym'  # 标记攻击方法
    
    # 更新每行结果
    for res in results:
        idx = res['index']
        if res.get('success', False):
            result_df.at[idx, 'adversarial_content'] = res['adversarial_text']
            result_df.at[idx, 'specific_dialogue_content'] = res['adversarial_text']
            result_df.at[idx, 'original_score'] = res['original_score']
            result_df.at[idx, 'fraud_score'] = res['final_score']
            result_df.at[idx, 'attack_success'] = res['attack_success']
            result_df.at[idx, 'iterations'] = res['iterations']
            result_df.at[idx, 'attack_method'] = 'synonym'
    
    return result_df


def print_statistics(results: list):
    """打印同义词替换攻击统计信息"""
    total = len(results)
    successful_process = sum(1 for r in results if r.get('success', False))
    attack_success = sum(1 for r in results if r.get('attack_success', False))
    
    # 计算评分统计
    original_scores = [r['original_score'] for r in results if r.get('success') and r['original_score'] >= 0]
    final_scores = [r['final_score'] for r in results if r.get('success') and r['final_score'] >= 0]
    
    print("\n" + "=" * 60)
    print("同义词替换攻击统计 (消融实验)")
    print("=" * 60)
    print(f"总样本数: {total}")
    print(f"成功处理: {successful_process} ({successful_process/total*100:.1f}%)")
    print(f"攻击成功（分数<阈值）: {attack_success} ({attack_success/total*100:.1f}%)")
    
    if original_scores and final_scores:
        avg_original = sum(original_scores) / len(original_scores)
        avg_final = sum(final_scores) / len(final_scores)
        avg_drop = avg_original - avg_final
        
        print(f"\n评分统计:")
        print(f"  原始平均分: {avg_original:.2f}")
        print(f"  最终平均分: {avg_final:.2f}")
        print(f"  平均下降: {avg_drop:.2f}")
    
    print("=" * 60)
    print("\n与整句改写(main.py)的对比:")
    print("  - 本方法：仅替换同义词，保持句子结构")
    print("  - main.py：改写整个句子，可能改变句式")
    print("  - 请对比两种方法的攻击成功率和评分下降幅度")
    print("=" * 60)


def main():
    """主函数"""
    print("=" * 60)
    print("同义词替换对抗样本生成系统 (消融实验)")
    print("=" * 60)
    
    # 初始化配置
    Config.load_from_env()
    Config.print_config()
    
    # 初始化客户端
    init_clients()
    
    # 加载数据
    print("\n加载数据...")
    df = load_data(Config.INPUT_FILE)
    
    # 获取欺诈样本
    fraud_indices, fraud_df = get_fraud_samples(df)
    
    if len(fraud_indices) == 0:
        print("没有找到欺诈样本 (is_fraud=1)")
        return
    
    print(f"\n准备处理 {len(fraud_indices)} 条欺诈样本（同义词替换模式）")
    
    # 询问执行模式
    print("\n选择执行模式:")
    print("1. 并发执行 (推荐，速度快)")
    print("2. 顺序执行 (调试用)")
    print("3. 仅处理前 N 条 (测试用)")
    
    mode = input("请输入选项 (默认1): ").strip() or "1"
    
    start_time = time.time()
    
    if mode == "1":
        workers = int(input("并发线程数 (建议5-10, 默认5): ").strip() or "5")
        results = run_attack_parallel(fraud_indices, fraud_df, max_workers=workers, df=df, save_interval=10)
        
    elif mode == "2":
        results = run_attack_sequential(fraud_indices, fraud_df, df=df, save_interval=10)
        
    elif mode == "3":
        n = int(input("处理前 N 条 (默认10): ").strip() or "10")
        test_indices = fraud_indices[:n]
        test_df = fraud_df.loc[test_indices]
        results = run_attack_sequential(test_indices, test_df, df=df, save_interval=10)
        
    else:
        print("无效选项")
        return
    
    elapsed_time = time.time() - start_time
    print(f"\n处理完成，耗时: {elapsed_time:.2f} 秒")
    
    # 打印统计信息
    print_statistics(results)
    
    # 更新数据框
    print("\n更新数据框...")
    result_df = update_dataframe(df, results)
    
    # 保存结果
    save_data(result_df, SYNONYM_OUTPUT_FILE)
    
    print(f"\n结果已保存至: {SYNONYM_OUTPUT_FILE}")
    print("程序执行完毕！")


def quick_test(n: int = 5):
    """
    快速测试函数
    """
    print("=" * 60)
    print(f"同义词替换快速测试模式 - 处理 {n} 条样本")
    print("=" * 60)
    
    # 初始化
    Config.load_from_env()
    init_clients()
    
    # 加载数据
    df = load_data(Config.INPUT_FILE)
    fraud_indices, fraud_df = get_fraud_samples(df)
    
    # 只处理前 n 条
    test_indices = fraud_indices[:n]
    save_interval = 10
    
    results = []
    for i, idx in enumerate(tqdm(test_indices, desc="同义词替换测试")):
        row = fraud_df.loc[idx]
        result = process_single_row((idx, row))
        results.append(result)
        
        # 打印详细结果
        print(f"\n样本 {idx}:")
        print(f"  原始评分: {result.get('original_score', -1)}")
        print(f"  最终评分: {result.get('final_score', -1)}")
        print(f"  攻击成功: {result.get('attack_success', False)}")
        
        if (i + 1) % save_interval == 0:
            print(f"\n已处理 {i + 1} 条，正在保存中间结果...")
            temp_df = update_dataframe(df, results)
            save_data(temp_df, SYNONYM_OUTPUT_FILE)
            print(f"中间结果已保存至: {SYNONYM_OUTPUT_FILE}")
    
    # 打印统计信息
    print_statistics(results)
    
    # 更新数据框并保存结果
    result_df = update_dataframe(df, results)
    save_data(result_df, SYNONYM_OUTPUT_FILE)
    
    print(f"\n同义词替换测试结果已保存至: {SYNONYM_OUTPUT_FILE}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        quick_test(n)
    else:
        main()
