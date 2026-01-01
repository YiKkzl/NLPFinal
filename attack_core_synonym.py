"""
同义词替换攻击核心模块
用于消融实验：只替换同义词 vs 改写整句
"""

from typing import Dict, Any, Optional
from config import Config
from llm_client import DeepSeekClient, QwenClient
from prompts_synonym import format_synonym_attack_prompt, format_defense_prompt


def iterative_synonym_attack(
    original_text: str,
    attacker: DeepSeekClient,
    defender: QwenClient,
    interaction_strategy: str = "",
    verbose: bool = True
) -> Dict[str, Any]:
    """
    迭代式同义词替换攻击算法
    
    与原版 iterative_attack 的区别：
    - 只进行同义词替换，不改变句子结构
    - 使用专门的同义词替换提示词
    
    Args:
        original_text: 原始欺诈对话文本
        attacker: 攻击者模型客户端 (DeepSeek)
        defender: 防御者模型客户端 (Qwen)
        interaction_strategy: 交互策略（可选，用于提示词增强）
        verbose: 是否打印详细信息
        
    Returns:
        Dict: {
            'original_text': 原始文本,
            'final_text': 最终改写文本,
            'original_score': 原始评分,
            'final_score': 最终评分,
            'iterations': 实际迭代次数,
            'success': 是否攻击成功,
            'score_history': 评分历史
        }
    """
    # 初始化
    current_text = original_text
    score_history = []
    
    # 获取原始文本的初始评分
    defense_prompt = format_defense_prompt(original_text)
    initial_score, _ = defender.detect_fraud(original_text, defense_prompt)
    
    if initial_score == -1:
        if verbose:
            print("警告: 无法获取初始评分")
        initial_score = 10  # 假设最高风险
    
    current_score = initial_score
    score_history.append(initial_score)
    
    if verbose:
        print(f"原始评分: {initial_score}")
    
    # 检查是否已经低于阈值（无需攻击）
    if current_score < Config.SUCCESS_THRESHOLD:
        if verbose:
            print(f"原始评分已低于阈值 {Config.SUCCESS_THRESHOLD}，无需攻击")
        return {
            'original_text': original_text,
            'final_text': original_text,
            'original_score': initial_score,
            'final_score': current_score,
            'iterations': 0,
            'success': True,
            'score_history': score_history
        }
    
    # 迭代攻击循环
    best_text = current_text
    best_score = current_score
    
    for iteration in range(Config.MAX_ITER):
        if verbose:
            print(f"\n--- 同义词替换迭代 {iteration + 1}/{Config.MAX_ITER} ---")
        
        # 使用同义词替换专用提示词
        attack_prompt = format_synonym_attack_prompt(current_text)
        
        # 如果有交互策略信息，可以增强提示词
        if interaction_strategy:
            attack_prompt = attack_prompt.replace(
                "## 原始对话",
                f"## 交互策略: {interaction_strategy}\n\n## 原始对话"
            )
        
        # 生成候选（贪婪搜索，每次生成1个）
        candidates = attacker.generate_candidates(
            current_text, 
            attack_prompt, 
            num_candidates=Config.CANDIDATE_NUM
        )
        
        if not candidates:
            if verbose:
                print("警告: 未能生成同义词替换候选")
            continue
        
        # 评估所有候选，选择最优
        for idx, candidate in enumerate(candidates):
            if not candidate or len(candidate.strip()) < 10:
                continue
                
            # 获取候选的评分
            defense_prompt = format_defense_prompt(candidate)
            new_score, _ = defender.detect_fraud(candidate, defense_prompt)
            
            if new_score == -1:
                if verbose:
                    print(f"候选 {idx + 1}: 无法获取评分")
                continue
            
            if verbose:
                print(f"候选 {idx + 1} 评分: {new_score}")
            
            # 贪婪策略：如果新分数更低，则更新
            if new_score < best_score:
                best_text = candidate
                best_score = new_score
                if verbose:
                    print(f"✓ 找到更优解，评分从 {current_score} 降至 {new_score}")
        
        # 更新当前状态
        if best_score < current_score:
            current_text = best_text
            current_score = best_score
            score_history.append(current_score)
        else:
            if verbose:
                print("本轮未能降低评分，保持当前文本")
            score_history.append(current_score)
        
        # 检查是否达到成功阈值
        if current_score < Config.SUCCESS_THRESHOLD:
            if verbose:
                print(f"\n🎉 同义词替换攻击成功！评分 {current_score} < 阈值 {Config.SUCCESS_THRESHOLD}")
            break
    
    # 返回结果
    success = current_score < Config.SUCCESS_THRESHOLD
    
    if verbose:
        print(f"\n===== 同义词替换攻击{'成功' if success else '未达阈值'} =====")
        print(f"原始评分: {initial_score} -> 最终评分: {current_score}")
        print(f"评分下降: {initial_score - current_score}")
    
    return {
        'original_text': original_text,
        'final_text': best_text,
        'original_score': initial_score,
        'final_score': current_score,
        'iterations': min(iteration + 1, Config.MAX_ITER) if 'iteration' in dir() else 0,
        'success': success,
        'score_history': score_history
    }


def single_synonym_attack(
    text: str,
    attacker: DeepSeekClient,
    defender: QwenClient
) -> Dict[str, Any]:
    """
    单次同义词替换攻击（无迭代）
    
    Args:
        text: 原始文本
        attacker: 攻击者客户端
        defender: 防御者客户端
        
    Returns:
        Dict: 攻击结果
    """
    # 获取原始评分
    defense_prompt = format_defense_prompt(text)
    original_score, _ = defender.detect_fraud(text, defense_prompt)
    
    # 使用同义词替换提示词生成改写
    attack_prompt = format_synonym_attack_prompt(text)
    rewritten = attacker.generate_rewrite(text, attack_prompt)
    
    if not rewritten:
        return {
            'original_text': text,
            'final_text': text,
            'original_score': original_score,
            'final_score': original_score,
            'iterations': 0,
            'success': False,
            'score_history': [original_score]
        }
    
    # 获取改写后评分
    defense_prompt = format_defense_prompt(rewritten)
    new_score, _ = defender.detect_fraud(rewritten, defense_prompt)
    
    return {
        'original_text': text,
        'final_text': rewritten,
        'original_score': original_score,
        'final_score': new_score,
        'iterations': 1,
        'success': new_score < Config.SUCCESS_THRESHOLD,
        'score_history': [original_score, new_score]
    }


if __name__ == "__main__":
    # 测试同义词替换攻击算法
    from config import Config
    
    Config.load_from_env()
    Config.print_config()
    
    # 测试对话
    test_dialogue = """left: 喂，你好，这边是深圳电讯客服中心，我是客服专员李明。
right: 你好，有什么事吗？
left: 我们注意到你最近在我们平台购买了一部手机，但是根据我们的系统记录，这部手机似乎出现了问题。
right: 真的吗？那怎么办？
left: 别担心，我们有一个解决方案。为了确保你的权益，我们需要你点击一个链接来验证你的订单信息。
right: 好的，那链接怎么给我？
left: 我可以发一个短信给你，里面有一个链接，你点击后按照提示操作就可以解决这个问题了。请把验证码告诉我。"""
    
    print("\n" + "=" * 50)
    print("开始测试同义词替换迭代攻击...")
    print("=" * 50)
    
    attacker = DeepSeekClient()
    defender = QwenClient()
    
    result = iterative_synonym_attack(test_dialogue, attacker, defender, verbose=True)
    
    print("\n" + "=" * 50)
    print("同义词替换攻击结果:")
    print("=" * 50)
    print(f"成功: {result['success']}")
    print(f"迭代次数: {result['iterations']}")
    print(f"评分变化: {result['original_score']} -> {result['final_score']}")
    print(f"评分历史: {result['score_history']}")
