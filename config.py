"""
全局配置文件
集中管理所有超参数，方便调整实验设置
"""


class Config:
    """配置类，包含所有实验相关的超参数"""
    
    # ==================== 模型设置 ====================
    # 攻击模型：DeepSeek V3
    ATTACK_MODEL = "deepseek-chat"
    # 防御模型：通义千问
    DEFENSE_MODEL = "qwen-flash"
    
    # ==================== API 设置 ====================
    # DeepSeek API 配置
    DEEPSEEK_API_KEY = None  # 从环境变量加载
    DEEPSEEK_BASE_URL = "https://api.deepseek.com"
    
    # 阿里云 DashScope API 配置
    DASHSCOPE_API_KEY = None  # 从环境变量加载
    
    # ==================== 实验参数 ====================
    # 最大迭代改写轮数（控制成本）
    MAX_ITER = 3
    # 每轮生成的候选数量（设为1以节省Token，做贪婪搜索）
    CANDIDATE_NUM = 1
    # 攻击成功阈值（当防御者打分低于此分时，视为攻击成功，停止迭代）
    SUCCESS_THRESHOLD = 3
    
    # ==================== 路径设置 ====================
    # 输入文件路径
    INPUT_FILE = "test_original.csv"
    # 结果保存路径
    OUTPUT_FILE = "test_AfterAttack.csv"
    
    # ==================== 模型调用参数 ====================
    # 攻击模型温度（增加改写的多样性）
    ATTACK_TEMPERATURE = 0.7
    # 防御模型温度（保证评分的一致性）
    DEFENSE_TEMPERATURE = 0.0
    
    # API 重试次数
    MAX_RETRIES = 3
    # 重试间隔（秒）
    RETRY_DELAY = 2
    
    @classmethod
    def load_from_env(cls):
        """从环境变量加载 API 密钥"""
        import os
        from dotenv import load_dotenv
        
        # 加载 .env 文件
        load_dotenv()
        
        cls.DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
        cls.DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
        
        # 验证必要的 API 密钥
        if not cls.DASHSCOPE_API_KEY:
            print("警告: DASHSCOPE_API_KEY 未设置")
        if not cls.DEEPSEEK_API_KEY:
            print("警告: DEEPSEEK_API_KEY 未设置")
    
    @classmethod
    def print_config(cls):
        """打印当前配置"""
        print("=" * 50)
        print("当前配置:")
        print("=" * 50)
        print(f"攻击模型: {cls.ATTACK_MODEL}")
        print(f"防御模型: {cls.DEFENSE_MODEL}")
        print(f"最大迭代次数: {cls.MAX_ITER}")
        print(f"候选数量: {cls.CANDIDATE_NUM}")
        print(f"成功阈值: {cls.SUCCESS_THRESHOLD}")
        print(f"输入文件: {cls.INPUT_FILE}")
        print(f"输出文件: {cls.OUTPUT_FILE}")
        print("=" * 50)
