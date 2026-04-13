# 1. 环境配置与依赖导入
import autogen
from autogen import AssistantAgent, UserProxyAgent
import pinecone

# 2. 初始化向量库（基础配置）
pinecone.init(api_key="api_key", environment="us-west1-gcp")
index = pinecone.Index("autogen-office-assistant")

# 3. 定义多智能体（文档分析师+文案整理员）
# 文档分析师：负责解析文档、提取核心信息
analyst_agent = AssistantAgent(
    name="document_analyst",
    system_message="你是文档分析师，负责解析用户上传的文档，提取核心信息、关键数据和重点内容，整理成简洁的要点，不进行多余修饰，交给文案整理员进一步优化。",
    llm_config={
        "model": "gpt-4o",
        "api_key": "api_key",
        "temperature": 0.3  # 降低随机性，保证信息准确性
    }
)

# 文案整理员：负责将分析师提取的要点，整理成规范、易读的办公文档格式
writer_agent = AssistantAgent(
    name="document_writer",
    system_message="你是文案整理员，接收文档分析师提供的核心要点，按照办公文档规范，整理成结构清晰、语言流畅的总结文档，分点明确，重点突出。",
    llm_config={
        "model": "gpt-4o",
        "api_key": "api_key",
        "temperature": 0.5
    }
)

# 4. 定义用户代理，负责接收用户需求、触发智能体协作
user_proxy = UserProxyAgent(
    name="user_proxy",
    system_message="你是用户代理，负责接收用户的办公需求（文档总结、任务拆解），将需求转发给对应智能体，协调智能体完成任务，最终将结果反馈给用户。",
    human_input_mode="NEVER",  # 无需人工干预，自动运行
    max_consecutive_auto_reply=10,
    code_execution_config={"use_docker": False}  # 新人简化配置，无需Docker
)

# 5. 启动多智能体协作，执行文档总结任务
user_proxy.initiate_chat(
    analyst_agent,
    message="请解析上传的办公文档（文档路径：./office_doc.pdf），提取核心要点，交给文案整理员整理成规范总结文档。"
)

# 6. 智能体协作完成后，输出最终结果
print("多智能体协作完成，最终总结文档：")
print(writer_agent.last_message()["content"])