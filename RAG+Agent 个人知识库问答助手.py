# 1. 环境配置与依赖导入
import streamlit as st
from langchain.document_loaders import PyPDFLoader, TextLoader, MarkdownLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.agents import AgentType, initialize_agent, load_tools
from langchain.chat_models import ChatLlama3
from langchain.memory import ConversationBufferMemory

# 2. 初始化基础组件
# 初始化向量化模型（本地部署，无需API密钥）
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# 初始化向量库（本地存储，无需远程部署）
vector_db = Chroma(embedding_function=embeddings, persist_directory="./chroma_db")
vector_db.persist()
# 初始化大模型（Llama3本地版，适配新人实操）
llm = ChatLlama3(model_name="meta-llama/Llama-3-8B-Instruct", temperature=0.3)
# 初始化会话记忆，支持多轮对话
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# 3. 文档上传与处理（核心RAG流程）
st.title("RAG+Agent 个人知识库问答助手")
uploaded_file = st.file_uploader("上传本地文档（PDF/Markdown/TXT）", type=["pdf", "md", "txt"])

if uploaded_file:
    # 保存上传的文档到本地
    with open(f"./uploaded_{uploaded_file.name}", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # 根据文档类型选择对应的加载器
    if uploaded_file.name.endswith(".pdf"):
        loader = PyPDFLoader(f"./uploaded_{uploaded_file.name}")
    elif uploaded_file.name.endswith(".md"):
        loader = MarkdownLoader(f"./uploaded_{uploaded_file.name}")
    else:
        loader = TextLoader(f"./uploaded_{uploaded_file.name}")
    
    # 文档切分（避免文本过长，提升检索准确率）
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    split_docs = text_splitter.split_documents(documents)
    
    # 文档向量化并存入向量库
    vector_db.add_documents(split_docs)
    st.success("文档上传成功，已加入知识库！")

# 4. 初始化RAG+Agent，实现问答功能
# 加载检索工具（连接向量库，实现知识库检索）
tools = load_tools(["vectorstore_query"], vectorstore=vector_db)
# 初始化Agent，结合检索工具和会话记忆
agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
    memory=memory,
    verbose=True  # 显示Agent思考过程，方便调试
)

# 5. 接收用户提问，执行Agent问答
user_question = st.text_input("请输入你的问题（基于上传的知识库）：")
if user_question:
    with st.spinner("正在检索知识库并生成答案..."):
        response = agent.run(user_question)
        st.write("答案：", response)
        # 显示历史对话
        st.subheader("历史对话")
        for msg in memory.chat_memory.messages:
            st.write(f"{msg.type}：{msg.content}")