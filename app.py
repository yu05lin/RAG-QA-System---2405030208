# RAG智能问答系统 | FAISS + 稳定版LangChain 最终可用版
import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# ==================== 全局配置 ====================
VECTOR_DB_DIR = "./faiss_db"
DOC_DIR = "./documents"
LLM_MODEL = "deepseek-r1:7b"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
RETURN_TOP_K = 3

# ==================== 工具函数 ====================
def load_all_docs():
    docs = []
    if not os.path.exists(DOC_DIR):
        os.makedirs(DOC_DIR)
    for file in os.listdir(DOC_DIR):
        file_path = os.path.join(DOC_DIR, file)
        if file.lower().endswith(".pdf"):
            loader = PyPDFLoader(file_path)
            docs.extend(loader.load())
        elif file.lower().endswith(".docx"):
            loader = Docx2txtLoader(file_path)
            docs.extend(loader.load())
    return docs

def create_vector_db():
    st.info("正在解析文档、构建知识库，请稍候...")
    raw_docs = load_all_docs()
    if not raw_docs:
        st.warning("未检测到文档，请先上传PDF/DOCX文件！")
        return None

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    split_docs = splitter.split_documents(raw_docs)

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    db = FAISS.from_documents(split_docs, embeddings)
    db.save_local(VECTOR_DB_DIR)
    st.success(f"✅ 知识库构建完成！共生成 {len(split_docs)} 个文本块")
    return db

def load_vector_db():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    if os.path.exists(VECTOR_DB_DIR):
        db = FAISS.load_local(
            VECTOR_DB_DIR,
            embeddings,
            allow_dangerous_deserialization=True
        )
        return db
    return None

def build_rag_chain(db):
    llm = Ollama(
        model=LLM_MODEL,
        temperature=0.1,
        system="""你必须严格基于参考文档内容回答用户问题。
        如果参考文档中没有相关信息，请直接回复：文档中未找到相关答案。
        禁止编造内容、禁止幻觉，回答简洁准确。"""
    )
    retriever = db.as_retriever(search_kwargs={"k": RETURN_TOP_K})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    return qa_chain

# ==================== Streamlit 界面 ====================
st.set_page_config(page_title="RAG本地知识库问答系统", layout="wide")
st.title("📚 基于本地知识库的RAG智能问答系统")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_db" not in st.session_state:
    st.session_state.vector_db = load_vector_db()
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None

# 侧边栏
with st.sidebar:
    st.header("📁 知识库管理")
    upload_files = st.file_uploader(
        "上传 PDF / DOCX 文档",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )
    if upload_files:
        for f in upload_files:
            save_path = os.path.join(DOC_DIR, f.name)
            with open(save_path, "wb") as out_file:
                out_file.write(f.getbuffer())
        st.success(f"已成功上传 {len(upload_files)} 个文件")

    if st.button("🔨 构建/更新知识库"):
        st.session_state.vector_db = create_vector_db()
        if st.session_state.vector_db:
            st.session_state.rag_chain = build_rag_chain(st.session_state.vector_db)

    st.divider()
    st.subheader("📊 知识库状态")
    if st.session_state.vector_db:
        st.info("✅ 知识库已加载")
    else:
        st.warning("暂无可用知识库")

# 问答区域
st.divider()
st.subheader("💬 问答交互区")
user_question = st.text_input("请输入你的问题：")

if st.button("🚀 开始提问") and user_question.strip():
    if not st.session_state.rag_chain:
        st.error("请先在侧边栏【构建/更新知识库】！")
    else:
        with st.spinner("模型思考中..."):
            result = st.session_state.rag_chain.invoke({"query": user_question})
            answer = result["result"]
            st.session_state.chat_history.append((user_question, answer))
            st.success("🤖 模型回答：")
            st.write(answer)

# 历史对话
st.divider()
st.subheader("📜 对话历史记录")
if st.session_state.chat_history:
    for idx, (q, a) in enumerate(st.session_state.chat_history, 1):
        st.markdown(f"**第{idx}轮**")
        st.markdown(f"👤 问题：{q}")
        st.markdown(f"🤖 回答：{a}")
        st.divider()
else:
    st.info("暂无对话记录")