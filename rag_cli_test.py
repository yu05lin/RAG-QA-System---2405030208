from langchain.chains import RetrievalQA
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

# 全局配置（和你的app.py保持一致）
VECTOR_DB_DIR = "./faiss_db"
LLM_MODEL = "deepseek-r1:7b"
EMBED_MODEL = "nomic-embed-text"

def cli_rag_test():
    # 1. 加载向量库
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    db = FAISS.load_local(
        VECTOR_DB_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    # 2. 加载大模型
    llm = Ollama(
        model=LLM_MODEL,
        temperature=0.1,
        system="""你必须严格基于参考文档内容回答用户问题。
        如果参考文档中没有相关信息，请直接回复：文档中未找到相关答案。
        禁止编造内容、禁止幻觉，回答简洁准确。"""
    )

    # 3. 构建RAG检索链
    retriever = db.as_retriever(search_kwargs={"k": 3})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    # 4. 命令行交互循环（Windows兼容版）
    print("===== 命令行RAG问答（输入exit退出） =====")
    print("提示：输入问题后按回车提问，输入'exit'即可退出程序\n")
    
    while True:
        q = input("请输入问题：")
        # 输入exit退出
        if q.lower() == "exit":
            print("程序结束。")
            break
        
        # 调用RAG链
        result = qa_chain.invoke({"query": q})
        
        print("\n🤖 模型回答：")
        print(result["result"])
        print("-" * 60)

if __name__ == "__main__":
    cli_rag_test()