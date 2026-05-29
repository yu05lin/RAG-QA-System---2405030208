\# 基于本地知识库的RAG智能问答系统

\## 项目信息

\- 作者：yjh

\- 学号：2405030208



\## 项目简介

本项目基于 Ollama 本地大模型、LangChain 框架与 Streamlit 前端搭建私有化 RAG 智能问答系统。系统支持 PDF、DOCX 文档解析、文本分块、FAISS 向量化检索、智能问答交互，有效降低大模型幻觉问题，实现基于私有知识库的精准问答功能。



\## 环境要求

\- 操作系统：Windows 10 / Windows 11

\- Python 版本：3.9 \~ 3.10

\- 依赖服务：Ollama（本地部署并启动）



\## 模型依赖

项目运行前需本地拉取两个模型：

```bash

ollama pull deepseek-r1:7b

ollama pull nomic-embed-text

