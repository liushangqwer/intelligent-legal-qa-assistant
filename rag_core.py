import os
from typing import List, Dict, TypedDict
from dotenv import load_dotenv
from openai import OpenAI

# ----- 修正后的导入（全部改用新版路径）-----
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 关键修改
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

load_dotenv()

# ========== 1. DeepSeek 客户端 ==========
deepseek_client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

# ========== 2. Embedding 模型（Ollama 本地） ==========
embedding_model = OllamaEmbeddings(model="qwen3-embedding:0.6b-fp16")


# ========== 3. 构建向量库 ==========
def build_vector_store(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    chunks = text_splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(chunks, embedding_model)
    vectorstore.save_local("./faiss_index")
    return vectorstore.as_retriever(search_kwargs={"k": 15})


# ========== 4. 状态定义 ==========
class GraphState(TypedDict):
    question: str
    generated_questions: List[str]
    documents: List
    final_answer: str


# ========== 5. 节点1：多查询生成 ==========
def generate_queries(state: GraphState):
    prompt = f"你是一个擅长提问的AI助手。请根据用户的问题，生成3个语义相近但表达方式不同的问题，用|分隔。\n\n原始问题：{state['question']}"
    response = deepseek_client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        extra_body={"enable_thinking": False}
    )
    content = response.choices[0].message.content
    generated = [q.strip() for q in content.split("|") if q.strip()]
    state["generated_questions"] = [state["question"]] + generated[:3]
    return state


# ========== 6. 节点2：检索（暂不加Rerank，保持简洁） ==========
def retrieve_documents(state: GraphState, retriever):
    all_docs = []
    for q in state["generated_questions"]:
        all_docs.extend(retriever.invoke(q))
    # 去重
    seen = set()
    unique = []
    for d in all_docs:
        if d.page_content not in seen:
            seen.add(d.page_content)
            unique.append(d)
    state["documents"] = unique[:3]  # 取前3个最相关
    return state


# ========== 7. 节点3：生成答案 ==========
def generate_answer(state: GraphState):
    context = "\n\n---\n\n".join([d.page_content for d in state["documents"]])
    system_prompt = "你是一个严谨的问答助手。根据上下文回答用户问题。如果上下文没有相关信息，请回答'抱歉，未找到相关信息'。不要编造事实。"
    user_prompt = f"上下文：{context}\n\n问题：{state['question']}"
    response = deepseek_client.chat.completions.create(
        model="deepseek-v4-pro",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.1,
        extra_body={"enable_thinking": False}
    )
    state["final_answer"] = response.choices[0].message.content
    return state


# ========== 8. 组装 LangGraph ==========
class RAGAgent:
    def __init__(self, pdf_path: str):
        self.retriever = build_vector_store(pdf_path)
        workflow = StateGraph(GraphState)
        workflow.add_node("generate_queries", generate_queries)
        workflow.add_node("retrieve", self._retrieve_wrapper)
        workflow.add_node("generate", generate_answer)
        workflow.set_entry_point("generate_queries")
        workflow.add_edge("generate_queries", "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)
        self.app = workflow.compile()

    def _retrieve_wrapper(self, state):
        return retrieve_documents(state, self.retriever)

    def run(self, question: str) -> str:
        return self.app.invoke({"question": question})["final_answer"]