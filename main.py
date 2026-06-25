from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_core import RAGAgent
import os

app = FastAPI(title="企业智能问答Agent")

# 初始化（把你的PDF放在同目录下，改名为 company_policy.pdf）
agent = RAGAgent(pdf_path="./company_policy.pdf")

class QuestionRequest(BaseModel):
    question: str

@app.post("/chat")
def chat(request: QuestionRequest):
    if not request.question:
        raise HTTPException(status_code=400, detail="问题不能为空")
    try:
        answer = agent.run(request.question)
        return {"code": 200, "data": {"question": request.question, "answer": answer}}
    except Exception as e:
        return {"code": 500, "data": {"error": str(e)}}