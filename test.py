# test.py - 本地调试脚本
from rag_core import RAGAgent

if __name__ == "__main__":
    # 确保你的 company_policy.pdf 在根目录
    print("正在加载知识库，首次运行会构建索引，请稍候...")
    agent = RAGAgent(pdf_path="./company_policy.pdf")

    while True:
        question = input("\n请输入你的问题（输入 q 退出）: ")
        if question.lower() == 'q':
            break
        try:
            answer = agent.run(question)
            print(f"\n🤖 答案：{answer}")
        except Exception as e:
            print(f"❌ 报错：{e}")
def run(self, question: str) -> str:
    inputs = {"question": question}
    # 打印中间状态（调试用）
    state = self.app.invoke(inputs)
    print(f"🔍 生成的问题：{state.get('generated_questions', [])}")  # 加这行
    return state["final_answer"]