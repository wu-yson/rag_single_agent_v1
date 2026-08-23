# main.py
from memory.memory import CommonMemory
from agent.chat_agent import ChatAgent





test_memory = CommonMemory(session_id="test_session_id_001")
chat_agent = ChatAgent(memory=test_memory)



def run_test():
    while True:
        question = input("请输出内容")
        if question == "end" :
            break
        result = chat_agent.invoke(question)
        print("===== 完整链路输出结果 =====")
        print(result)


if __name__ == "__main__":
    # rag_stores()
    run_test()
