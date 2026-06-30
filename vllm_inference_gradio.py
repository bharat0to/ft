import time
import gradio as gr


from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

llm = ChatOpenAI(
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    # temperature=0.7,
    # max_tokens=256,
)


def convert_gradio_history_to_langchain_messages(history, current_message):
    messages = []

    for msg in history:
        if msg['role'] == 'user':
            messages.append(HumanMessage(msg['content'][0]['text']))
        elif msg['role'] == 'assistant':
            messages.append(AIMessage(msg['content'][0]['text']))
        else:
            raise Exception(f"Invalid msg role from gradio: {msg['role']}", msg)

    messages.append(
        HumanMessage(content=current_message)
    )

    return messages


def chat_func(message, history):
    # print("MSG: ", message, history)
    messages = convert_gradio_history_to_langchain_messages(history, message)
    ai_response = llm.invoke(messages)
    return ai_response.content


demo = gr.ChatInterface(
    fn=chat_func,
    title="TinyLlama-1.1B-Chat",
    description="Chat with vLLM model",
)

if __name__ == "__main__":
    demo.launch()
    