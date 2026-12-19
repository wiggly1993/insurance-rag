import ollama
from openai import OpenAI
from dotenv import load_dotenv


def main_llm_call(question):
    question += " Max 30 wörter!!!"
    response = ollama.chat(
    model="llama3.2:3b",
    messages=[{"role": "user", "content": question}],
    )

    return response.message.content


load_dotenv()
client = OpenAI()

def free_llmapi_call(question):
    question += " Max 30 wörter!!!"
    prompt = {"role": "user", "content":question}
    response = client.chat.completions.create(
        model="auto",
        messages=[prompt]) 

    return response.choices[0].message.content