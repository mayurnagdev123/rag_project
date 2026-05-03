from dotenv import load_dotenv
import os
import httpx
from openai import OpenAI
from constants import SYSTEM_PROMPT_LLM, USER_PROMPT_LLM
load_dotenv(override=True)
groq = OpenAI(base_url = "https://api.groq.com/openai/v1", api_key = os.environ.get("GROQ_API_KEY"),  default_headers={"Connection": "close"}, http_client=httpx.Client(verify=False))

def call_llm(query, context, history=None):
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT_LLM
        }
    ]
    
    # Add conversation history if provided
    if history:
        history = [{"role":h["role"], "content":h["content"]} for h in history]

    messages = [{"role": "system", "content": SYSTEM_PROMPT_LLM}] + history + [{"role": "user", "content": USER_PROMPT_LLM.format(question=query, context=context)}]
    print(f"messages being passed to llm: {messages}")
    response = groq.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages
    )
    return response.choices[0].message.content
