from dotenv import load_dotenv

from constants import SYSTEM_PROMPT_LLM, USER_PROMPT_LLM
load_dotenv(override=True)
groq = OpenAI(base_url = "https://api.groq.com/openai/v1", api_key = os.environ.get("GROQ_API_KEY"),  default_headers={"Connection": "close"}, http_client=httpx.Client(verify=False))

def callLlm(query, userMessage):
    messages = [
        {
            "role" : "system",
            "content" : SYSTEM_PROMPT_LLM
        },
        {
            "role" : "user",
            "content" : USER_PROMPT_LLM.format(question=query, context=userMessage)
        }
    ]
    response = groq.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages
    )
    return response.choices[0].message.content
