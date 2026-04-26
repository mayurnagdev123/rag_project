from openai import OpenAI
import os
import httpx
from dotenv import load_dotenv

from constants import SYSTEM_PROMPT_QUERY_RERANKING, USER_PROMPT_QUERY_RERANKING
from pydantic import BaseModel

load_dotenv(override=True)

class DocumentRanking(BaseModel):
    order: list[int]


groq = OpenAI(base_url = "https://api.groq.com/openai/v1", api_key = os.environ.get("GROQ_API_KEY"),  default_headers={"Connection": "close"}, http_client=httpx.Client(verify=False))
def call_llm_for_reranking(query, documents):
    text_to_send_llm = ""
    for doc in documents:
        text_to_send_llm += f"{doc.id}: {doc.page_content}\n"
    
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT_QUERY_RERANKING
        },
        {
            "role": "user",
            "content": USER_PROMPT_QUERY_RERANKING.format(question=query, chunks_with_id_and_text=text_to_send_llm)
        }
    ]

    response = groq.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "DocumentRanking",
            "schema": DocumentRanking.model_json_schema(),
            "strict": True
        }
    }
    )
    ranking = DocumentRanking.model_validate_json(response.choices[0].message.content).order
    print(f"reranked from llm is : {ranking}")
    
    return ranking 

def getContextOfRerankedDocuments(reranked_docs):
    #todo write code
    pass
    