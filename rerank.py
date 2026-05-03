from openai import OpenAI
import os
import httpx
from dotenv import load_dotenv

from constants import SYSTEM_PROMPT_QUERY_RERANKING, USER_PROMPT_QUERY_RERANKING
from pydantic import BaseModel

load_dotenv(override=True)

class DocumentRanking(BaseModel):
    model_config = {"extra": "forbid"}
    order: list[str]


groq = OpenAI(base_url = "https://api.groq.com/openai/v1", api_key = os.environ.get("GROQ_API_KEY"),  default_headers={"Connection": "close"}, http_client=httpx.Client(verify=False))
def call_llm_for_reranking(query, documents):
    text_to_send_llm = ""
    for doc in documents:
        print(f"appending doc id: {doc.id}")
        text_to_send_llm += f"Chunk ID: {doc.id}\n  Chunk Text: {doc.page_content}\n\n"
    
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
    print(f"reranked order response from llm is : {response.choices[0].message.content}")
    ranking = DocumentRanking.model_validate_json(response.choices[0].message.content).order
    
    return ranking 

def get_content_from_reranked_documents(reranked_order, original_documents):
    """
    Extract the top K documents based on the reranked order and combine their content.
    
    Args:
        reranked_order: List of document IDs in order of relevance (most relevant first)
        original_documents: Original list of Document objects
    
    Returns:
        Combined text content of top K documents
    """
    from constants import TOP_K_AFTER_RERANKING
    
    # Create a mapping of document ID to document
    doc_map = {doc.id: doc for doc in original_documents}
    
    # Take top K from reranked order
    top_k_ids = reranked_order[:TOP_K_AFTER_RERANKING]
    
    # Combine content of top K documents
    combined_context = ""
    for index, doc_id in enumerate(top_k_ids, 1):
        if doc_id in doc_map: 
            combined_context += f"[Document {index}]\n{doc_map[doc_id].page_content}\n\n"
        else:
            print(f"WARNING: LLM returned a document ID {doc_id} that was not found in the original documents")
    
    return combined_context.strip() #trim trailing whitespace
    