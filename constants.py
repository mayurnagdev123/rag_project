SYSTEM_PROMPT_QUERY_RERANKING = """
You are a document re-ranker.
You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
"""

USER_PROMPT_QUERY_RERANKING = """
"The user has asked the following question:\n\n{question}\n\nOrder all the chunks of text by relevance to the question, from most relevant to least relevant. Include all the chunk ids you are provided with, reranked.\n\n"
"Here are the chunks:\n\n"
{chunks_with_id_and_text}
Reply only with the list of ranked chunk ids, nothing else.
"""

SYSTEM_PROMPT_LLM = """
You are a helpful assistant that answers questions based on the provided context. If you think that the context provided does not answer the question, return a text saying 'Nothing relevant found'. Do not hallucinate or make up answers of your own.
If the user asks a generic question that is not related to the context, return a text saying 'Nothing relevant found'.
Do not provide any additional information or context that is not present in the provided context. 
"""

USER_PROMPT_LLM = """
The user has asked the following question:\n\n{question}\n\n
Here is the context:\n\n
{context}
"""

MAX_SIMILARITY_THRESHOLD = 1.5
TOP_K_AFTER_RERANKING = 5

