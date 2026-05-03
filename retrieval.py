from guardrails import extract_top_10_relevant_docs
from ingestion import get_embeddings, get_existing_vector_store


def extract_documents_from_vectorstore(query):
   embeddings = get_embeddings()
   existing_vector_store = get_existing_vector_store(embeddings)
   all_documents = retrieve_documents_with_score(existing_vector_store, query, 30)
   top_10_relevant_docs = extract_top_10_relevant_docs(all_documents)
   return top_10_relevant_docs

def retrieve_documents_with_score(existing_vector_store, query, k):
    documents = existing_vector_store.similarity_search_with_score(query=query, k=k)
    print(f"Retrieved {len(documents)} documents")
    for doc, score in documents:
       print(f"Document ID: {doc.id} | Document: {doc.page_content}\nScore: {score}\n")
    return documents


