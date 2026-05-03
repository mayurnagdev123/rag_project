
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import os
from langchain_chroma import Chroma
from langchain_core.documents import Document

db_name = "vector_db"

def process_text_and_store_in_chroma(text):
    chunks = create_chunks_from_text(text)
    vector_store = create_vector_store_from_chunks(chunks)
    return f"Vector store created with {vector_store._collection.count()} documents for {len(chunks)} chunks"

def create_chunks_from_text(text):
    chunk_size = 500 #todo this should be decided based on the length of the documents and the model's context window
    chunk_overlap = 100 #todo this should be decided based on the length of the documents and the model's context window
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    doc = Document(page_content=text)
    return text_splitter.split_documents([doc]) #because split_documents expects a list of documents

def create_vector_store_from_chunks(chunks):
    embeddings = get_embeddings()
    delete_vector_store_if_already_present(embeddings)
    vector_store = create_vector_store(chunks, embeddings) 
    return vector_store

def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def delete_vector_store_if_already_present(embeddings):
    if(os.path.exists(db_name)):
        existing_vector_store = get_existing_vector_store(embeddings)
        existing_vector_store.delete_collection()


def get_existing_vector_store(embeddings):
    return Chroma(persist_directory = db_name, embedding_function=embeddings)

def create_vector_store(chunks, embeddings):
    vector_store = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=db_name)
    return vector_store



    

