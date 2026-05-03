import gradio as gr
from pypdf import PdfReader
from ingestion import process_text_and_store_in_chroma
from llm_call import call_llm
from rerank import call_llm_for_reranking, get_content_from_reranked_documents
from retrieval import extract_documents_from_vectorstore

def read_pdf(file):
    try:
        reader = PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text()
        return text
    except Exception as e:
        return f"Error reading PDF: {e}"

def extract_text_from_file(file):
    file_extension = file and file.split(".")[-1]
    if(file_extension != 'txt' and file_extension != 'pdf'):
        return "Please upload a .txt or .pdf file!!!"

    if file is not None:
        if file_extension == 'pdf':
            contents = read_pdf(file.name) #todo handle pdf reading exception here
        else:
            with open(file, 'r') as f:
                contents = f.read() #todo handle txt file reading exception here 
        return contents
    return "No file uploaded"

def process_file(file):
    contents = extract_text_from_file(file)
    print(f"total length of content: {len(contents)}")
    result = process_text_and_store_in_chroma(contents)
    return result

def retrieve_from_chroma(message, history):
    print(f"will retrieve for query: {message}")
    relevant_docs_from_vectorstore = extract_documents_from_vectorstore(message)
    if not relevant_docs_from_vectorstore:
        return "Nothing relevant found"     
    reranked_order = call_llm_for_reranking(message, relevant_docs_from_vectorstore)
    final_text_content_for_llm = get_content_from_reranked_documents(reranked_order, relevant_docs_from_vectorstore)
    llm_response = call_llm(message, final_text_content_for_llm, history)
    
    return llm_response
    

if __name__ == "__main__":
    with gr.Blocks() as demo:
        with gr.Row():
            gr.Interface(process_file, gr.File(), gr.Textbox())
            
        with gr.Row():
            gr.ChatInterface(
                retrieve_from_chroma,
                title="RAG Query Assistant",
                description="Ask questions about the uploaded document. Conversation history is maintained."
            )
    demo.launch()

'''
ISSUES TO FIX:

the code currently fails when you upload a resume and ask, when did the person <Person_name> win an award
because the retrieved document does not have the name of the person: 

Document: Awards and Certificates
• Annual Champion Award (2024) – Recognized for exceptional ownership and delivery of high-impact engi-
neering solutions.
Score: 0.7068051695823669

if the chunk size was big enough, we would have passed the person's name in the chunk and llm would have been able to answer the question.

FIX: 
call llm with the first 2000 characters of the document to get information about the document context, 
like who it is about or what is talks about. 
then, when passing the final text content to llm for response generation, include this context information.
so eg: first we pass the first 2000 characters of my resume to get context, and then in the final system prompt, we tell the llm that this document is about mayur. 

but this breaks when there's one big pdf having 10 resumes and we ask a question about the last one.

the better way is to call llm per page of the pdf, extract the document metadata and add it per chunk.
then when we are passing the chunks to the llm, we also pass the chunk metadata
so that if i ask what awards did mayur win, and retriever includes the award related info for john smith and
alice as well, the llm knows that it should only include the awards that belong to mayur in the final response. 


Also, currently, we are not handling history of the user's queries. 
eg: what skills is mayur proficient in? 
when did he win the award? //<-- this one fails because the llm doesn't know who "he" is
'''