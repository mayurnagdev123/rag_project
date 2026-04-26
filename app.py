import gradio as gr
from pypdf import PdfReader
from ingestion import process_text_and_store_in_chroma
from llm_call import callLlm
from rerank import call_llm_for_reranking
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
            contents = read_pdf(file.name)
        else:
            with open(file, 'r') as f:
                contents = f.read()
        return contents
    return "No file uploaded"

def process_file(file):
    contents = extract_text_from_file(file)
    print(f"total length of content: {len(contents)}")
    result = process_text_and_store_in_chroma(contents)
    return result

def retrieve_from_chroma(query):
    print(f"will retrieve for query: {query}")
    relevant_docs_from_vectorstore = extract_documents_from_vectorstore(query)
    reranked_docs = call_llm_for_reranking(query, relevant_docs_from_vectorstore)
    final_text_content_for_llm = getContextOfRerankedDocuments(reranked_docs)
    if(final_text_content_for_llm == "" or final_text_content_for_llm == None):
        return "Nothing relevant found"
    llm_response = callLlm(query, final_text_content_for_llm)
    
    return llm_response
    

if __name__ == "__main__":
    with gr.Blocks() as demo:
        with gr.Row():
            gr.Interface(process_file, gr.File(), gr.Textbox())
            
        with gr.Row():
            gr.Interface(retrieve_from_chroma, gr.Textbox(), gr.Textbox())
    demo.launch()
    # interface = gr.Interface(process_file, gr.File(), gr.Textbox())
    # interface.launch(inbrowser=False)


    ###
    ###
    # total length of content: 1564 it proof file text
    # Vector store created with 86 documents for 86 chunks
    # chunk size = 0.02 * 1564 = 31.28
    
# will retrieve for query: what is the minimum rent required per month to upload a rental agreement copy?
# Loading weights: 100%|█████████████████████████████████████████████████████████████| 103/103 [00:00<00:00, 3821.57it/s]
# BertModel LOAD REPORT from: sentence-transformers/all-MiniLM-L6-v2
# Key                     | Status     |  | 
# ------------------------+------------+--+-
# embeddings.position_ids | UNEXPECTED |  | 

# Notes:
# - UNEXPECTED:   can be ignored when loading from different task/architecture; not ok if you expect identical arch.
# Retrieved 10 documents
# Document: submitting the proofs for previous employer income.  
  
# • Kindly note Rental agreement copy for the current FY is mandatory if you are submitting rent receipts 
# more than 8333/- per month as investment proof to claim HRA exemption, along with rent receipt.
# Score: 0.7815808057785034

# Document: more than 8333/- per month as investment proof to claim HRA exemption, along with rent receipt.   
  
# • Please do not upload any password protected/ encrypted files as IT proofs. It will not be considered as 
# valid proofs & gets rejected.
# Score: 0.93980473279953

# Document: • Please do not upload any password protected/ encrypted files as IT proofs. It will not be considered as 
# valid proofs & gets rejected.   
  
# • Only valid investment proofs that are submitted on or before the cut-off date will be considered while
# Score: 1.2965261936187744

# Document: Key Points to Remember:  
  
# • All supporting documents that are uploaded should be clearly visible. Documents should neither be 
# tampered with digitally nor should be manipulated in any way.   
  
# • Save your drafts regularly until the final submission. After uploading all the proofs, download Form
# Score: 1.3946863412857056

# Document: • Save your drafts regularly until the final submission. After uploading all the proofs, download Form  
# 12BB, review and print the generated form, sign, scan and upload it under Form 12BB upload option.  
# This is a Mandatory step.
# Score: 1.4048869609832764

# Document: 12BB, review and print the generated form, sign, scan and upload it under Form 12BB upload option.  
# This is a Mandatory step.   
  
# • Please use the future declaration form, which is available under document library, for the investments
# Score: 1.4080078601837158

# Document: This is a Mandatory step.   
  
# • Please use the future declaration form, which is available under document library, for the investments 
# like 80D/LIC/ULIP/80CCC/ELSS/Tuition Fees falling post tax proof collection timelines by submitting 
# along with previous FY paid receipt.
# Score: 1.5292913913726807

# Document: like 80D/LIC/ULIP/80CCC/ELSS/Tuition Fees falling post tax proof collection timelines by submitting 
# along with previous FY paid receipt.   
  
# • Those who have joined after 1st Apr 2025, please refer the FAQ’s under Tax Proof Submission Page for 
# submitting the proofs for previous employer income.
# Score: 1.5634448528289795

# Document: calculating the income tax for Jan, Feb & Mar 2026. However, a separate window will be opened to 
# upload the rejected proofs or insufficiency of documents in MyPay portal during Feb first week.  A 
# separate communication will be shared during that period.
# Score: 1.576879620552063

# Document: valid proofs & gets rejected.   
  
# • Only valid investment proofs that are submitted on or before the cut-off date will be considered while 
# calculating the income tax for Jan, Feb & Mar 2026. However, a separate window will be opened to
# Score: 1.6037278175354004

# demain - check why the best doc in the list has a low score


    ###
    ###