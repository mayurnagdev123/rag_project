def extract_top_10_relevant_docs(documents):
    """
    Extract top 10 most relevant documents from the list of documents.
    Uses a relative threshold: only include docs within 0.5 distance of the best match,
    or take top 10 if fewer docs meet the threshold.
    """
    if not documents:
        return []
    
    top_10_relevant_docs = []
    best_score = documents[0][1]
    print("best score:", best_score)
    threshold = best_score + 0.5
    
    for doc, score in documents:
        if score <= threshold:
            top_10_relevant_docs.append(doc)
        if len(top_10_relevant_docs) == 10:
            break
    
    return top_10_relevant_docs
        