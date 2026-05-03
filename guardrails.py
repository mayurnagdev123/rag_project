from constants import MAX_SIMILARITY_THRESHOLD


def extract_top_10_relevant_docs(documents):
    """
    Extract top 10 most relevant documents from the list of documents.
    Uses a relative threshold: only include docs within 0.5 distance of the best match,
    or take top 10 if fewer docs meet the threshold.
    The documents are already sorted by similarity score in ascending order, with lower scores being more relevant.
    """
    if not documents:
        return []
    
    best_score = documents[0][1]
    print("best score:", best_score)
    
    # If best score is too high, likely no relevant docs exist
    # This threshold should be tuned based on your embedding model
    if best_score > MAX_SIMILARITY_THRESHOLD:
        print(f"Best score {best_score} exceeds relevance threshold. No relevant documents found.")
        return []
    
    top_10_relevant_docs = []
    if (best_score + 0.5 > MAX_SIMILARITY_THRESHOLD):
        threshold = MAX_SIMILARITY_THRESHOLD
    else:
        threshold = best_score + 0.5
    
    for doc, score in documents:
        if score <= threshold:
            top_10_relevant_docs.append(doc)
            if len(top_10_relevant_docs) == 10:
                break
        elif score > threshold: #all documents after this will now have a higher score, so we can break
            break
    
    return top_10_relevant_docs
        