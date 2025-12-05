def rag_with_patient_filter(proposition: str, subject_id: int, k: int = 5):
    """RAG com filtro por paciente para evitar vazamento de dados"""
    query_vector = embeddings.embed_query(proposition)
    
    # Buscar apenas nas notas do paciente específico
    results = qdrantClient.search(
        collection_name=collection_name,
        query_vector=query_vector,
        limit=k,
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="subject_id",
                    match=models.MatchValue(value=int(subject_id))
                )
            ]
        ),
        with_payload=True
    )
    
    from langchain_core.documents import Document
    docs = []
    for result in results:
        docs.append(Document(
            page_content=result.payload['text'],
            metadata=result.payload
        ))
    
    return docs