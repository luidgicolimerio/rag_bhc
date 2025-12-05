import os
from qdrant_client import QdrantClient, models
from dotenv import load_dotenv

load_dotenv()

# Configurar Qdrant
qdrant_api_key = os.getenv("QDRANT_API_KEY")
qdrant_url = os.getenv("QDRANT_URL")

qdrantClient = QdrantClient(
    url=qdrant_url,
    api_key=qdrant_api_key,
    timeout=60.0,
)

collection_name = "notes_collection_corrected"

# Criar índice para subject_id
try:
    qdrantClient.create_payload_index(
        collection_name=collection_name,
        field_name="subject_id",
        field_schema=models.PayloadSchemaType.INTEGER
    )
    print("✅ Índice para subject_id criado com sucesso!")
except Exception as e:
    print(f"Índice já existe ou erro: {e}")

# Função RAG corrigida
def rag_with_patient_filter(proposition: str, subject_id: int, k: int = 5):
    """RAG com filtro por paciente para evitar vazamento de dados"""
    from langchain_huggingface import HuggingFaceEmbeddings
    
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3", 
        encode_kwargs={"normalize_embeddings": True}
    )
    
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

print("✅ Correção aplicada. Execute este script antes de continuar o pipeline.")