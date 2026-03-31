import tiktoken
from typing import List
from pydantic.v1 import BaseModel, Field 

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain.text_splitter import RecursiveCharacterTextSplitter, NLTKTextSplitter
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate

from dotenv import load_dotenv

load_dotenv()

# Configuração Inicial (Modelos e Tokenizador) 

# 1. Tokenizador (o200k_base) para contar tokens
#  Exatamente como no artigo/código!!!! 
#
tokenizer = tiktoken.get_encoding("o200k_base")

def o200k_token_counter(text: str) -> int:
    """Retorna o número de tokens usando o codificador o200k_base."""
    return len(tokenizer.encode(text))

# 2. Modelo de Embedding (BGE-M3)
#  Também exatamente como no artigo
#
print("Carregando modelo BGE-M3 ")
# Usamos o wrapper do LangChain para o BGE
bge_embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"}, # Mude para "cuda" se tiver GPU
    encode_kwargs={"normalize_embeddings": True},
)
print("Modelo BGE-M3 carregado.")

# 3. LLM para Extração 
# O artigo usou Llama 3.1 70B
# # llm = ChatOllama(model="llama3.1:8b", temperature=0)
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


# ETAPA 1: ANÁLISE SEMÂNTICA RECURSIVA 
# Limite máximo de tokens do artigo
MAX_TOKENS = 128

# 1.A. O divisor semântico primário (Lógica de Percentil)
#
semantic_splitter = SemanticChunker(
    embeddings=bge_embeddings,
    breakpoint_threshold_type="percentile", # Usa o limiar de percentil
    breakpoint_threshold_amount=90         # (90º percentil)
)

# 1.B. O divisor de fallback (Recursivo por Token)
# Usado apenas se um chunk semântico for > MAX_TOKENS
#
token_splitter = RecursiveCharacterTextSplitter(
    chunk_size=MAX_TOKENS,
    chunk_overlap=0,
    length_function=o200k_token_counter # Usa o tokenizador correto!
)

def semantic_recursive_split(text: str) -> List[str]:
    """
    Recria a lógica do VeriFact:
    1. Tenta dividir semanticamente.
    2. Se um chunk for muito grande, aplica um divisor recursivo de token (fallback).
    """
    print("\n Iniciando Etapa 1: Divisão Semântica Recursiva ---")
    
    # 1. Tenta a divisão semântica primeiro
    semantic_chunks = semantic_splitter.split_text(text)
    
    final_chunks = []
    
    # 2. Verifica cada chunk (Lógica recursiva/fallback)
    for chunk in semantic_chunks:
        chunk_token_count = o200k_token_counter(chunk)
        
        if chunk_token_count <= MAX_TOKENS:
            # Caso Base: Chunk é aceito (como no código original)
            #
            print(f"  [OK] Chunk semântico aceito (Tokens: {chunk_token_count})")
            final_chunks.append(chunk)
        else:
            # Caso "Recursivo": Chunk é muito grande, aplica o fallback
            # (Equivalente ao _backup_split_text no código original)
            #
            print(f"  [AVISO] Chunk semântico com {chunk_token_count} tokens é > {MAX_TOKENS}.")
            print("    ... Aplicando fallback (TokenSplitter).")
            
            # Divide o chunk grande em chunks menores de 128 tokens
            fallback_chunks = token_splitter.split_text(chunk)
            final_chunks.extend(fallback_chunks)
            
    print(f"Texto original dividido em {len(final_chunks)} chunks (<= {MAX_TOKENS} tokens).")
    return final_chunks

# ETAPA 2: GERAÇÃO DE PROPOSIÇÕES (Sentenças)

# NLTK para extrair sentenças
sentence_splitter = NLTKTextSplitter()

def generate_sentence_propositions(chunks: List[str]) -> List[str]:
    """
    Aplica a Etapa 2: Pega os chunks de 128 tokens e os quebra em sentenças.
    """
    print("\n Iniciando Etapa 2: Geração de Proposições (Sentenças) ")
    all_sentences = []
    for chunk in chunks:
        # Usa o divisor de sentenças do NLTK via LangChain
        sentences = sentence_splitter.split_text(chunk)
        all_sentences.extend(sentences)
    
    print(f"{len(chunks)} chunks geraram {len(all_sentences)} sentenças.")
    return all_sentences


# ETAPA 3: GERAÇÃO DE PROPOSIÇÕES (Atomic Claims)

# 3.A. Definir o Esquema de Saída (o que queremos extrair)
# 
class AtomicClaim(BaseModel):
    """
    Um único "Atomic Claim" que encapsula uma relação Sujeito-Objeto-Predicado.
   
    """
    subject: str = Field(description="O sujeito da afirmação")
    predicate: str = Field(description="O predicado ou a ação (verbo)")
    object: str = Field(description="O objeto da afirmação")
    
class ClaimList(BaseModel):
    """Uma lista de Atomic Claims extraídos do texto."""
    claims: List[AtomicClaim]

# 3.B. Criar o Prompt (Fiz como base no Apêndice A.3 do artigo)
#
from langchain.prompts import ChatPromptTemplate

prompt_template = ChatPromptTemplate.from_messages([
    ("system", 
     # Baseado no prompt de sistema original (A.3.1)
     "You are a physician tasked with extracting atomic claims from different text reference sources to represent the information in the text as a list of atomic claims. "
     
     # Instruções de Definição e Decomposição (A.3.3)
     "**DEFINITION:** An atomic claim is a phrase or sentence that makes a **single assertion**. Atomic claims are **indivisible** and cannot be decomposed into more fundamental claims. "
     "All claims must have a Subject, Object, and Predicate. "
     
     # Instruções de Granularidade (Para Forçar os 30 Claims):
     "**GRANULARITY RULE:** When a sentence describes multiple items (e.g., lists or conjunctions like 'and', 'or', ',') under the same Subject and Predicate, "
     "you MUST break it down into **multiple, distinct atomic claims**, one for each item. This ensures maximum coverage and granularity. All claims must be unambiguous (avoid pronouns)."
    ),
    ("human", "Text to extract claims:\n{text}")
])


def display_claims_per_line(claims: List[AtomicClaim]):
    """Exibe cada Atomic Claim numa linha separada com formatação clara."""
    print("\n--- Saída Formatada: Atomic Claims por Linha ---")
    print(f"Total de Claims Gerados: {len(claims)}\n")
    
    for i, claim in enumerate(claims):
        # A formatação é baseada nos campos definidos na classe AtomicClaim
        print(f"CLAIM {i+1:02d}:")
        print(f"  Sujeito:    {claim.subject}")
        print(f"  Predicado:  {claim.predicate}")
        print(f"  Objeto:     {claim.object}")
        print("-" * 30)


# 3.C. Criar a Cadeia de Extração (Extraction Chain)
# Liguei o LLM ao esquema de saída Pydantic -- >> TODO: Verificar para adaptar ao Pipeline do Luidgi
extraction_chain = prompt_template | llm.with_structured_output(ClaimList)

def generate_atomic_claims(chunks: List[str]) -> List[AtomicClaim]:
    """
    Aplica a Etapa 3: Pega os chunks de 128 tokens e extrai Atomic Claims estruturados.
    """
    print("\n--- Iniciando Etapa 3: Geração de Proposições (Atomic Claims) ---")
    
    all_claims = []
    
    # Processa os chunks em batch para eficiência
    # .batch() do LangChain para processar todos os chunks em paralelo
    print(f"Processando {len(chunks)} chunks para extração de claims (em batch)...")
    
    batch_inputs = [{"text": chunk} for chunk in chunks]
    batch_results = extraction_chain.batch(batch_inputs)
    
    for result in batch_results:
        all_claims.extend(result.claims)
        
    print(f"{len(chunks)} chunks geraram {len(all_claims)} atomic claims.")
    return all_claims

# Executando o Pipeline Completo 

# Texto de exemplo (baseado na Figura 2A)
document_text = """
The patient, a 77-year-old male, was admitted with a diagnosis of acute cholangitis, 
presenting with nausea, vomiting, and abdominal pain, and a history of coronary artery 
disease, atrial fibrillation, cardiomyopathy, and chronic obstructive pulmonary disease. 
Initial imaging revealed gallstones, and the patient underwent a series of interventions, 
including fluid boluses, IV antibiotics, and a central line placement. 
Due to worsening septic shock, the patient required vasopressors and was intubated. 
An ERCP procedure was performed, which revealed pus, sludge, and stones in the common 
bile duct, and a stent was placed for drainage.
"""
# NOVO TEXTO DE ENTRADA COMPLETO (Baseado no Apêndice A.1.1)
document_text_completo = """
The patient, a 77-year-old male, was admitted with a diagnosis of acute cholangitis, 
presenting with nausea, vomiting, and abdominal pain, and a history of coronary artery disease, atrial fibrillation,
cardiomyopathy, and chronic obstructive pulmonary disease. Initial imaging revealed gallstones, and the patient underwent 
a series of interventions, including fluid boluses, IV antibiotics, and a central line placement. Due to worsening septic 
shock, the patient required vasopressors and was intubated. An ERCP procedure was performed, which revealed pus, sludge, 
and stones in the common bile duct, and a stent was placed for drainage. Post-procedure, the patient's condition improved,
 with stabilization of blood pressure, improvement in abdominal pain, and eventual weaning off vasopressors. The patient 
was extubated and transferred to the floor, where he continued to receive treatment for sepsis, acute renal failure, and
 pain control, with plans for repeat ERCP in 4 weeks.
"""

# ETAPA 1:
chunks_128_tokens = semantic_recursive_split(document_text_completo)
# print("\nChunks de 128 tokens:", chunks_128_tokens)

# ETAPA 2 (Alternativa A):
sentence_propositions = generate_sentence_propositions(chunks_128_tokens)
# print("\nProposições (Sentenças):", sentence_propositions[:5])

# ETAPA 3 (Alternativa B):
atomic_propositions = generate_atomic_claims(chunks_128_tokens)
# print("\nProposições (Atomic Claims):", atomic_propositions)

# 3. EXIBIÇÃO FINAL
display_claims_per_line(atomic_propositions)