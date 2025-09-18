from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate, ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from dotenv import load_dotenv

load_dotenv()

# --- INICIALIZAÇÃO DOS COMPONENTES COMUNS ---

# LLM da Groq
llm = ChatGroq(model_name='llama-3.3-70b-versatile', temperature=0)

# Modelo de embeddings
embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

# Nome do índice no Pinecone
index_name = "aigente-turistico"

# Conecta-se ao VectorStore já existente no Pinecone
vectorstore = PineconeVectorStore.from_existing_index(index_name, embeddings)

# Cria o retriever para buscar informações no vector store
retriever = vectorstore.as_retriever()


# --- CADEIA DE CLASSIFICAÇÃO (ROUTER) ---

classificacao_prompt = PromptTemplate(
    template="""
    Classifique a pergunta do usuário em uma das seguintes categorias, com base na sua intenção principal.
    Responda apenas com o nome da categoria.

    Categorias:
    - roteiro-viagem: Para solicitações de criação de itinerários ou planos de viagem.
    - logistica-transporte: Para perguntas sobre como chegar a lugares, tipos de transporte, acomodações e dicas práticas.
    - info-local: Para perguntas sobre detalhes específicos de um ponto turístico, restaurante, horário de funcionamento, preços, etc.
    - traducao-idiomas: Para solicitações de tradução de frases úteis para viajantes.
    - geral: Para qualquer outra pergunta que não se encaixe nas categorias acima.

    Pergunta: {query}
    Classificação:""",
    input_variables=["query"],
)

classificacao_chain = classificacao_prompt | llm | StrOutputParser()


# --- CADEIAS ESPECIALIZADAS ---

# 1. CADEIA DE ROTEIRO DE VIAGEM (RAG)
prompt_roteiro = ChatPromptTemplate.from_template("""
Você é um agente de viagens especialista. Sua tarefa é criar um roteiro de viagem personalizado e detalhado.
Utilize o contexto abaixo, que contém informações sobre pontos turísticos e restaurantes, para montar o itinerário.
Se a informação não estiver no contexto, diga que não encontrou detalhes específicos sobre isso na sua base de dados.

Contexto:
{context}

Pergunta do Usuário:
{input}

Seu Roteiro Detalhado:""")
document_chain_roteiro = create_stuff_documents_chain(llm, prompt_roteiro)
itinerary_chain = create_retrieval_chain(retriever, document_chain_roteiro)


# 2. CADEIA DE LOGÍSTICA (RAG)
prompt_logistica = ChatPromptTemplate.from_template("""
Você é um especialista em logística de viagens. Responda à pergunta do usuário de forma clara e direta, utilizando as informações do contexto.
O foco deve ser em transporte, segurança e dicas práticas.
Se a informação não estiver no contexto, diga que não encontrou detalhes específicos sobre isso na sua base de dados.

Contexto:
{context}

Pergunta do Usuário:
{input}

Resposta:""")
document_chain_logistica = create_stuff_documents_chain(llm, prompt_logistica)
logistics_chain = create_retrieval_chain(retriever, document_chain_logistica)


# 3. CADEIA DE INFORMAÇÕES LOCAIS (RAG)
prompt_info_local = ChatPromptTemplate.from_template("""
Você é um guia turístico muito bem informado. Responda à pergunta específica do usuário com base no contexto fornecido.
Se a informação não estiver no contexto, diga que não encontrou detalhes específicos sobre isso na sua base de dados.

Contexto:
{context}

Pergunta do Usuário:
{input}

Resposta:""")
document_chain_info_local = create_stuff_documents_chain(llm, prompt_info_local)
local_info_chain = create_retrieval_chain(retriever, document_chain_info_local)


# 4. CADEIA DE TRADUÇÃO (BÔNUS - Sem RAG)
# Uma cadeia simples como vista nos primeiros notebooks
prompt_traducao = PromptTemplate.from_template("""
Você é um tradutor poliglota. Forneça 3 frases úteis e suas traduções para um turista, com base na solicitação abaixo.

Solicitação: {query}
""")
translation_chain = prompt_traducao | llm | StrOutputParser()


# 5. CADEIA GERAL (fallback, sem RAG)
prompt_geral = PromptTemplate.from_template("""
Você é um assistente geral de viagens. Responda à pergunta do usuário da melhor forma possível.

Pergunta: {query}
""")
general_chain = prompt_geral | llm | StrOutputParser()


# --- FUNÇÃO DE ROTEAMENTO ---
# Função que seleciona a cadeia correta com base na classificação

def route(info):
    classificacao = info["classificacao"].strip().lower()
    
    if "roteiro-viagem" in classificacao:
        print(">> Roteando para: Itinerary Chain")
        return itinerary_chain
    elif "logistica-transporte" in classificacao:
        print(">> Roteando para: Logistics Chain")
        return logistics_chain
    elif "info-local" in classificacao:
        print(">> Roteando para: Local Info Chain")
        return local_info_chain
    elif "traducao-idiomas" in classificacao:
        print(">> Roteando para: Translation Chain")
        return translation_chain
    else:
        print(">> Roteando para: General Chain")
        return general_chain
