import os
import time
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv

load_dotenv()

# Define o nome do índice no Pinecone
INDEX_NAME = "aigente-turistico"

# Função para inicializar o Pinecone e criar o índice se não existir
def initialize_pinecone():
    """
    Inicializa a conexão com o Pinecone e cria o índice vetorial.
    """
    pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

    # Verifica se o índice já existe. Se sim, deleta para garantir um estado limpo.
    if INDEX_NAME in pc.list_indexes().names():
        print(f"Índice '{INDEX_NAME}' já existe. Deletando para recriar...")
        pc.delete_index(INDEX_NAME)
        time.sleep(5) # Aguarda para garantir que a exclusão foi finalizada

    # Cria um novo índice com a dimensão correta para o modelo de embeddings
    print(f"Criando índice '{INDEX_NAME}'...")
    pc.create_index(
        name=INDEX_NAME,
        dimension=384, 
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

    # Espera até que o índice esteja pronto
    while not pc.describe_index(INDEX_NAME).status["ready"]:
        print("Aguardando o índice ficar pronto...")
        time.sleep(1)
        
    print(f"Índice '{INDEX_NAME}' criado e pronto para uso.")
    return pc

# Função principal para carregar, processar e indexar os dados
def populate_index():
    """
    Carrega os documentos da base de conhecimento, divide em chunks,
    gera os embeddings e os armazena no Pinecone.
    """
    print("Iniciando o processo de indexação da base de conhecimento...")
    
    # 1. Carregar os documentos
    docs_paris = TextLoader("./knowledge_base/paris_info.txt").load()
    docs_rio = TextLoader("./knowledge_base/rio_de_janeiro_info.txt").load()
    all_docs = docs_paris + docs_rio
    print(f"Total de {len(all_docs)} arquivos de conhecimento carregados.")

    # 2. Dividir em chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(all_docs)
    print(f"Documentos divididos em {len(chunks)} chunks.")

    # 3. Gerar embeddings
    print("Inicializando modelo de embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

    # 4. Armazenar no Pinecone
    print(f"Armazenando {len(chunks)} chunks no índice '{INDEX_NAME}' do Pinecone...")

    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=INDEX_NAME
    )
    print("Base de conhecimento indexada com sucesso no Pinecone!")

if __name__ == "__main__":
    initialize_pinecone()
    populate_index()