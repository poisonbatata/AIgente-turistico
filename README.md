# AIgente-turistico

Este é o projeto "AIgente-turistico", um sistema de guia de viagens inteligente desenvolvido para a disciplina de "Inteligência Artificial na Prática", que implementa uma solução usando LangChain, Groq e Pinecone.

## 1. Objetivo do Projeto

O objetivo é desenvolver um sistema que classifica a intenção de uma pergunta de um turista e a direciona para uma cadeia de processamento especializada, utilizando a técnica de RAG (Retrieval-Augmented Generation) para fornecer respostas precisas e personalizadas com base em uma base de conhecimento vetorial.

## 2. Tecnologias Utilizadas

- **LangChain**: Framework para orquestração das cadeias de processamento e da lógica de roteamento.
- **Groq**: Motor de inferência de alta velocidade para o LLM (Llama 3.3).
- **Router Chain (LangChain)**: Componente central que classifica a consulta do usuário e seleciona a cadeia apropriada.
- **Pinecone**: Banco de dados vetorial para a implementação do RAG.
- **RAG (Retrieval-Augmented Generation)**: Técnica para enriquecer as respostas do LLM com informações de uma base de conhecimento externa.

## 3. Estrutura do Projeto

O sistema é modular e consiste em:

1.  **Base de Conhecimento**: Arquivos de texto com informações sobre destinos turísticos (Paris e Rio de Janeiro).
2.  **Script de Indexação (`vector_store.py`)**: Processa a base de conhecimento, gera embeddings e os armazena no Pinecone.
3.  **Cadeias Especializadas (`chains.py`)**: Módulos para tarefas específicas:
    - `ItineraryChain`: Gera roteiros de viagem.
    - `LogisticsChain`: Responde sobre transporte e logística.
    - `LocalInfoChain`: Fornece detalhes sobre locais específicos.
    - `TranslationChain`: Oferece traduções úteis.
4.  **Router Chain (`chains.py`)**: Classifica a pergunta do usuário e direciona para a cadeia correta.
5.  **Aplicação Principal (`main.py`)**: Interface de linha de comando para interagir com o sistema.

## 4. Como Configurar e Executar

### Pré-requisitos

- Python 3.9+
- Contas nas plataformas Groq e Pinecone.

### Passos para Configuração

1.  **Clone o repositório:**
    ```bash
    git clone https://github.com/poisonbatata/AIgente-turistico.git
    cd AIgente-turistico
    ```

2.  **Instale as dependências:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure as chaves de API:**
    - Crie um arquivo chamado `.env` na raiz do projeto.
    - Adicione suas chaves de API da Groq e do Pinecone no arquivo `.env`:
      ```
      GROQ_API_KEY="SUA_CHAVE_GROQ"
      PINECONE_API_KEY="SUA_CHAVE_PINECONE"
      ```

4.  **Popule a Base de Dados Vetorial:**
    - Execute o script `vector_store.py` **uma única vez** para criar o índice no Pinecone e carregar os dados.
    ```bash
    python vector_store.py
    ```
    *Este processo pode levar alguns minutos.*

### Executando a Aplicação

- Para iniciar o guia de viagem interativo, execute o `main.py`:
  ```bash
  python main.py
  ```
- Faça suas perguntas e teste as diferentes funcionalidades. Digite 'sair' para encerrar.
