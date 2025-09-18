from chains import *

def main():
    """
    Função principal que executa o loop de interação com o usuário.
    """
    print("Olá! Eu sou o AIgente turistico, seu Guia de Viagem Inteligente. Como posso te ajudar hoje?")
    print("(Digite 'sair' para encerrar)")

    while True:
        # 1. Módulo de Entrada: Recebe a consulta do usuário
        query = input("\nSua pergunta: ")
        if query.lower() == 'sair':
            print("Até a próxima viagem!")
            break
        
        # 2. Router Chain: Classifica a intenção
        classificacao = classificacao_chain.invoke({"query": query})
        
        # 3. Roteamento: Seleciona a cadeia especializada
        # Passamos a classificação e a query para a função de roteamento
        info = {"classificacao": classificacao, "query": query}
        target_chain = route(info)
        
        # 4. Execução e Resposta
        print("Gerando resposta...")
        
        # As cadeias de RAG retornam um dicionário com a chave 'answer'
        # As cadeias simples (Tradução e Geral) retornam uma string diretamente
        if target_chain in [translation_chain, general_chain]:
            # Para as cadeias simples, o input é a própria query
            response = target_chain.invoke({"query": query})
            print("\n--- Resposta ---\n")
            print(response)
        else:
            # Para as cadeias de RAG, o input deve ser um dicionário com a chave 'input'
            response = target_chain.invoke({"input": query})
            print("\n--- Resposta ---\n")
            print(response['answer'])

        print("\n------------------")

if __name__ == "__main__":
    main()
