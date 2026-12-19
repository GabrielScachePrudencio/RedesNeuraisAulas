x = 1.0
alvo = 2.0
w1 = 0.5
w2 = 0.5
taxa = 0.1

for passo in range(30):
    # Forward (ida)
    meio = w1 * x
    previsao = w2 * meio
    perda = (previsao - alvo) ** 2

    # Backward (volta)
    erro_saida = 2 * (previsao - alvo)
    inclinacao_w2 = erro_saida * meio
    erro_meio = erro_saida * w2          # o erro atravessa o w2
    inclinacao_w1 = erro_meio * x

    # Atualizar os pesos
    w2 = w2 - taxa * inclinacao_w2
    w1 = w1 - taxa * inclinacao_w1

    print(f"Passo {passo + 1}: w1 = {w1:.3f}, w2 = {w2:.3f}, perda = {perda:.4f}")