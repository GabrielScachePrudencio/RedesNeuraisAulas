w = 13.0
x = 1.0
alvo = 2.0
taxa = 0.1

for passo in range(30):
    previsao = w * x
    perda = (previsao - alvo) ** 2
    inclinacao = 2 * (previsao - alvo) * x

    w = w - taxa * inclinacao

    print(f"Passo {passo + 1}: w = {w:.4f}, perda = {perda:.4f}")