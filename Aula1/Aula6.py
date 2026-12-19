import numpy as np

def mse(alvo, previsao):
    return np.mean((alvo - previsao) ** 2)

def cross_entropy(prob_resposta_certa):
    return -np.log(prob_resposta_certa)


# MSE: a rede previu 3 preços de casas (em mil reais)
alvos     = np.array([300, 450, 200])
previsoes = np.array([310, 400, 210])
print("MSE:", mse(alvos, previsoes))

# Cross-entropy: quanto a rede deu para a resposta certa
for p in [0.99, 0.9, 0.59, 0.1, 0.01]:
    print(f"Deu {p:.0%} para a resposta certa -> perda {cross_entropy(p):.2f}")