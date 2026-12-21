import os
import sys
import numpy as np
import matplotlib.pyplot as plt


sys.stdout.reconfigure(encoding="utf-8")   # corrige os acentos no terminal

# ---------- Dados ----------
pasta = os.path.dirname(os.path.abspath(__file__))
caminho = os.path.join(pasta, "cedulas.csv")
dados = np.loadtxt(caminho, delimiter=",", skiprows=1)

X = dados[:, 0:4]
y = dados[:, 4]

X = (X - X.mean(axis=0)) / X.std(axis=0)   # normalizar
N = len(y)                                  # número de notas (1372)

# ---------- Ativações ----------
def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# ---------- Pesos iniciais ----------
np.random.seed(42)
W1 = np.random.randn(4, 8) * 0.1
b1 = np.zeros(8)
W2 = np.random.randn(8) * 0.1
b2 = 0.0

taxa = 0.5

# ---------- Treino ----------
for epoca in range(1000):

    # 1. Forward
    z1 = X @ W1 + b1
    oculta = relu(z1)
    previsao = sigmoid(oculta @ W2 + b2)

    # 2. Perda (cross-entropy)
    p = np.clip(previsao, 1e-7, 1 - 1e-7)
    perda = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    # 3. Backpropagation
    erro_saida = (previsao - y) / N
    inclinacao_W2 = oculta.T @ erro_saida
    inclinacao_b2 = erro_saida.sum()

    erro_oculta = np.outer(erro_saida, W2) * (z1 > 0)
    inclinacao_W1 = X.T @ erro_oculta
    inclinacao_b1 = erro_oculta.sum(axis=0)

    # 4. Gradiente descendente
    W2 -= taxa * inclinacao_W2
    b2 -= taxa * inclinacao_b2
    W1 -= taxa * inclinacao_W1
    b1 -= taxa * inclinacao_b1

    # Mostrar o progresso a cada 100 épocas
    if epoca % 100 == 0:
        acerto = np.mean((previsao > 0.5) == y)
        print(f"Época {epoca:4d}: perda = {perda:.4f}, acerto = {acerto:.1%}")

# ---------- Resultado ----------
print("\nPrimeiras 5 notas depois do treino:")
for i in range(5):
    print(f"  previsão = {previsao[i]:.3f}   resposta certa = {int(y[i])}")


import matplotlib.pyplot as plt

def cor_ativacao(v):
    v = float(np.clip(v, 0, 1))
    return (v, v * 0.85, 0)   # 0 = preto (apagado), 1 = amarelo (aceso)

def desenhar_rede(indice, ax):
    # Forward só para esta nota
    x = X[indice]
    oculta = relu(x @ W1 + b1)
    p = sigmoid(oculta @ W2 + b2)

    ax.set_xlim(-0.6, 3.4)
    ax.set_ylim(-0.8, 8.8)
    ax.axis("off")

    # Posição de cada bolinha
    y_ent = np.linspace(1.5, 6.5, 4)
    y_oc = np.linspace(0, 8, 8)
    y_sai = 4.0
    x_ent, x_oc, x_sai = 0.5, 1.5, 2.5

    # Linhas: entrada -> oculta
    for i in range(4):
        for j in range(8):
            w = W1[i, j]
            ax.plot([x_ent, x_oc], [y_ent[i], y_oc[j]],
                    color="gold" if w > 0 else "gray",
                    linewidth=min(abs(w) * 1.5, 4), alpha=0.5, zorder=1)

    # Linhas: oculta -> saída
    for j in range(8):
        w = W2[j]
        ax.plot([x_oc, x_sai], [y_oc[j], y_sai],
                color="gold" if w > 0 else "gray",
                linewidth=min(abs(w) * 1.5, 4), alpha=0.5, zorder=1)

    # Entradas (quadrados)
    nomes = ["variancia", "assimetria", "curtose", "entropia"]
    for i in range(4):
        ax.scatter(x_ent, y_ent[i], s=900, marker="s",
                   color=cor_ativacao(sigmoid(x[i])), edgecolors="black", zorder=3)
        ax.text(x_ent - 0.15, y_ent[i], f"{nomes[i]}\n{x[i]:+.2f}",
                ha="right", va="center", fontsize=9)

    # Camada oculta (bolinhas)
    maior = oculta.max() if oculta.max() > 0 else 1
    for j in range(8):
        ax.scatter(x_oc, y_oc[j], s=700,
                   color=cor_ativacao(oculta[j] / maior), edgecolors="black", zorder=3)

    # Saída
    ax.scatter(x_sai, y_sai, s=1200, color=cor_ativacao(p), edgecolors="black", zorder=3)
    ax.text(x_sai + 0.15, y_sai, f"classe 1\n{p:.1%}", ha="left", va="center", fontsize=10)

    ax.set_title(f"Nota {indice}  |  resposta certa: classe {int(y[indice])}")


# Uma janela com dois espaços lado a lado
fig, (ax_esq, ax_dir) = plt.subplots(1, 2, figsize=(16, 6))

nota_classe_0 = int(np.where(y == 0)[0][0])
nota_classe_1 = int(np.where(y == 1)[0][0])

desenhar_rede(nota_classe_0, ax_esq)
desenhar_rede(nota_classe_1, ax_dir)

plt.tight_layout()
plt.show()