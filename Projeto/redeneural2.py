import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

sys.stdout.reconfigure(encoding="utf-8")

# ---------- 1. Dados ----------
pasta = os.path.dirname(os.path.abspath(__file__))
caminho = os.path.join(pasta, "cedulas.csv")
dados = np.loadtxt(caminho, delimiter=",", skiprows=1)

X = dados[:, 0:4]
y = dados[:, 4].astype(int)

# ---------- 2. Separar treino e teste ----------
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- 3. Normalizar ----------
normalizador = StandardScaler()
X_treino = normalizador.fit_transform(X_treino)
X_teste = normalizador.transform(X_teste)

# ---------- 4. Criar e treinar a rede ----------
rede = MLPClassifier(
    hidden_layer_sizes=(8,),   # 1 camada oculta com 8 neurônios
    activation="relu",
    max_iter=1000,
    random_state=42,
)
rede.fit(X_treino, y_treino)

# ---------- 5. Resultados ----------
print(f"Acerto no treino: {rede.score(X_treino, y_treino):.1%}")
print(f"Acerto no teste:  {rede.score(X_teste, y_teste):.1%}")

print("\nPrimeiras 5 notas do teste:")
chances = rede.predict_proba(X_teste[:5])[:, 1]
for chance, certa in zip(chances, y_teste[:5]):
    print(f"  chance de classe 1 = {chance:.3f}   resposta certa = {certa}")

# ---------- 6. Desenhar a rede (igual ao anterior) ----------
W1 = rede.coefs_[0]             # pesos entrada -> oculta (4 x 8)
b1 = rede.intercepts_[0]
W2 = rede.coefs_[1][:, 0]       # pesos oculta -> saída (8)
b2 = rede.intercepts_[1][0]

def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def cor_ativacao(v):
    v = float(np.clip(v, 0, 1))
    return (v, v * 0.85, 0)

def desenhar_rede(x, classe_certa, titulo, ax):
    oculta = relu(x @ W1 + b1)
    p = sigmoid(oculta @ W2 + b2)

    ax.set_xlim(-0.6, 3.4)
    ax.set_ylim(-0.8, 8.8)
    ax.axis("off")

    y_ent = np.linspace(1.5, 6.5, 4)
    y_oc = np.linspace(0, 8, 8)
    y_sai = 4.0
    x_ent, x_oc, x_sai = 0.5, 1.5, 2.5

    for i in range(4):
        for j in range(8):
            w = W1[i, j]
            ax.plot([x_ent, x_oc], [y_ent[i], y_oc[j]],
                    color="gold" if w > 0 else "gray",
                    linewidth=min(abs(w) * 1.5, 4), alpha=0.5, zorder=1)
    for j in range(8):
        w = W2[j]
        ax.plot([x_oc, x_sai], [y_oc[j], y_sai],
                color="gold" if w > 0 else "gray",
                linewidth=min(abs(w) * 1.5, 4), alpha=0.5, zorder=1)

    nomes = ["variancia", "assimetria", "curtose", "entropia"]
    for i in range(4):
        ax.scatter(x_ent, y_ent[i], s=900, marker="s",
                   color=cor_ativacao(sigmoid(x[i])), edgecolors="black", zorder=3)
        ax.text(x_ent - 0.15, y_ent[i], f"{nomes[i]}\n{x[i]:+.2f}",
                ha="right", va="center", fontsize=9)

    maior = oculta.max() if oculta.max() > 0 else 1
    for j in range(8):
        ax.scatter(x_oc, y_oc[j], s=700,
                   color=cor_ativacao(oculta[j] / maior), edgecolors="black", zorder=3)

    ax.scatter(x_sai, y_sai, s=1200, color=cor_ativacao(p), edgecolors="black", zorder=3)
    ax.text(x_sai + 0.15, y_sai, f"classe 1\n{p:.1%}", ha="left", va="center", fontsize=10)
    ax.set_title(f"{titulo}  |  resposta certa: classe {classe_certa}")

fig, (ax_esq, ax_dir) = plt.subplots(1, 2, figsize=(16, 6))

i0 = int(np.where(y_teste == 0)[0][0])
i1 = int(np.where(y_teste == 1)[0][0])
desenhar_rede(X_teste[i0], y_teste[i0], f"Nota de teste {i0}", ax_esq)
desenhar_rede(X_teste[i1], y_teste[i1], f"Nota de teste {i1}", ax_dir)

plt.tight_layout()
plt.show()