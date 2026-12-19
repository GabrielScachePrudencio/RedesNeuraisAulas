import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])   # tabela do AND

w = np.zeros(2)   # começa sem saber nada
b = 0.0
lr = 0.1

for epoca in range(20):
    erros = 0
    for xi, alvo in zip(X, y):
        previsao = 1 if np.dot(xi, w) + b > 0 else 0
        erro = alvo - previsao
        w += lr * erro * xi
        b += lr * erro
        erros += int(erro != 0)
    print(f"Epoca {epoca}: w={w}, b={b:.1f}, erros={erros}")
    if erros == 0:
        print("Aprendeu!")
        break

for xi in X:
    print(xi, "->", 1 if np.dot(xi, w) + b > 0 else 0)