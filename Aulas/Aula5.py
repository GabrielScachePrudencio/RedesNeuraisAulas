'''
Resumo da aula 5
temos aqui duas camadas na primieira foi usada o relu e na segunda a sigmoid, cada camada tem seus pesos e bias, e cada camada recebe a saida da camada anterior como entrada.
o legal é ver que no incio a entrada na primeira camada é [1.0, 2.0] e a saida da primeira camada é [1.0, 0.0, 0.0] e a saida da segunda camada é 0.38, ou seja a rede neural aprendeu a classificar a entrada como 0.38.

'''

import numpy as np

def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = np.array([1.0, 2.0])

# Camada oculta
a = relu(np.dot(x, [0.5, -0.2]) + 0.1)
b = relu(np.dot(x, [-0.3, 0.8]) + 0.0)
c = relu(np.dot(x, [0.7, 0.1]) - 1.0)
oculta = np.array([a, b, c])
print("Saída da camada oculta:", oculta)

# Camada de saída
saida = sigmoid(np.dot(oculta, [1.0, 0.5, -0.4]) - 0.5)
print("Resposta da rede:", round(saida, 2))