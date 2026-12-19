'''
Função	O que faz
Sigmoid	z → decimal entre 0 e 1; nas pontas quase não reage
ReLU	z positivo passa direto; z negativo vira 0
Softmax	vários z → porcentagens que somam 100%
Tanh: parecida com a sigmoid, mas vai de −1 a 1 em vez de 0 a 1

cada funcao de ativda é usada em cada camado da rede neural, e cada uma tem sua função especifica, por exemplo a função sigmoid é usada para classificar entre 0 e 1, a função ReLU é usada para ativar apenas os valores positivos, e a função Softmax é usada para normalizar os valores de saída em porcentagens que somam 100%.
'''

import numpy as np

def degrau(z):
    return np.where(z > 0, 1, 0)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivada(z):
    s = sigmoid(z)
    return s * (1 - s)

def tanh(z):
    return np.tanh(z)

def tanh_derivada(z):
    return 1 - np.tanh(z) ** 2

def relu(z):
    return np.maximum(0, z)

def relu_derivada(z):
    return np.where(z > 0, 1, 0)

def leaky_relu(z, alfa=0.01):
    return np.where(z > 0, z, alfa * z)

def softmax(z):
    exp_z = np.exp(z - np.max(z))   # subtrair o máximo evita overflow
    return exp_z / np.sum(exp_z)


z = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
print("z:         ", z)
print("degrau:    ", degrau(z))
print("sigmoid:   ", sigmoid(z).round(3))
print("tanh:      ", tanh(z).round(3))
print("relu:      ", relu(z))
print("leaky_relu:", leaky_relu(z))

print("\nDerivada da sigmoid:", sigmoid_derivada(z).round(3))
print("Derivada da ReLU:   ", relu_derivada(z))

print("\nSoftmax de [2.0, 1.0, 0.1]:", softmax(np.array([2.0, 1.0, 0.1])).round(2))