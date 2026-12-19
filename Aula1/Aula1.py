import numpy as np

x = np.array([0,1,0])
w = np.array([0.6, -0.9, 0.4])
b = +1

z = np.dot(x, w) + b
saida = 1 if z > 0 else 0
print(f"z = {z:.2f} | Saida = {saida}")


"""
ainda nao fizemos nenhum neuro real ne apenas estamos simulando com a matematic
1- ele fica em casa
2- o valor de b seria no entre +0,4  e 1
3- preguça....

"""