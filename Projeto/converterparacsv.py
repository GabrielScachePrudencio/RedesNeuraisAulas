import os
import numpy as np

pasta = os.path.dirname(os.path.abspath(__file__))
arquivo_txt = os.path.join(pasta, "data_banknote_authentication.txt")
arquivo_csv = os.path.join(pasta, "cedulas.csv")

# 1. Lê o .txt
dados = np.loadtxt(arquivo_txt, delimiter=",")

# 2. Salva como .csv, com cabeçalho
cabecalho = "variancia,assimetria,curtose,entropia,classe"

np.savetxt(
    arquivo_csv,
    dados,
    delimiter=",",
    header=cabecalho,
    comments="",
    fmt=["%.5f", "%.5f", "%.5f", "%.5f", "%d"],
)

print("CSV criado em:", arquivo_csv)
print("Linhas salvas:", len(dados))