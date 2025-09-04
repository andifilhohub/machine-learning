import numpy as np

# Exemplo de dados de entrada (X) e saída desejada (y)
X = np.array([
    [1, 1],
    [1, -1],
    [-1, 1],
    [-1, -1]
])
y = np.array([1, -1, -1, -1])  # Saída desejada

# Inicialização dos pesos
w = np.zeros(X.shape[1])

# Algoritmo da Regra de Hebb
for i in range(len(X)):
    w += X[i] * y[i]

print("Pesos finais:", w)

# Função de predição
def predict(x):
    return np.sign(np.dot(x, w))

# Testando a predição
for xi in X:
    print(f"Entrada: {xi}, Predição: {predict(xi)}")
