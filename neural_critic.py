import numpy as np


class NeuralCritic:

    def __init__(self,
                 input_size=4,
                 hidden_size=32,
                 lr=0.001,
                 gamma=0.99):  # AGREGADO: gamma para el descuento de recompensas

        self.lr = lr
        self.gamma = gamma

        # Inicialización He / Kaiming
        self.W1 = np.random.randn(hidden_size, input_size) * np.sqrt(2 / input_size)
        self.b1 = np.zeros(hidden_size)

        self.W2 = np.random.randn(hidden_size, hidden_size) * np.sqrt(2 / hidden_size)
        self.b2 = np.zeros(hidden_size)

        self.W3 = np.random.randn(1, hidden_size) * np.sqrt(2 / hidden_size)
        self.b3 = np.zeros(1)
        self.last_loss = 0.0
        self.last_target = 0.0
        self.last_prediction = 0.0
        self.last_td = 0.0
        
    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)
    
    def forward(self, state):
        self.z1 = self.W1 @ state + self.b1
        self.a1 = self.relu(self.z1)

        self.z2 = self.W2 @ self.a1 + self.b2
        self.a2 = self.relu(self.z2)

        self.z3 = self.W3 @ self.a2 + self.b3

        return self.z3[0]
    
    def value(self, state):
        return self.forward(state)

    # AGREGADO: Necesario para el cálculo de deltas en el bucle principal
    def td_error(self, state, reward, next_state, terminated):
        v_current = self.value(state)
        
        if terminated:
            v_next = 0.0
        else:
            v_next = self.value(next_state)
            
        target = reward + self.gamma * v_next
        return target - v_current
    
    def update_target(self, state, target):

        prediction = self.forward(state)

        # Derivada de MSE: d/d(pred) 1/2 * (pred - target)^2 = (pred - target)
        error = prediction - target

        # ---------- Capa 3 ----------
        dW3 = error * self.a2.reshape(1, -1)
        db3 = np.array([error])

        # ---------- Capa 2 ----------
        # CORRECCIÓN: Producto matricial correcto para propagar el error hacia la capa oculta 2
        delta2 = (self.W3.T @ np.array([error])).flatten()
        delta2 *= self.relu_derivative(self.z2)

        dW2 = np.outer(delta2, self.a1)
        db2 = delta2

        # ---------- Capa 1 ----------
        delta1 = self.W2.T @ delta2
        delta1 *= self.relu_derivative(self.z1)

        dW1 = np.outer(delta1, state)
        db1 = delta1

        # ---------- Gradient Descent ----------
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3

        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        
        self.last_prediction = prediction
        self.last_target = target
        self.last_loss = 0.5 * (prediction - target) ** 2
        self.last_td = target - prediction