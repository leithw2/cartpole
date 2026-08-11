import numpy as np

class NeuralActor:

    def __init__(self, input_size=4, hidden_size=32):
        # Inicialización Xavier/He
        self.W1 = np.random.randn(hidden_size, input_size) * np.sqrt(2 / input_size)
        self.b1 = np.zeros(hidden_size)

        self.W2 = np.random.randn(hidden_size, hidden_size) * np.sqrt(2 / hidden_size)
        self.b2 = np.zeros(hidden_size)

        self.W3 = np.random.randn(2, hidden_size) * np.sqrt(2 / hidden_size)
        self.b3 = np.zeros(2)
        
        self.entropy_beta = 0.2
        
        self.last_entropy = 0.0
        self.last_ratio = 1.0
        self.last_advantage = 0.0
        self.last_clip = False
        self.last_action_prob = 0.0
        
    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def softmax(self, z):
        z = z - np.max(z)
        exp = np.exp(z)
        return exp / (np.sum(exp) + 1e-8)
    
    def forward(self, state):
        self.z1 = self.W1 @ state + self.b1
        self.a1 = self.relu(self.z1)

        self.z2 = self.W2 @ self.a1 + self.b2
        self.a2 = self.relu(self.z2)

        self.logits = self.W3 @ self.a2 + self.b3
        self.prob = self.softmax(self.logits)
        return self.prob
    
    def act(self, state):

        prob = self.forward(state)

        # Prevenir NaN o probabilidades no válidas
        prob = np.clip(prob, 1e-8, 1.0 - 1e-8)
        prob = prob / np.sum(prob)

        # Entropía de la política para ESTE estado
        entropy = -np.sum(
            prob * np.log(prob + 1e-8)
        )

        self.last_entropy = entropy

        # Acción según la distribución de la política
        action = np.random.choice(
            [0, 1],
            p=prob
        )

        self.last_action_prob = prob[action]

        return action, prob[action]
    
    def update(self, state, action, old_prob, advantage, lr=0.0003):
        epsilon = 0.2
        self.forward(state)

        entropy = -np.sum(
                    self.prob * np.log(self.prob + 1e-8)
                )
        
        new_prob = self.prob[action]
        ratio = new_prob / (old_prob + 1e-8)
        self.last_ratio = ratio

        self.last_clip = abs(ratio - 1.0) > epsilon
        

        clipped_ratio = np.clip(ratio, 1.0 - epsilon, 1.0 + epsilon)

        # Lógica exacta de PPO: Si el objetivo clipped es menor, el gradiente se anula (clip activo)
        surr1 = ratio * advantage
        surr2 = clipped_ratio * advantage

        if surr1 > surr2:
            # Si estamos en la región recortada, la derivada del objetivo respecto a los pesos es 0
            return

        # Gradiente de log(pi(a|s)) respecto a logits z3:
        # d_z3 = (e_a - prob)
        d_logits = -self.prob.copy()
        d_logits[action] += 1.0

        
        # Derivada del PPO Objective con respecto a los logits:
        # d_L / d_z3 = advantage * (1 / old_prob) * prob * d_logits
        delta3 = (
            ratio * advantage
            + self.entropy_beta * entropy
        ) * d_logits

        # ---------- Backpropagation ----------
        # Capa 3
        dW3 = np.outer(delta3, self.a2)
        db3 = delta3

        # Capa 2
        delta2 = (self.W3.T @ delta3) * self.relu_derivative(self.z2)
        dW2 = np.outer(delta2, self.a1)
        db2 = delta2

        # Capa 1
        delta1 = (self.W2.T @ delta2) * self.relu_derivative(self.z1)
        dW1 = np.outer(delta1, state)
        db1 = delta1

        # Clip de gradientes para evitar explosiones
        max_grad_norm = 1.0
        for grad in [dW3, db3, dW2, db2, dW1, db1]:
            np.clip(grad, -max_grad_norm, max_grad_norm, out=grad)

        # Gradient Ascent
        self.W3 += lr * dW3
        self.b3 += lr * db3

        self.W2 += lr * dW2
        self.b2 += lr * db2

        self.W1 += lr * dW1
        self.b1 += lr * db1
        entropy = -np.sum(
            self.prob * np.log(self.prob + 1e-8)
        )

        self.last_entropy = entropy
        self.last_ratio = ratio
        self.last_advantage = advantage
        self.last_action_prob = new_prob

        self.last_clip = (
            (advantage > 0 and ratio > 1 + epsilon) or
            (advantage < 0 and ratio < 1 - epsilon)
        )
        
    def save(self, filename):
        np.savez(
            filename,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            W3=self.W3,
            b3=self.b3
        )
        
    def load(self, filename):

        data = np.load(filename)

        self.W1 = data["W1"]
        self.b1 = data["b1"]

        self.W2 = data["W2"]
        self.b2 = data["b2"]

        self.W3 = data["W3"]
        self.b3 = data["b3"]