import numpy as np
import os 
class LinearCritic:
    
    def __init__(self, alpha=0.001, gamma=0.99):
        self.alpha = alpha
        self.gamma = gamma
        
        # Pesos del modelo lineal
        self.w = np.random.randn(4) * 0.01
        
        # Bias
        self.b = 0.0

      
    def value(self, state):
        """
        V(s) = w^T s + b
        """
        return np.dot(self.w, state) + self.b

    def td_error(self, state, reward, next_state, terminated):
        """
        δ = r + γV(s') − V(s)
        """
        current_value = self.value(state)

        if terminated:
            target = reward
        else:
            target = reward + self.gamma * self.value(next_state)

        delta = target - current_value

        return delta

    def update(self, state, delta):
        """
        w ← w + αδs
        """

        self.w += self.alpha * delta * state

        # Actualización del bias
        self.b += self.alpha * delta
    
    def update_target(self, state, target):

        prediction = self.value(state)

        error = target - prediction

        self.w += self.alpha * error * state

        self.b += self.alpha * error
        


