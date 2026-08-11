import numpy as np


class LinearActor:

    def __init__(self):

        # 2 acciones x 4 estados
        self.W = np.random.randn(2, 4) * 0.01

        self.b = np.zeros(2)
    def logits(self, state):
        
        return self.W @ state + self.b
    
    def softmax(self, z):

        z = z - np.max(z)

        exp = np.exp(z)

        return exp / np.sum(exp)
    
    def policy(self, state):

        z = self.logits(state)

        return self.softmax(z)
    
    def action_probability(self, state, action):

        prob = self.policy(state)

        return prob[action]
    
    def act(self, state):

        prob = self.policy(state)

        action = np.random.choice(
            [0,1],
            p=prob
        )

        return action, prob[action]
    
    def update(
        self,
        state,
        action,
        old_prob,
        advantage,
        lr,
        epsilon=0.2):

        prob = self.policy(state)

        new_prob = prob[action]

        ratio = new_prob / (old_prob + 1e-8)

        clipped_ratio = np.clip(
            ratio,
            1.0 - epsilon,
            1.0 + epsilon
        )

        surrogate1 = ratio * advantage

        surrogate2 = clipped_ratio * advantage

        # Si el clipping está activo, no seguimos empujando
        if surrogate2 < surrogate1:
            ratio = clipped_ratio

        target = np.zeros(2)
        target[action] = 1.0

        gradient = np.outer(
            target - prob,
            state
        )

        self.W += lr * ratio * advantage * gradient

        self.b += lr * ratio * advantage * (target - prob)