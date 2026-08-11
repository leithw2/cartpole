import gymnasium as gym
import numpy as np
import time
import pygame

from critic import LinearCritic
from actor import LinearActor  # <-- IMPORTAMOS EL ACTOR
from dashboard import Dashboard

dashboard = Dashboard()
env = gym.make("CartPole-v1", render_mode="human")
clock = pygame.time.Clock()

critic = LinearCritic()
actor = LinearActor(lr=0.0001)  # <-- INICIALIZAMOS EL ACTOR

episodes = 5000

for episode in range(episodes):
    state, _ = env.reset()
    terminated = False
    truncated = False
    total_reward = 0
    step = 0
    
    while not (terminated or truncated):
        # 1. EL ACTOR ELIGE LA ACCIÓN (Reemplaza la política aleatoria)
        action = actor.get_action(state)
        
        # (Omitimos los prints por brevedad)
        
        next_state, reward, terminated, truncated, _ = env.step(action)

        # El Crítico evalúa qué tan buena fue la transición
        delta = critic.td_error(
            state,
            reward,
            next_state,
            terminated
        )
        
        critic.update(state, delta)
        
        # 2. EL ACTOR APRENDE USANDO EL JUICIO DEL CRÍTICO (delta)
        actor.update(state, action, delta)
        
        if step % 10 == 0:
            dashboard.update(critic,state,delta,total_reward,episode)
                        
        state = next_state
        total_reward += reward
        #clock.tick(60)
        step += 1
        time.sleep(0.002)   # 20 ms
    if episode % 100 == 0:
        print(f"Episodio {episode:4d}  Reward = {total_reward:4.0f}")
        
    dashboard.update_reward_plot(total_reward)

env.close()