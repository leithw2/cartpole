import gymnasium as gym
import numpy as np
import time
import pygame

from critic import LinearCritic
from dashboard import Dashboard
from actor import LinearActor

actor = LinearActor()

state = np.array([
    0.2,
    0.4,
    0.1,
    -0.3
])

# print(actor.logits(state))

# print(actor.policy(state))
dashboard = Dashboard()

#env = gym.make("CartPole-v1")
env = gym.make("CartPole-v1")

clock = pygame.time.Clock()

critic = LinearCritic()

episodes = 10000

best_reward = 0
best_mean_reward = 0
best_w = []
mean_reward = 0
rewards = []
delta = 0

for episode in range(episodes):

    state, _ = env.reset()

    terminated = False
    truncated = False

    total_reward = 0

    step = 0
    
    states = []
    actions = []
    deltas = []
    old_probs = []
    old_prob = []
    
    while not (terminated or truncated):

        

        # Política aleatoria
        action, old_prob = actor.act(state)

        old_probs.append(old_prob)
        
        next_state, reward, terminated, truncated, _ = env.step(action)

        delta = critic.td_error(
            state,
            reward,
            next_state,
            terminated
        )
        
    
        states.append(state.copy())
        actions.append(action)
        deltas.append(delta)
        critic.update(state, delta)

        state = next_state
                
        total_reward += reward
        if best_reward < total_reward:
            best_reward = total_reward
             
        
        # if step % 50 == 1:
            
        #     dashboard.update(
        #                 critic,
        #                 state,
        #                 delta,
        #                 total_reward,
        #                 best_reward,
        #                 episode
        #                 )
        #     pass

        
        #clock.tick(60)
        step += 1
        #time.sleep(0.002)   # 20 ms
    

    advantages = np.zeros(len(deltas))

    gae = 0.0
    epsilon = 0.2
    gamma = critic.gamma
    lam = 0.95

    for t in reversed(range(len(deltas))):

        gae = deltas[t] + gamma * lam * gae

        advantages[t] = gae
    
    ppo_epochs = 5

    for epoch in range(ppo_epochs):
        sum_ratio = 0
        count = 0
        for state, action, old_prob, advantage in zip(states, actions, old_probs, advantages):

            actor.update(
                state,
                action,
                old_prob,
                advantage,
                lr=0.0001
            )
            new_prob = actor.action_probability(state, action)
        
    rewards.append(total_reward)

    if len(rewards) >= 20:
        mean_reward = np.mean(rewards[-20:])
        #print(np.mean(rewards[-100:]))
        if best_mean_reward < mean_reward:
            best_mean_reward = mean_reward
            best_w = actor.W
        if episode % 500 == 0:
            print(
                    f"Episodio {episode:4d}  "
                    f"total_reward = {total_reward:4.0f}  "
                    f"best_mean_reward = {best_mean_reward:4.0f}"
                )
        if best_mean_reward == 500:
            break
                

        
        # if episode % 50 == 0:
    #     dashboard.update(
    #                 critic,
    #                 state,
    #                 delta,
    #                 total_reward,
    #                 best_reward,
    #                 episode
    #                 )
    #     if len(rewards) >= 50:
    #         mean_reward = np.mean(rewards[-50:])
    #         dashboard.update_reward_plot(mean_reward)
    #print("\nPesos aprendidos")

    #print(critic.w)
print(
    f"best_mean_reward = {best_mean_reward:4.0f}"
)
actor.W = best_w
render_env = gym.make("CartPole-v1", render_mode="human")
state, _ = render_env.reset()
terminated, truncated = False, False
while not (terminated or truncated):
    action, old_prob = actor.act(state)
    state, _, terminated, truncated, _ = render_env.step(action)
    clock.tick(60) # Velocidad humana (60 FPS)
render_env.close()
env.close()