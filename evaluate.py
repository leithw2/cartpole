import gymnasium as gym
import numpy as np
import time
import pygame

from neural_critic import NeuralCritic
from neural_actor import NeuralActor
from critic import LinearCritic
from dashboard import Dashboard
from actor import LinearActor

actor = NeuralActor()
critic = NeuralCritic()

actor.load("best_actor.npz")

env = gym.make(
    "CartPole-v1",
    render_mode="human"
)

state, _ = env.reset()

terminated = False
truncated = False

while not (terminated or truncated):

    action, _ = actor.act(state)

    state, _, terminated, truncated, _ = env.step(action)