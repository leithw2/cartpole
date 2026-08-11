import math

import pygame
import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
from gymnasium.wrappers import TimeLimit
import numpy as np


class CartPoleCustom(CartPoleEnv):
    def __init__(self, render_mode=None, angle_limit=0.35, x_limit=3.0):
        super().__init__(render_mode=render_mode)

        self.theta_threshold_radians = angle_limit
        self.x_threshold = x_limit

        high = np.array(
            [
                self.x_threshold * 2,
                np.finfo(np.float32).max,
                self.theta_threshold_radians * 2,
                np.finfo(np.float32).max,
            ],
            dtype=np.float32,
        )

        self.observation_space = spaces.Box(-high, high, dtype=np.float32)


def main():
    pygame.init()
    pygame.display.init()

    # Cambia estos valores para probar otras condiciones
    angle_limit = np.pi*2      # más pequeño = más difícil
    max_steps = 500        # más pequeño = menos tiempo por episodio
    x_limit = 3.0

    env = TimeLimit(
        CartPoleCustom(render_mode="human", angle_limit=angle_limit, x_limit=x_limit),
        max_episode_steps=max_steps,
    )

    state, _ = env.reset()

    episode_reward = 0.0
    terminated = False
    truncated = False

    print("Modo manual activado")
    print(f"Ángulo límite: {angle_limit:.3f} rad")
    print(f"Máximo de pasos: {max_steps}")
    print("Teclas: izquierda o A = mover a la izquierda")
    print("Teclas: derecha o D = mover a la derecha")
    print("Tecla: R = reiniciar episodio")
    print("Tecla: ESC = salir")

    while not (terminated or truncated):
        pygame.event.pump()
        keys = pygame.key.get_pressed()

        if keys[pygame.K_ESCAPE]:
            break

        if keys[pygame.K_r]:
            state, _ = env.reset()
            episode_reward = 0.0
            terminated = False
            truncated = False
            continue

        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            action = 0
        elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            action = 1
        else:
            action = 0

        state, reward, terminated, truncated, _ = env.step(action)
        episode_reward += reward

        if terminated or truncated:
            print(f"Fin del episodio. Recompensa: {episode_reward:.1f}")
            state, _ = env.reset()
            episode_reward = 0.0
            terminated = False
            truncated = False

        pygame.time.wait(10)

    env.close()
    pygame.quit()


if __name__ == "__main__":
    main()