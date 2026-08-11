import gymnasium as gym
import numpy as np
import pygame

from neural_critic import NeuralCritic
from neural_actor import NeuralActor
from dashboard import Dashboard


# ============================================================
# CONFIGURACIÓN
# ============================================================

NUM_ROLLOUTS = 500
ROLLOUT_STEPS = 500

WINDOW = 50
PPO_EPOCHS = 2

ACTOR_LR = 0.0003

GAMMA = 0.99
LAMBDA = 0.95


# ============================================================
# HISTORIAL PARA DASHBOARD
# ============================================================

history = {

    "rollout": [],
    "mean_reward": [],
    "mean_length": [],

    "entropy": [],
    "ratio": [],
    "clip": [],

    "loss": [],
    "td": []
}


# ============================================================
# ACTOR / CRITIC / ENV
# ============================================================

actor = NeuralActor()
critic = NeuralCritic()

env = gym.make("CartPole-v1")

clock = pygame.time.Clock()


# ============================================================
# VARIABLES DE ENTRENAMIENTO
# ============================================================

best_mean_reward = 0

rewards_history = []
lengths_history = []


# ============================================================
# ENTRENAMIENTO
# ============================================================

for rollout in range(NUM_ROLLOUTS):

    # --------------------------------------------------------
    # Buffers del rollout
    # --------------------------------------------------------

    states_buffer = []
    actions_buffer = []
    old_probs_buffer = []

    deltas_buffer = []
    values_buffer = []

    dones_buffer = []
    entropy_buffer = []


    # --------------------------------------------------------
    # Estado inicial
    # --------------------------------------------------------

    state, _ = env.reset()

    episode_reward = 0
    episode_length = 0


    # --------------------------------------------------------
    # RECOLECTAR ROLLOUT
    # --------------------------------------------------------

    for step in range(ROLLOUT_STEPS):

        # Política
        action, old_prob = actor.act(state)

        entropy_buffer.append(actor.last_entropy)

        # Valor actual
        value = critic.value(state)

        # Ejecutar acción
        next_state, reward, terminated, truncated, _ = env.step(action)

        done = terminated or truncated


        # ----------------------------------------------------
        # TD ERROR
        # ----------------------------------------------------

        delta = critic.td_error(
            state,
            reward,
            next_state,
            terminated
        )


        # ----------------------------------------------------
        # GUARDAR TRANSICIÓN
        # ----------------------------------------------------

        states_buffer.append(state.copy())

        actions_buffer.append(action)

        old_probs_buffer.append(old_prob)

        deltas_buffer.append(delta)

        values_buffer.append(value)

        dones_buffer.append(done)


        # ----------------------------------------------------
        # MÉTRICAS DEL EPISODIO
        # ----------------------------------------------------

        episode_reward += reward
        episode_length += 1


        # ----------------------------------------------------
        # TERMINÓ EL EPISODIO
        # ----------------------------------------------------

        if done:

            rewards_history.append(episode_reward)

            lengths_history.append(episode_length)

            episode_reward = 0

            episode_length = 0

            state, _ = env.reset()

        else:

            state = next_state


    # ========================================================
    # ENTROPÍA MEDIA DEL ROLLOUT
    # ========================================================

    entropy_mean = np.mean(entropy_buffer)


    # ========================================================
    # GAE
    # ========================================================

    advantages = np.zeros(len(deltas_buffer))

    gae = 0.0

    for t in reversed(range(len(deltas_buffer))):

        if dones_buffer[t]:

            non_terminal = 0.0

        else:

            non_terminal = 1.0


        gae = (
            deltas_buffer[t]
            + GAMMA * LAMBDA * non_terminal * gae
        )

        advantages[t] = gae


    # ========================================================
    # TARGET DEL CRITIC
    # ========================================================

    targets = (
        advantages
        + np.array(values_buffer)
    )


    # ========================================================
    # NORMALIZAR ADVANTAGES
    # ========================================================

    if len(advantages) > 1:

        advantages = (
            advantages - np.mean(advantages)
        ) / (
            np.std(advantages) + 1e-8
        )


    # ========================================================
    # ACTUALIZAR CRITIC
    # ========================================================

    for state_i, target in zip(
        states_buffer,
        targets
    ):

        critic.update_target(
            state_i,
            target
        )


    # ========================================================
    # PPO
    # ========================================================

    clip_count = 0
    ratio_sum = 0
    update_count = 0


    for epoch in range(PPO_EPOCHS):

        for (
            state_i,
            action_i,
            old_prob_i,
            advantage_i
        ) in zip(
            states_buffer,
            actions_buffer,
            old_probs_buffer,
            advantages
        ):

            actor.update(
                state_i,
                action_i,
                old_prob_i,
                advantage_i,
                lr=ACTOR_LR
            )


            ratio_sum += actor.last_ratio


            if actor.last_clip:

                clip_count += 1


            update_count += 1


    # ========================================================
    # MÉTRICAS PPO
    # ========================================================

    if update_count > 0:

        mean_ratio = (
            ratio_sum / update_count
        )

        clip_fraction = (
            clip_count / update_count
        )

    else:

        mean_ratio = 0

        clip_fraction = 0


    # ========================================================
    # REWARD MEDIO
    # ========================================================

    if len(rewards_history) >= WINDOW:

        mean_reward = np.mean(
            rewards_history[-WINDOW:]
        )

        mean_length = np.mean(
            lengths_history[-WINDOW:]
        )

    else:

        mean_reward = np.mean(
            rewards_history
        ) if rewards_history else 0

        mean_length = np.mean(
            lengths_history
        ) if lengths_history else 0


    # ========================================================
    # GUARDAR MEJOR MODELO
    # ========================================================

    if (
        len(rewards_history) >= WINDOW
        and mean_reward > best_mean_reward
    ):

        best_mean_reward = mean_reward

        actor.save("best_actor.npy")


    # ========================================================
    # DASHBOARD / PROGRESO
    # ========================================================

    if rollout % 10 == 0:

        print(
            f"Rollout {rollout + 1:4d}/{NUM_ROLLOUTS} | "
            f"{100 * (rollout + 1) / NUM_ROLLOUTS:5.1f}% | "
            f"Steps: {(rollout + 1) * ROLLOUT_STEPS:7d} | "
            f"Episodios: {len(rewards_history):4d} | "
            f"Mean: {mean_reward:6.1f} | "
            f"Length: {mean_length:6.1f} | "
            f"Entropy: {entropy_mean:.4f} | "
            f"Ratio: {mean_ratio:.4f} | "
            f"Clip: {clip_fraction * 100:5.1f}%"
        )


        history["rollout"].append(
            rollout
        )

        history["mean_reward"].append(
            mean_reward
        )

        history["mean_length"].append(
            mean_length
        )

        history["entropy"].append(
            entropy_mean
        )

        history["ratio"].append(
            mean_ratio
        )

        history["clip"].append(
            clip_fraction
        )

        history["loss"].append(
            critic.last_loss
        )

        history["td"].append(
            critic.last_td
        )


# ============================================================
# FIN DEL ENTRENAMIENTO
# ============================================================

print(
    f"\nMejor Mean Reward = "
    f"{best_mean_reward:.0f}"
)


# ============================================================
# DASHBOARD
# ============================================================

dashboard = Dashboard(history)

dashboard.show()


# ============================================================
# VISUALIZAR MODELO ENTRENADO
# ============================================================

#actor.load("best_actor.npy")


render_env = gym.make(
    "CartPole-v1",
    render_mode="human"
)

state, _ = render_env.reset()

terminated = False
truncated = False


while not (terminated or truncated):

    action, old_prob = actor.act(state)

    state, _, terminated, truncated, _ = (
        render_env.step(action)
    )

    clock.tick(60)


render_env.close()

env.close()