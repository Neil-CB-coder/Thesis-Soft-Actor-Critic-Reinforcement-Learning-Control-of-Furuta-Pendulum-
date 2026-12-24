import argparse

import numpy as np
import torch

from furuta_env import FurutaEnv
from replay_buffer import ReplayBuffer
from sac_agent import SACAgent


def main():
    parser = argparse.ArgumentParser(
        description="Exercise simulated collection and SAC updates."
    )
    parser.add_argument(
        "--validated",
        action="store_true",
        help="Use the frozen V2 model and measured PWM actuator map.",
    )
    args = parser.parse_args()

    # -------------------------
    # Setup
    # -------------------------

    BATCH_SIZE = 8
    BUFFER_CAPACITY = 1000

    env = FurutaEnv.validated() if args.validated else FurutaEnv()
    print(
        "Environment =",
        "validated V2 coupled model" if args.validated else "original model",
    )

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    # Read action limits from the environment instead of hard-coding them.
    action_low = float(env.action_space.low[0])
    action_high = float(env.action_space.high[0])

    buffer = ReplayBuffer(capacity=BUFFER_CAPACITY)

    agent = SACAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        action_low=action_low,
        action_high=action_high,
    )


    # -------------------------
    # Collect enough real experience
    # -------------------------

    episode_number = 0

    while len(buffer) < BATCH_SIZE:
        episode_number += 1
        state, info = env.reset(seed=episode_number)

        for step_number in range(1000):
            # Random action for integration testing only
            action = env.action_space.sample()

            next_state, reward, terminated, truncated, info = env.step(action)

            # Store the action actually applied by the environment.
            applied_action = np.array(
                [info["applied_action"]],
                dtype=np.float32,
            )

            # For critic bootstrapping, only a true terminal state stops bootstrap.
            # Time-limit truncation still allows bootstrap.
            done = terminated

            buffer.add(
                state,
                applied_action,
                reward,
                next_state,
                done,
            )

            state = next_state

            if terminated or truncated:
                print(f"Episode {episode_number} ended.")
                print("Terminated =", terminated)
                print("Truncated =", truncated)
                print("Steps collected this episode =", step_number + 1)
                break


    print()
    print("Replay buffer length =", len(buffer))

    last_state, last_action, last_reward, last_next_state, last_done = buffer.latest()

    print()
    print("Last stored state:")
    print(last_state)

    print("Last stored action:")
    print(last_action)

    print("Last stored reward:")
    print(last_reward)

    print("Last stored next state:")
    print(last_next_state)

    print("Last stored done:")
    print(last_done)


    # -------------------------
    # Sample a real mini-batch
    # -------------------------

    print()
    print("--- REAL BATCH SAMPLE ---")

    states, actions, rewards, next_states, dones = buffer.sample(
        batch_size=BATCH_SIZE,
    )

    states_tensor = torch.as_tensor(
        states,
        dtype=torch.float32,
        device=agent.device,
    )

    actions_tensor = torch.as_tensor(
        actions,
        dtype=torch.float32,
        device=agent.device,
    )

    rewards_tensor = torch.as_tensor(
        rewards,
        dtype=torch.float32,
        device=agent.device,
    ).unsqueeze(1)

    next_states_tensor = torch.as_tensor(
        next_states,
        dtype=torch.float32,
        device=agent.device,
    )

    dones_tensor = torch.as_tensor(
        dones,
        dtype=torch.float32,
        device=agent.device,
    ).unsqueeze(1)


    # -------------------------
    # Critic target test
    # -------------------------

    with torch.no_grad():
        next_actions, next_log_probs, _ = agent.actor.sample(
            next_states_tensor
        )

        target_q1 = agent.target_critic_1(
            next_states_tensor,
            next_actions,
        )

        target_q2 = agent.target_critic_2(
            next_states_tensor,
            next_actions,
        )

        min_target_q = torch.min(
            target_q1,
            target_q2,
        )

        target_q = (
            rewards_tensor
            + agent.gamma
            * (1.0 - dones_tensor)
            * (
                min_target_q
                - agent.alpha * next_log_probs
            )
        )


    # -------------------------
    # Critic update test
    # -------------------------

    current_q1 = agent.critic_1(
        states_tensor,
        actions_tensor,
    )

    current_q2 = agent.critic_2(
        states_tensor,
        actions_tensor,
    )

    critic_1_loss = torch.nn.functional.mse_loss(
        current_q1,
        target_q,
    )

    critic_2_loss = torch.nn.functional.mse_loss(
        current_q2,
        target_q,
    )

    q1_before = current_q1.detach().clone()
    q2_before = current_q2.detach().clone()

    agent.critic_1_optimizer.zero_grad()
    critic_1_loss.backward()
    agent.critic_1_optimizer.step()

    agent.critic_2_optimizer.zero_grad()
    critic_2_loss.backward()
    agent.critic_2_optimizer.step()

    q1_after = agent.critic_1(
        states_tensor,
        actions_tensor,
    )

    q2_after = agent.critic_2(
        states_tensor,
        actions_tensor,
    )

    critic_1_loss_after = torch.nn.functional.mse_loss(
        q1_after,
        target_q,
    )

    critic_2_loss_after = torch.nn.functional.mse_loss(
        q2_after,
        target_q,
    )


    # -------------------------
    # Actor update test
    # -------------------------

    for param in agent.critic_1.parameters():
        param.requires_grad = False

    for param in agent.critic_2.parameters():
        param.requires_grad = False

    new_actions, log_probs, mean_actions_before = agent.actor.sample(
        states_tensor
    )

    mean_before = mean_actions_before.detach().clone()

    q1_for_actor = agent.critic_1(
        states_tensor,
        new_actions,
    )

    q2_for_actor = agent.critic_2(
        states_tensor,
        new_actions,
    )

    min_q_for_actor = torch.min(
        q1_for_actor,
        q2_for_actor,
    )

    actor_loss = (
        agent.alpha.detach() * log_probs
        - min_q_for_actor
    ).mean()

    agent.actor_optimizer.zero_grad()
    actor_loss.backward()
    agent.actor_optimizer.step()

    with torch.no_grad():
        mean, _ = agent.actor(states_tensor)

        mean_after = (
            torch.tanh(mean)
            * agent.actor.action_scale
            + agent.actor.action_bias
        )

    for param in agent.critic_1.parameters():
        param.requires_grad = True

    for param in agent.critic_2.parameters():
        param.requires_grad = True


    # -------------------------
    # Entropy-temperature update test
    # -------------------------

    alpha_loss = -(
        agent.log_alpha
        * (
            log_probs.detach()
            + agent.target_entropy
        )
    ).mean()

    agent.alpha_optimizer.zero_grad()
    alpha_loss.backward()
    agent.alpha_optimizer.step()


    # -------------------------
    # Results
    # -------------------------

    print()
    print("--- CHECK RESULTS ---")

    print("Batch states shape =", states_tensor.shape)
    print("Batch actions shape =", actions_tensor.shape)
    print("Target Q shape =", target_q.shape)

    print()
    print("Critic 1 changed =", not torch.allclose(q1_before, q1_after))
    print("Critic 2 changed =", not torch.allclose(q2_before, q2_after))

    print()
    print("Critic 1 loss before =", critic_1_loss.item())
    print("Critic 1 loss after  =", critic_1_loss_after.item())
    print("Critic 2 loss before =", critic_2_loss.item())
    print("Critic 2 loss after  =", critic_2_loss_after.item())

    print()
    print(
        "Actor changed =",
        not torch.allclose(mean_before, mean_after),
    )
    print("Actor loss =", actor_loss.item())

    print()
    print("Alpha loss =", alpha_loss.item())
    print("Updated log alpha =", agent.log_alpha.item())
    print("Updated alpha =", agent.alpha.item())


if __name__ == "__main__":
    main()
