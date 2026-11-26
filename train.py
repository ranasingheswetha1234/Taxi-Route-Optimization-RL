from agent import choose_action, update_q_table
from evaluate import evaluate_agent

# Train the Q-learning agent
def train_agent(env, q_table, episodes, learning_rate,
                discount_factor, epsilon, epsilon_decay, min_epsilon):

    training_rewards = []

    success_rates = []

    average_steps_list = []

    evaluation_interval = 100
    evaluation_episodes = 100

    # Run the training episodes
    for episode in range(episodes):

        # Reset the environment
        state, info = env.reset()

        # Track total reward for this episode
        total_reward = 0

        # Continue until the episode ends
        while True:

            # Choose an action
            action = choose_action(state, q_table, epsilon, env.action_space)

            # Save the previous state
            old_state = state

            # Perform the action
            new_state, reward, terminated, truncated, info = env.step(action)

            # Update the Q-table
            update_q_table(
                q_table,
                old_state,
                action,
                reward,
                new_state,
                learning_rate,
                discount_factor,
                terminated
            )

            # Update the current state
            state = new_state

            # Add the reward
            total_reward += reward

            # Stop when the episode ends
            if terminated or truncated:
                break

        # Store the episode's total reward
        training_rewards.append(total_reward)

        # Reduce exploration over time
        epsilon = max(min_epsilon, epsilon * epsilon_decay)

        # Print progress every 100 episodes
        if (episode + 1) % 100 == 0:
            print(f"Episode: {episode + 1}, Total Reward: {total_reward}")

        # Evaluate the agent periodically
        if (episode + 1) % evaluation_interval == 0:

            _, average_steps, _, success_rate = evaluate_agent(
                env, q_table, evaluation_episodes
            )

            success_rates.append(success_rate)
            average_steps_list.append(average_steps)

    return q_table, training_rewards, epsilon, success_rates, average_steps_list