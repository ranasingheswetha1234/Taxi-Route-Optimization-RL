import numpy as np


# Evaluate the trained agent
def evaluate_agent(env, q_table, evaluation_episodes):

    # Track evaluation performance
    total_rewards = []
    total_steps = []
    successful_deliveries = 0

    # Run evaluation episodes
    for episode in range(evaluation_episodes):

        # Reset the environment
        state, info = env.reset()

        # Track this episode
        total_reward = 0
        steps = 0

        # Continue until the episode ends
        while True:

            # Choose the best action using the trained Q-table
            action = np.argmax(q_table[state])

            # Perform the action
            state, reward, terminated, truncated, info = env.step(action)

            # Update reward and step counters
            total_reward += reward
            steps += 1

            # Stop when the episode ends
            if terminated or truncated:
                break

        # Store this episode's results
        total_rewards.append(total_reward)
        total_steps.append(steps)

        # Count successful deliveries
        if terminated:
            successful_deliveries += 1

    # Calculate evaluation metrics
    average_reward = np.mean(total_rewards)
    average_steps = np.mean(total_steps)
    success_rate = (successful_deliveries / evaluation_episodes) * 100

    return average_reward, average_steps, successful_deliveries, success_rate

# Evaluate a random agent
def evaluate_random_agent(env, evaluation_episodes):

    total_rewards = []
    total_steps = []
    successful_deliveries = 0

    # Run evaluation episodes
    for episode in range(evaluation_episodes):

        # Reset the environment
        state, info = env.reset()

        # Track this episode
        total_reward = 0
        steps = 0

        # Continue until the episode ends
        while True:

            # Choose a random action
            action = env.action_space.sample()

            # Perform the action
            state, reward, terminated, truncated, info = env.step(action)

            # Update reward and step counters
            total_reward += reward
            steps += 1

            # Stop when the episode ends
            if terminated or truncated:
                break

        # Store this episode's results
        total_rewards.append(total_reward)
        total_steps.append(steps)

        # Count successful deliveries
        if terminated:
            successful_deliveries += 1

    # Calculate evaluation metrics
    average_reward = np.mean(total_rewards)
    average_steps = np.mean(total_steps)
    success_rate = (successful_deliveries / evaluation_episodes) * 100

    return average_reward, average_steps, successful_deliveries, success_rate
    