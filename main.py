import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from environment import create_environment
from agent import create_q_table
from train import train_agent
from evaluate import evaluate_agent, evaluate_random_agent
from visualize import visualize_agent

# Create the Taxi environment
env = create_environment()

# Create the visualization environment
visual_env = create_environment(render_mode="rgb_array")

# Create the Q-table
q_table = create_q_table(
    env.observation_space.n,
    env.action_space.n
)

# Training parameters
episodes = 10000
learning_rate = 0.1
discount_factor = 0.99
epsilon = 1.0
epsilon_decay = 0.999
min_epsilon = 0.01

# Train the Q-learning agent
q_table, training_rewards, epsilon, success_rates, average_steps_list = train_agent(
    env,
    q_table,
    episodes,
    learning_rate,
    discount_factor,
    epsilon,
    epsilon_decay,
    min_epsilon
)

evaluation_episodes = 100

# Evaluate the trained agent
average_reward, average_steps, successful_deliveries, success_rate = evaluate_agent(
    env,
    q_table,
    evaluation_episodes
)

# Evaluate the random agent
random_reward, random_steps, random_deliveries, random_success_rate = evaluate_random_agent(
    env,
    evaluation_episodes
)

# Display evaluation results
print("\nEvaluation Results")
print("-------------------------")
print("Average Reward:", average_reward)
print("Average Steps:", average_steps)
print("Successful Deliveries:", successful_deliveries)
print("Success Rate:", success_rate, "%")

# Display random agent results
print("\nRandom Agent Results")
print("-------------------------")
print("Average Reward:", random_reward)
print("Average Steps:", random_steps)
print("Successful Deliveries:", random_deliveries)
print("Success Rate:", random_success_rate, "%")

# Save the trained Q-table
np.save("q_table.npy", q_table)

print("Trained Q-table saved successfully!")

# Calculate average reward every 100 episodes
average_rewards = []

for i in range(0, episodes, 100):
    average = np.mean(training_rewards[i:i + 100])
    average_rewards.append(average)

# Plot the learning curve
episode_numbers = range(100, episodes + 1, 100)

plt.plot(episode_numbers, average_rewards)

plt.title("Q-Learning Training Progress")
plt.xlabel("Training Episodes (in groups of 100)")
plt.ylabel("Average Reward")

plt.savefig("visualizations/learning_curve.png")

plt.show()

# Plot success rate during training
evaluation_episode_numbers = range(100, episodes + 1, 100)

plt.figure()

plt.plot(evaluation_episode_numbers, success_rates)

plt.title("Agent Success Rate During Training")
plt.xlabel("Training Episodes")
plt.ylabel("Success Rate (%)")

plt.savefig("visualizations/success_rate.png")

plt.show()

# Plot average steps during training
plt.figure()

plt.plot(evaluation_episode_numbers, average_steps_list)

plt.title("Average Steps During Training")
plt.xlabel("Training Episodes")
plt.ylabel("Average Steps")

plt.savefig("visualizations/average_steps.png")

plt.show()

# Compare random and trained agents
agents = ["Random Agent", "Trained Agent"]

rewards = [random_reward, average_reward]
success_rates_comparison = [random_success_rate, success_rate]

plt.figure()

plt.bar(agents, rewards)

plt.title("Random Agent vs Trained Agent - Average Reward")
plt.ylabel("Average Reward")

plt.savefig("visualizations/agent_comparison.png")

plt.show()

# Compare agent success rates
plt.figure()

plt.bar(agents, success_rates_comparison)

plt.title("Random Agent vs Trained Agent - Success Rate")
plt.ylabel("Success Rate (%)")

plt.savefig("visualizations/success_rate_comparison.png")

plt.show()

# Compare average steps
steps_comparison = [random_steps, average_steps]

plt.figure()

plt.bar(agents, steps_comparison)

plt.title("Random Agent vs Trained Agent - Average Steps")
plt.ylabel("Average Steps")

plt.savefig("visualizations/steps_comparison.png")

plt.show()

# Visualize the trained taxi agent
visualize_agent(visual_env, q_table)

# Close the visualization environment
visual_env.close()

env.close()