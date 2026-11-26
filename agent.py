import numpy as np


# Create the Q-table
def create_q_table(state_space_size, action_space_size):
    return np.zeros((state_space_size, action_space_size))

# Choose an action
def choose_action(state, q_table, epsilon, action_space):

    if np.random.random() < epsilon:
        return action_space.sample()

    else:
        return np.argmax(q_table[state])

# Update the Q-table
def update_q_table(q_table, old_state, action, reward, new_state,
                   learning_rate, discount_factor, terminated):

    next_max = np.max(q_table[new_state])

    if terminated:
        q_table[old_state, action] += learning_rate * (
            reward - q_table[old_state, action]
        )

    else:
        q_table[old_state, action] += learning_rate * (
            reward + discount_factor * next_max - q_table[old_state, action]
        )