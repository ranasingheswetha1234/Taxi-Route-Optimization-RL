# Taxi Route Optimization Using Reinforcement Learning

A reinforcement learning project that trains an intelligent taxi agent using Q-learning to navigate a simulated environment, pick up passengers, and deliver them to their destinations.

## Project Overview

This project explores how Reinforcement Learning can be used to train an agent to make decisions through interaction with an environment.

The taxi agent learns to:

- Navigate a simulated 5×5 grid.
- Locate and pick up a passenger.
- Identify the passenger's destination.
- Deliver the passenger successfully while minimizing unnecessary movements.

The agent is trained using Q-learning, a model-free reinforcement learning algorithm that learns the value of taking different actions in different states.

The project uses the Taxi-v4 environment provided by Gymnasium.

## Technologies Used

- **Python** – Main programming language.
- **Gymnasium** – Provides the Taxi-v4 reinforcement learning environment.
- **NumPy** – Used for Q-table creation, numerical operations, and action selection.
- **Matplotlib** – Used to create training graphs and animate the taxi's journey.
- **Pygame** – Supports visual rendering of the Taxi environment.

## Reinforcement Learning Approach

The project uses **Q-learning**, a model-free reinforcement learning algorithm that enables an agent to learn an optimal policy through trial and error.

### Environment

The Taxi-v4 environment consists of a 5×5 grid in which the taxi must pick up a passenger and deliver them to a designated destination.

- **State Space:** 500 possible states.
- **Action Space:** 6 possible actions (South, North, East, West, Pickup, and Drop-off).
- **Rewards:**
  - +20 for a successful passenger delivery.
  - -1 for each ordinary movement.
  - -10 for an incorrect pickup or drop-off.

### Q-learning

A Q-table is used to store the estimated value of taking each action in each state.

The agent follows an epsilon-greedy strategy:

- **Exploration:** Selects random actions to discover the environment.
- **Exploitation:** Selects the action with the highest estimated Q-value.

During training, the agent updates its Q-values using the Q-learning update rule:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha [r + \gamma \max_{a'} Q(s',a') - Q(s,a)]
$$

Where:

- $s$ = Current state.
- $a$ = Selected action.
- $r$ = Reward received.
- $s'$ = Next state.
- $\alpha$ = Learning rate.
- $\gamma$ = Discount factor.
- $a'$ = Possible action in the next state.

## Training Configuration

The Q-learning agent was trained using the following parameters:

| Parameter | Value |
|---|---:|
| Training Episodes | 10,000 |
| Learning Rate (α) | 0.1 |
| Discount Factor (γ) | 0.99 |
| Initial Epsilon | 1.0 |
| Epsilon Decay | 0.999 |
| Minimum Epsilon | 0.01 |

The agent gradually reduces its exploration rate during training, allowing it to transition from exploring different actions to exploiting learned knowledge.

The trained Q-table is saved as `q_table.npy` for later evaluation and visualization.

## Results and Evaluation

The trained Q-learning agent was evaluated over 100 episodes and compared against a random agent.

### Performance Comparison

| Metric | Random Agent | Trained Agent |
|---|---:|---:|
| Average Reward | -768.28 | 7.96 |
| Average Steps | 195.85 | 13.04 |
| Successful Deliveries | 5 | 100 |
| Success Rate | 5% | 100% |

### Key Findings

- The trained agent achieved a 100% success rate across the 100 evaluation episodes.
- The trained agent completed deliveries in an average of approximately 13 steps.
- The random agent achieved only a 5% success rate.
- The trained agent achieved significantly better rewards and required fewer steps than the random agent.

These results demonstrate the effectiveness of Q-learning in learning a successful policy for the Taxi-v4 environment.

## Visualizations

The project includes visualizations to demonstrate the agent's learning progress and performance.

### 1. Learning Curve

Shows how the agent's average reward changes throughout training.

![Learning Curve](visualizations/learning_curve.png)

### 2. Success Rate During Training

Shows how the agent's delivery success rate improves throughout training.

![Success Rate](visualizations/success_rate.png)

### 3. Average Steps During Training

Shows how the average number of steps changes as the agent learns.

![Average Steps](visualizations/average_steps.png)

### 4. Random Agent vs Trained Agent — Average Reward

Compares the average rewards achieved by both agents.

![Agent Reward Comparison](visualizations/agent_comparison.png)

### 5. Random Agent vs Trained Agent — Success Rate

Compares the delivery success rates of both agents.

![Success Rate Comparison](visualizations/success_rate_comparison.png)

### 6. Random Agent vs Trained Agent — Average Steps

Compares the average number of steps required by both agents.

![Steps Comparison](visualizations/steps_comparison.png)

### 7. Taxi Route Animation

An animated demonstration of the trained Q-learning agent navigating the Taxi-v4 environment, picking up a passenger, and delivering them to the destination.

![Taxi Route Animation](visualizations/taxi_route.gif)

## Project Structure

```text
Taxi_Route_Optimization_RL/
│
├── environment.py       # Creates the Taxi-v4 environment
├── agent.py             # Q-learning agent and Q-table operations
├── train.py             # Trains the agent
├── evaluate.py          # Evaluates trained and random agents
├── visualize.py         # Visualizes the taxi's journey
├── main.py              # Main execution file
│
├── q_table.npy          # Saved trained Q-table
├── requirements.txt     # Project dependencies
│
├── visualizations/
│   ├── learning_curve.png
│   ├── success_rate.png
│   ├── average_steps.png
│   ├── agent_comparison.png
│   ├── success_rate_comparison.png
│   ├── steps_comparison.png
│   └── taxi_route.gif
│
└── README.md            # Project documentation
```

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/ranasingheswetha1234/Taxi_Route_Optimization_RL.git
```
### 2. Navigate to the Project Directory

cd Taxi_Route_Optimization_RL

### 3. Install Dependencies

pip install -r requirements.txt

### 4. Run the Project

python main.py

## Key Learning Outcomes

Through this project, I gained practical experience in:

- Understanding Reinforcement Learning concepts and the Q-learning algorithm.
- Implementing a Q-table to store and update action values.
- Applying epsilon-greedy action selection for exploration and exploitation.
- Training and evaluating an intelligent agent in a simulated environment.
- Comparing a trained agent's performance against a random baseline.
- Visualizing training progress and agent performance using Matplotlib.
