import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Visualize one episode using the trained agent
def visualize_agent(env, q_table):

    frames = []

    state, info = env.reset()

    frames.append(env.render())

    while True:

        # Choose the best action from the Q-table
        action = np.argmax(q_table[state])

        # Perform the action
        state, reward, terminated, truncated, info = env.step(action)

        # Save the environment image
        frames.append(env.render())

        if terminated or truncated:
            break

    # Create the animation
    figure, axis = plt.subplots()

    image = axis.imshow(frames[0])

    axis.set_title("Trained Taxi Agent - Route Visualization")
    axis.axis("off")

    def update(frame):
        image.set_data(frame)
        return [image]

    animation = FuncAnimation(
        figure,
        update,
        frames=frames,
        interval=500,
        blit=True,
        repeat=False
    )

    # Save the animation as a GIF
    animation.save(
        "visualizations/taxi_route.gif",
        writer="pillow",
        fps=2
    )
    
    plt.show()