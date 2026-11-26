import gymnasium as gym


# Create the Taxi environment
def create_environment(render_mode="ansi"):
    env = gym.make("Taxi-v4", render_mode=render_mode)
    return env