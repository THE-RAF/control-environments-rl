"""
Chemical reactor example using the ode-rl-environments framework.
"""
import numpy as np
import matplotlib.pyplot as plt
from ode_rl_environments import ODEEnvironment, ode_models


def product_reward(model):
    """Simple reward: maximize product C formation."""
    return model.parameters['Nc'] * 10

# Create reactor and environment
reactor = ode_models.ChemicalReactor()
env = ODEEnvironment(
    model=reactor,
    time_step=0.1,
    max_steps=50,
    reward_function=product_reward,
    observation_variables=['Na', 'Nb', 'Nc'],
    action_variables=['vai', 'vbi', 'vci']
)

# Define agent
agent = lambda obs: np.random.uniform(0.0, 2.0, size=(3,))

# ============================================================================== #

# Run RL episode with traditional loop
obs = env.reset()
observations = [obs.copy()]
rewards = []
total_reward = 0.0

for step in range(20):  # Run for 20 steps
    # Agent selects action
    action = agent(obs)
    
    # Environment step
    obs, reward, done, info = env.step(action)
    
    # Store results
    observations.append(obs.copy())
    rewards.append(reward)
    total_reward += reward
    
    # Check if episode is done
    if done:
        break

print(f"Episode finished after {step + 1} steps with total reward: {total_reward:.1f}")

# ============================================================================== #

# Plot results using environment's plotting functionality
env.plot_parameter_history([['Na', 'Nb', 'Nc'], ['vai', 'vbi', 'vci']])

# Plot rewards separately
reward_times = np.arange(len(rewards)) * 0.1
plt.figure(figsize=(8, 5))
plt.plot(reward_times, rewards, 'r-', label='Reward', marker='o', markersize=3)
plt.xlabel('Time (s)', fontsize=12)
plt.ylabel('Reward', fontsize=12)
plt.title('Reward Over Time', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
