"""
Minimal SimpleODE example.
"""
import numpy as np
import matplotlib.pyplot as plt
from ode_rl_environments import ODEEnvironment, ode_models

# Create model and environment
model = ode_models.SimpleODE()
env = ODEEnvironment(model=model, time_step=0.05, max_steps=30)

# ============================================================================== #

# Run episode
obs = env.reset()
rewards = []

for step in range(15):
    action = np.array([0.0])  # No action needed
    obs, reward, done, info = env.step(action)
    rewards.append(reward)
    if done: break

# ============================================================================== #

# Plot results using environment's plotting functionality
env.plot_parameter_history([['x', 'y']])

# Plot rewards separately
plt.figure(figsize=(8, 5))
plt.plot(np.arange(len(rewards)) * 0.05, rewards, 'r-', marker='o', markersize=2)
plt.xlabel('Time', fontsize=12)
plt.ylabel('Reward', fontsize=12)
plt.title('Rewards', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
