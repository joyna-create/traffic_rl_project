# train.py
from traffic_env import TrafficEnvironment
from dqn_agent import DQNAgent
from tqdm import trange
import matplotlib.pyplot as plt
import pickle   # <-- add this

env = TrafficEnvironment(max_steps=50)
agent = DQNAgent(state_dim=4, action_dim=2)

EPISODES = 200
rewards_history = []

print("Training started...")

for ep in trange(EPISODES):
    state = env.reset()
    total_reward = 0.0

    while True:
        action = agent.act(state)
        next_state, reward, done, _ = env.step(action)

        agent.remember(state, action, reward, next_state, done)
        agent.train_step()

        state = next_state
        total_reward += reward

        if done:
            break

    rewards_history.append(total_reward)

print("Training finished.")
agent.save("model.pth")
print("Model saved as model.pth")

# --- SAVE REWARDS TO FILE (IMPORTANT!) ---
with open("training_rewards.pkl", "wb") as f:
    pickle.dump(rewards_history, f)

print("📁 Saved reward history to training_rewards.pkl")

# Simple plot (shows after training)
plt.plot(rewards_history)
plt.xlabel("Episode")
plt.ylabel("Total reward (negative = worse)")
plt.title("Training progress")
plt.show()
