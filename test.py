# test.py
from traffic_env import TrafficEnvironment
from dqn_agent import DQNAgent

env = TrafficEnvironment(max_steps=50)
agent = DQNAgent(state_dim=4, action_dim=2)
agent.load("model.pth")
agent.epsilon = 0.0   # no exploration in testing

state = env.reset()
print("\n--- Testing trained agent ---\n")
for step in range(50):
    action = agent.act(state)
    next_state, reward, done, _ = env.step(action)
    print(f"Step {step+1:02d} | Action: {action} | State: {next_state} | Reward: {reward:.1f}")
    state = next_state
    if done:
        break

print("\nTesting finished.")