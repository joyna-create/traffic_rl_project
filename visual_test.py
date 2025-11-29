import time
import os
from traffic_env import TrafficEnvironment
from dqn_agent import DQNAgent

# Clear screen function
def clear():
    os.system("cls" if os.name == "nt" else "clear")

# Load environment & trained model
env = TrafficEnvironment(max_steps=50)
agent = DQNAgent(state_dim=4, action_dim=2)
agent.load("model.pth")
agent.epsilon = 0.0   # deterministic

state = env.reset()

print("\nStarting visual simulation...\n")
time.sleep(1)

for step in range(20):
    clear()

    action = agent.act(state)
    next_state, reward, done, _ = env.step(action)

    # Pretty display
    print(f"STEP: {step+1}")
    print(f"ACTION: {'NS GREEN' if action == 0 else 'EW GREEN'}")
    print("\nQUEUE LENGTHS:")

    print(f"  NORTH: {int(state[0])}")
    print(f"  SOUTH: {int(state[1])}")
    print(f"  EAST : {int(state[2])}")
    print(f"  WEST : {int(state[3])}")

    print("\nTRAFFIC LIGHT:")
    if action == 0:
        print("       ↑   ↑  ")
        print("       |   |  ")
        print("       GREEN  ")
        print("← RED         RED →")
    else:
        print("       RED   RED")
        print("← GREEN       GREEN →")

    print("\nReward:", round(reward, 2))

    state = next_state
    time.sleep(1)

print("\nSimulation finished!")