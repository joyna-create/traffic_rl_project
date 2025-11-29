import matplotlib.pyplot as plt
import pickle

try:
    # Load stored rewards
    with open("training_rewards.pkl", "rb") as f:
        rewards = pickle.load(f)

    plt.figure(figsize=(10,5))
    plt.plot(rewards)
    plt.title("Training progress")
    plt.xlabel("Episode")
    plt.ylabel("Total reward (negative = worse)")
    plt.grid(True)
    plt.show()

except FileNotFoundError:
    print("❌ training_rewards.pkl not found! Run training first.")
