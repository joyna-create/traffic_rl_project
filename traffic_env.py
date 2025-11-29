# traffic_env.py
import numpy as np
import random

class TrafficEnvironment:
    def __init__(self, max_steps=50):
        self.max_steps = max_steps
        self.reset()

    def reset(self):
        # simple starting queues (floats)
        self.state = np.array([
            random.randint(3, 8),  # lane N
            random.randint(3, 8),  # lane S
            random.randint(3, 8),  # lane E
            random.randint(3, 8)   # lane W
        ], dtype=np.float32)
        self.t = 0
        return self.state

    def step(self, action):
        """
        action: 0 => NS green (N & S cars pass), 1 => EW green (E & W pass)
        returns: next_state (np.float32), reward (float), done (bool), info (dict)
        """
        # random arrivals: 0-2 cars per lane
        arrivals = np.random.randint(0, 3, size=4)

        # departures depending on green: up to 3 cars leave from green lanes
        departures = np.array([0,0,0,0])
        if action == 0:
            departures[0] = min(self.state[0], random.randint(1, 3))  # N
            departures[1] = min(self.state[1], random.randint(1, 3))  # S
        else:
            departures[2] = min(self.state[2], random.randint(1, 3))  # E
            departures[3] = min(self.state[3], random.randint(1, 3))  # W

        # update state
        next_state = self.state - departures + arrivals
        next_state = np.clip(next_state, 0, 100).astype(np.float32)

        # reward: negative total waiting cars (we want to minimize waiting)
        reward = -float(next_state.sum())

        self.state = next_state
        self.t += 1
        done = (self.t >= self.max_steps)

        return next_state, reward, done, {}