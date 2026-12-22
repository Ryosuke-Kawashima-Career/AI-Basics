import numpy as np
if not hasattr(np, "bool8"):
    np.bool8 = np.bool_
import copy
from collections import deque
import gym
from gym import wrappers
import pygame
f = pygame.transform.smoothscale; pygame.transform.smoothscale = lambda s, size, *a, **k: f(s, (int(size[0]), int(size[1])), *a, **k)
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical, Normal
import matplotlib
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from IPython import display
from JSAnimation.IPython_display import display_animation
from IPython.display import HTML
from pyvirtualdisplay import Display
pydisplay = Display(visible=0, size=(400, 300))
pydisplay.start()

def bins(clip_min, clip_max, n_bins):
    """Return a function that maps a value to a bin index."""
    def bin_fn(x):
        return np.clip(np.digitize(x, np.linspace(clip_min, clip_max, n_bins + 1)) - 1, 0, n_bins - 1)
    return bin_fn

def value_iteration(rew, transitions, gamma, tolerance):
    """
    Args:
        rew: Reward function for each state.
        transitions: Transition probabilities for each state-action pair.
        gamma: Discount factor.
        tolerance: Threshold for convergence.
    Returns:
        V: Value function for each state.
        policy: Greedy action for each state.
    """
    # TODO: Initialize V[s] to zero.
    V = np.zeros(len(rew)) # Value function initialized to zero for all states
    # TODO: Compute every new V[s] from the previous sweep's values.
    while True:
        delta = 0
        for state in range(len(rew)):
            value = V[state]
            # P: Transition Probabilities, R: Rewards, V: Value function
            curr_delta = rew[state] + gamma * np.sum(transitions[state] * V)
            delta = max(delta, abs(curr_delta - value))
            V[state] = curr_delta
        # TODO: Stop when the largest absolute change is below tolerance.
        if delta < tolerance:
            break
    # TODO: Return V and the greedy action for each state.
    return V, np.argmax(rew + gamma * np.dot(transitions, V), axis=1)

class Environment:
    def __init__(self, env_name):
        self.env = gym.make(env_name)
    def run_simulation(self, policy, n_episodes, horizons):
        frames = []
        for episode in range(n_episodes):
            state = self.env.reset()
            self.env.render()
            screen = self.env.render(mode='rgb_array')
            frames.append(screen)
            done = False
            while not done:
                action = self.env.action_space.sample() if policy is None else policy[state]
                next_state, reward, done, _ = self.env.step(action)
                self.env.render()
                screen = self.env.render(mode='rgb_array')
                frames.append(screen)
        self.env.close()
        plt.figure(figsize=(frames[0].shape[1] / 72.0, frames[0].shape[0] / 72.0), dpi=72)
        patch = plt.imshow(frames[0])
        HTML(display_animation(animation.FuncAnimation(plt.gcf(), lambda i: patch.set_data(frames[i]), frames=len(frames), interval=50), default_mode='loop'))
        return frames

class QLearning:
    # TODO: Initialize Q[s, a] to zero.
    def __init__(self, env, epsilon, alpha, gamma, n_episodes, horizon, num_states, num_actions):
        self.env = env
        self.epsilon = epsilon
        # learning rate
        self.alpha = alpha
        # discount rate
        self.gamma = gamma
        self.n_episodes = n_episodes
        self.horizon = horizon
        self.qtable = np.zeros((num_states, num_actions))
        
    # TODO: Choose actions with epsilon-greedy and collect samples via env.step().
    def update_qtable(self, state, action, reward, next_state):
        # Q-learning update rule
        ## Reward is a short-term signal, while the max Q-value of the next state represents the expected future rewards.
        self.qtable[state, action] = (1 - self.alpha) * self.qtable[state, action] + self.alpha * (reward + self.gamma * np.max(self.qtable[next_state, :]))
    def get_action(self, state):
        # Epsilon-greedy action selection
        epsilon_threshold = np.random.rand()
        if epsilon_threshold < self.epsilon:
            return self.env.action_space.sample()
        else:
            action = np.argmax(self.qtable[state, :])
        return action

class QNetwork(nn.Module):
    """
    Alternative to Action Value Function (Q[s, a]) for large state spaces. This network takes in a state and outputs Q-values for each action.
    """
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        """
        Args:
            input_dim: Dimension of the input state.
            output_dim: Number of possible actions (actions space).
            hidden_dim: Number of neurons in the hidden layer.
        """
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x) -> torch.Tensor:
        """
        Args:
            x: Input state tensor.
        """
        x = F.elu(self.fc1(x))
        x = F.elu(self.fc2(x))
        y = self.fc3(x)
        return y

class ReplayBuffer:
    def __init__(self, memory_size):
        self.memory_size = memory_size
        self.buffer = deque(maxlen=memory_size)

    def append(self, transition):
        self.buffer.append(transition)

    def sample(self, batch_size):
        batch_indexes = np.random.randint(0, len(self.buffer), size=batch_size)
        states = np.array([self.buffer[index]['state'] for index in batch_indexes])
        actions = np.array([self.buffer[index]['action'] for index in batch_indexes])
        rewards = np.array([self.buffer[index]['reward'] for index in batch_indexes])
        next_states = np.array([self.buffer[index]['next_state'] for index in batch_indexes])
        dones = np.array([self.buffer[index]['done'] for index in batch_indexes])

        return {'state': states, 'action': actions, 'reward': rewards, 'next_state': next_states, 'done': dones}

class DQN:
    """Off-policy network that learns from the replay buffer
    """
    def __init__(self, dim_state, num_actions, gamma=0.99, lr=1e-3, batch_size=32, memory_size=10000, target_update_freq=30):
        self.dim_state = dim_state
        self.num_actions = num_actions
        self.gamma = gamma
        self.lr = lr
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.target_update_freq = target_update_freq
        # Action Value Function (Q[s, a]) approximated by a neural network.
        self.qnet = QNetwork(dim_state, num_actions)
        self.target_qnet = QNetwork(dim_state, num_actions)
        self.target_qnet.load_state_dict(self.qnet.state_dict())
        self.optimizer = optim.Adam(self.qnet.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(memory_size)
        self._target_update_count = 0

    def update_target_network(self):
        """
        Sample a mini-batch from the replay buffer and perform one TD-learning step
        on `qnet`, periodically syncing `target_qnet`.
        """
        if len(self.replay_buffer.buffer) < self.batch_size:
            return

        # 1. Sample an i.i.d. mini-batch to break correlation between consecutive steps
        batch = self.replay_buffer.sample(self.batch_size)
        states = torch.tensor(batch["state"], dtype=torch.float32)
        actions = torch.tensor(batch["action"], dtype=torch.int64).reshape((-1, 1))
        rewards = torch.tensor(batch["reward"], dtype=torch.float32).reshape((-1, 1))
        next_states = torch.tensor(batch["next_state"], dtype=torch.float32)
        dones = torch.tensor(batch["done"], dtype=torch.float32).reshape((-1, 1))

        # 2. Predicted Q(s, a) from the online network for the actions actually taken
        q = self.qnet(states).gather(1, actions)

        # 3. Bellman target: r + gamma * (1 - done) * max_a' Q_target(s', a')
        #    Frozen target network + no_grad() keeps the target stable during this step
        with torch.no_grad():
            max_next_q = self.target_qnet(next_states).max(dim=1, keepdim=True).values
            target = rewards + self.gamma * (1.0 - dones) * max_next_q

        # 4. Minimize TD error: MSE(Q(s, a), target)
        self.optimizer.zero_grad()
        loss = nn.MSELoss()(q, target)
        loss.backward()
        self.optimizer.step()

        # 5. Periodically copy online weights to the target network
        self._target_update_count += 1
        if self._target_update_count % self.target_update_freq == 0:
            self.target_qnet.load_state_dict(self.qnet.state_dict())

    def get_greedy_action(self, state):
        """
        Select argmax_a Q(s, a) using the online Q-network (no exploration).
        """
        state_tensor = torch.as_tensor(state, dtype=torch.float32)
        if state_tensor.dim() == 1:
            state_tensor = state_tensor.unsqueeze(0)
        with torch.no_grad():
            q_values = self.qnet(state_tensor)
        return int(torch.argmax(q_values, dim=-1).item())

    def get_action(self, state, episode):
        epsilon = 0.7 * (1 / (episode + 1))
        if epsilon <= np.random.uniform(0, 1):
            action = self.get_greedy_action(state)
        else:
            action = np.random.choice(self.num_actions)
        return action

class PolicyNetwork(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=64):
        """Policy Newwork
        Args:
            input_dim(int): State Dimensions
            output_dim(int): Action Dimensions
        """
        super(PolicyNetwork, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
    def forward(self, x):
        """Get the probability of actions to take for the policies of choice
        """
        x = nn.ReLU(self.fc1(x))
        x = nn.ReLU(self.fc2(x))
        h = nn.Softmax(self.fc3(x))
        return h

class PolicyGradient:
    def __init__(self, dim_state, num_actions, gamma=0.99, lr=1e-3):
        self.dim_state = dim_state
        self.num_actions = num_actions
        self.gamma = gamma
        self.lr = lr
    def forward(self, x):
        """Returns the probability of actions to take based on the policies
        """
        h = F.relu(self.fc1(x))
        h = F.relu(h)
        action_prob = F.softmax(self.fc3(h), dim=-1)
        return action_prob

class ActorNetwork(nn.Module):
    def __init__(self, num_state, action_space, hidden_size=16):
        super(ActorNetwork, self).__init__()
        self.action_mean = torch.tensor(0.5 * (action_space.high+action_space.low), dtype=torch.float)
        self.action_halfwidth = torch.tensor(0.5 * (action_space.high-action_space.low), dtype=torch.float)
        self.fc1 = nn.Linear(num_state, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_space.shape[0])
    def forward(self, x):
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        a = self.action_mean + self.action_halfwidth * torch.tanh(self.fc3(h))
        return a

class CriticNetwork(nn.Module):
    """
    Args: states and actions
    Returns: Q-value
    """
    def __init__(self, num_state, action_space, hidden_size=16):
        super(CriticNetwork, self).__init__()
        self.action_mean = torch.tensor(0.5 * (action_space.high+action_space.low), dtype=torch.float)
        # TODO: Fix typo `action_space.hight` -> `action_space.high`.
        self.action_halfwidth = torch.tensor(0.5 * (action_space.hight-action_space.low), dtype=torch.float)
        # The input dimension = States and Actions
        self.fc1 = nn.Linear(num_state+action_space.shape[0], hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        # TODO: Critic outputs a single scalar Q(s, a), so output_dim should be 1.
        self.fc3 = nn.Linear(hidden_size, action_space.shape[0])

    def forward(self, s, a):
        a = (a - self.action_mean) / (self.action_halfwidth)
        h = F.elu(self.fc1(torch.cat([s, a], 1)))
        h = F.elu(self.fc2(h))
        q = self.fc3(h)
        # Returns the Q values
        return q

class ActorCritic:
    def __init__(self, observation_space, action_space, gamma=0.99, lr=1e-3, batch_size=32, memory_size=50000, target_update_freq=30):
        self.num_state = observation_space.shape[0]
        self.num_action = action_space.shape[0]
        self.state_mean = (observation_space.low + observation_space.high) / 2
        self.state_halfwidth = (observation_space.high - observation_space.low) / 2
        self.gamma = gamma
        self.batch_size = batch_size
        self.actor = ActorNetwork(self.num_state, action_space)
        self.critic = CriticNetwork(self.num_state, action_space)
        # Frozen actor
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        # TODO: Call `.parameters()` (with parentheses) for both optimizers.
        self.actor_optimizer = optim.Adam(self.actor.parameters, lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters, lr=lr)
        # TODO: Initialize `self.replay = ReplayBuffer(memory_size)`.
        self.target_update_freq = target_update_freq
        self._target_update_count = 0

    # TODO: Implement `normalize_state(self, state)` using `self.state_mean` and `self.state_halfwidth`.
    # TODO: Implement `batch_to_tensor(self, batch)` (and include `dones` for terminal masking).

    def get_action(self, state):
        state_tensor = torch.tensor(self.normalize_state(state), dtype=torch.float).view(-1, self.num_state)
        # TODO: Add exploration noise (e.g. Gaussian) during training and detach/convert to numpy for env.step().
        action = self.actor(state_tensor).view(self.num_action)
        return action

    def update(self):
        batch = self.replay.sample(self.batch_size)
        states, actions, next_states, rewards = self.batch_to_tensor(batch)
        # TODO: Wrap target_q in `with torch.no_grad():` and mask terminal states with `(1 - dones)`.
        target_q = (rewards + self.gamma*self.critic_target(next_states, self.actor_target(next_states)).squeeze()).data
        q = self.critic(states, actions).squeeze()
        # Parameter update for the critic
        critic_loss = F.mse_loss(q, target_q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        # Parameter update for the actor
        # TODO: Replace MSE loss with policy gradient loss: `-self.critic(states, self.actor(states)).mean()`.
        actor_loss = F.mse_loss(q, target_q)
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        # Update the target networks
        self._target_update_count += 1
        if self._target_update_count % self._target_update_freq == 0:
            self.critic_target.load_state_dict(self.critic.state_dict())
            # TODO: Also update `self.actor_target` (hard copy or soft Polyak update).
            self.actor_target = copy.deepcopy(self.actor)

def main():
    # 1. Initialize the Gym environment (CartPole-v1 has a 4-D state and 2 discrete actions)
    env = gym.make("CartPole-v1")
    dim_state = env.observation_space.shape[0]
    num_actions = env.action_space.n

    # 2. Initialize the DQN agent (online Q-network, target Q-network, replay buffer, optimizer)
    agent = DQN(
        dim_state=dim_state,
        num_actions=num_actions,
        gamma=0.99,
        lr=1e-3,
        batch_size=32,
        memory_size=10000,
        target_update_freq=30,
    )

    n_episodes = 200
    episode_rewards = []

    # 3. Training loop: collect experience with epsilon-greedy and learn from replay buffer
    for episode in range(n_episodes):
        reset_out = env.reset()
        state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
        done = False
        total_reward = 0.0

        while not done:
            # Choose action using decaying epsilon-greedy exploration
            action = agent.get_action(state, episode)

            # Interact with the environment (supports both 4-tuple and 5-tuple Gym APIs)
            step_out = env.step(action)
            if len(step_out) == 5:
                next_state, reward, terminated, truncated, _ = step_out
                done = terminated or truncated
            else:
                next_state, reward, done, _ = step_out

            # Store transition (s, a, r, s', done) in the replay buffer
            # Reward comes from the environment based on the agent's action
            agent.replay_buffer.append({
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": next_state,
                "done": float(done),
            })

            # Sample a mini-batch and update qnet (and periodically target_qnet)
            agent.update_target_network()

            state = next_state
            total_reward += reward

        episode_rewards.append(total_reward)
        if (episode + 1) % 20 == 0:
            avg_reward = np.mean(episode_rewards[-20:])
            print(f"Episode {episode + 1}/{n_episodes} | Reward: {total_reward:.1f} | Avg(20): {avg_reward:.1f}")

    # 4. Final evaluation trial using the purely greedy policy (no random exploration)
    reset_out = env.reset()
    state = reset_out[0] if isinstance(reset_out, tuple) else reset_out
    done = False
    eval_reward = 0.0
    frames = []

    while not done:
        try:
            frames.append(env.render(mode="rgb_array"))
        except Exception:
            pass
        action = agent.get_greedy_action(state)
        step_out = env.step(action)
        if len(step_out) == 5:
            next_state, reward, terminated, truncated, _ = step_out
            done = terminated or truncated
        else:
            next_state, reward, done, _ = step_out
        state = next_state
        eval_reward += reward

    env.close()
    print(f"Final Greedy Evaluation Reward: {eval_reward:.1f}")

    # 5. Visualize the learning curve (episode rewards over training)
    plt.figure(figsize=(8, 4))
    plt.plot(episode_rewards, label="Episode Reward")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.title("DQN Training Progress on CartPole-v1")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
