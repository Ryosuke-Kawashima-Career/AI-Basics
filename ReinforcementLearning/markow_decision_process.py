import numpy as np


class JankenMDP:
    """MDP should include the following attributes:
    - S: number of states
    - A: number of actions
    - Reward function: R(s, a)
    - Transition probability matrix: P(s'|s, a)
    Note:
        Policy: policy[s, a] is the probability of action a in state s
    """
    DISCOUNT = 0.9
    STATE_NAMES = ("Rock", "Paper", "Scissors", "Default")
    ACTION_NAMES = ("Rock", "Paper", "Scissors")

    def __init__(self):
        # Number of states
        self._S = 4
        ## Number of actions
        self._A = 3
        self._S_set = np.arange(self._S)
        self._A_set = np.arange(self._A)
        # Reward function
        self._rew = np.random.rand(self._S, self._A)
        self._P = np.random.rand(self._S * self._A, self._S)
        self._P = self._P / np.sum(self._P, axis=1, keepdims=True)
        self._P = self._P.reshape(self._S, self._A, self._S)

        # Define the reward function and transition probability matrix for the Janken game
        self._rew[0, :] = [0, 1, -1]  # Rock: tie, win, lose
        self._rew[1, :] = [-1, 0, 1]  # Paper: lose, tie, win
        self._rew[2, :] = [1, -1, 0]  # Scissors: win, lose, tie
        self._rew[3, :] = [0, 0, 0]  # Default state: no reward

        self._P[0, :, :] = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]  # Rock transitions
        self._P[1, :, :] = [[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]]  # Paper transitions
        self._P[2, :, :] = [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]]  # Scissors transitions
        self._P[3, :, :] = [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]]  # Default state transitions

    def _random_policy(self, rng):
        policy = rng.random((self._S, self._A))
        return policy / policy.sum(axis=1, keepdims=True)

    def _trajectory(self, policy, start_state, horizon, rng):
        state = rng.choice(self._S_set) if start_state is None else start_state
        for _ in range(horizon):
            action = rng.choice(self._A_set, p=policy[state])
            next_state = rng.choice(self._S_set, p=self._P[state, action])
            yield state, action, self._rew[state, action], next_state
            state = next_state

    def _mean_return(self, n_episodes, horizon, discount, policy, start_state, rng):
        if n_episodes < 1:
            raise ValueError("n_episodes must be at least 1")
        if horizon < 1:
            raise ValueError("horizon must be at least 1")

        policy = self._random_policy(rng) if policy is None else policy
        total = 0.0
        for _ in range(n_episodes):
            trajectory = self._trajectory(policy, start_state, horizon, rng)
            total += sum(
                discount ** t * reward
                for t, (_, _, reward, _) in enumerate(trajectory)
            )
        return total / n_episodes

    def finite_markov_decision_process(
        self, *, n_horizon=10, policy=None, start_state=None, rng=None
    ):
        """Sample one undiscounted rollout."""
        return self.finite_markov_decision_process_montecarlo(
            1, n_horizon=n_horizon, policy=policy, start_state=start_state, rng=rng
        )

    def finite_markov_decision_process_montecarlo(
        self, n_episodes, *, n_horizon=10, policy=None, start_state=None, rng=None
    ):
        """Estimate the undiscounted return under one fixed policy."""
        return self._mean_return(
            n_episodes, n_horizon, 1.0, policy, start_state,
            np.random if rng is None else rng,
        )

    def infinite_markov_decision_process(
        self, *, n_horizon=100, policy=None, start_state=None, rng=None
    ) -> float:
        """Approximate one infinite-horizon return using a discounted prefix."""
        return self.infinite_markov_decision_process_montecarlo(
            1, n_horizon, policy=policy, start_state=start_state, rng=rng
        )

    def infinite_markov_decision_process_montecarlo(
        self, n_episodes, n_horizon: int = 10, *, policy=None, start_state=None, rng=None
    ):
        """Average discounted returns truncated after n_horizon rounds."""
        return self._mean_return(
            n_episodes, n_horizon, self.DISCOUNT, policy, start_state,
            np.random if rng is None else rng,
        )

    def plot_mdp_tables(self):
        """Return a Matplotlib figure of the reward and transition tables."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
        fig.suptitle("Janken MDP tables", fontsize=16)

        panels = [("Immediate reward R(s, a)", self._rew, self.ACTION_NAMES)]
        panels.extend(
            (f"Transition after playing {action}", self._P[:, i, :], self.STATE_NAMES)
            for i, action in enumerate(self.ACTION_NAMES)
        )

        for index, (ax, (title, table, labels)) in enumerate(zip(axes.flat, panels)):
            is_reward = index == 0
            heatmap = ax.imshow(
                table,
                cmap="RdBu" if is_reward else "Blues",
                vmin=-1 if is_reward else 0,
                vmax=1,
            )
            ax.set_title(title)
            ax.set_xticks(range(len(labels)), labels)
            ax.set_yticks(self._S_set, self.STATE_NAMES)
            ax.set_xlabel("Action a" if is_reward else "Next state s'")
            ax.set_ylabel("Current state s")
            for row, col in np.ndindex(table.shape):
                value = table[row, col]
                shade = heatmap.cmap(heatmap.norm(value))
                luminance = 0.2126 * shade[0] + 0.7152 * shade[1] + 0.0722 * shade[2]
                ax.text(
                    col, row, f"{value:.2g}", ha="center", va="center",
                    color="white" if luminance < 0.45 else "#17212b",
                )

        return fig

    def plot_mdp_rollouts(self, *, n_episodes=1000, n_horizon=10, seed=42):
        """Compare a sampled path and Monte Carlo estimates with exact prefix values."""
        import matplotlib.pyplot as plt

        from matplotlib.ticker import MaxNLocator

        rng = np.random.default_rng(seed)
        policy = self._random_policy(rng)
        start_state = 0  # Rock
        finite_mean = self.finite_markov_decision_process_montecarlo(
            n_episodes, n_horizon=n_horizon, policy=policy, start_state=start_state,
            rng=np.random.default_rng(seed + 1),
        )
        discounted_mean = self.infinite_markov_decision_process_montecarlo(
            n_episodes, n_horizon, policy=policy, start_state=start_state,
            rng=np.random.default_rng(seed + 1),
        )

        trajectory = list(self._trajectory(policy, start_state, n_horizon, rng))
        states, actions, rewards, next_states = map(np.asarray, zip(*trajectory))
        rounds = np.arange(1, n_horizon + 1)
        discounts = self.DISCOUNT ** (rounds - 1)

        # Under a fixed policy, propagate each state's probability forward one round.
        policy_rewards = (policy * self._rew).sum(axis=1)
        policy_transitions = (policy[:, :, None] * self._P).sum(axis=1)
        state_probs = np.eye(self._S)[start_state]
        expected_rewards = np.empty(n_horizon)
        for t in range(n_horizon):
            expected_rewards[t] = state_probs @ policy_rewards
            state_probs = state_probs @ policy_transitions

        fig, (path_ax, return_ax, mean_ax) = plt.subplots(
            3, 1, figsize=(9, 8), layout="constrained",
            gridspec_kw={"height_ratios": [1.2, 1.3, 1]},
        )
        fig.suptitle(f"Janken rollouts from Rock under one policy (seed {seed})", fontsize=15)

        path_ax.step(
            np.arange(1, n_horizon + 2), np.r_[states, next_states[-1]],
            where="post", color="#1d5b91", label="State",
        )
        path_ax.scatter(rounds + 0.18, actions, color="#b15518", marker="x", label="Action")
        path_ax.set(title="One sampled trajectory", xlabel="Round")
        path_ax.set_yticks(self._S_set, self.STATE_NAMES)
        if n_horizon <= 12:
            path_ax.set_xticks(rounds)
        else:
            path_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        path_ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))

        return_ax.plot(np.r_[0, rounds], np.r_[0, np.cumsum(rewards)], label="Undiscounted")
        return_ax.plot(
            np.r_[0, rounds], np.r_[0, np.cumsum(discounts * rewards)],
            linestyle="--", color="#b15518", label=f"Discounted (gamma = {self.DISCOUNT})",
        )
        return_ax.set(title="Cumulative return on the same trajectory",
                      xlabel="Completed rounds", ylabel="Return")
        return_ax.axhline(0, color="0.8", linewidth=0.8, zorder=0)
        return_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        return_ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))

        mean_ax.scatter(
            [finite_mean, discounted_mean], [0.10, 1.10],
            color="#1d5b91", label="Monte Carlo estimate",
        )
        mean_ax.scatter(
            [expected_rewards.sum(), discounts @ expected_rewards], [-0.10, 0.90],
            color="#b15518", marker="D", label="Exact from MDP tables",
        )
        mean_ax.set_yticks([0, 1], ["Undiscounted", "Discounted"])
        mean_ax.set_ylim(-0.35, 1.35)
        mean_ax.set(
            title=f"Expected return over {n_horizon} rounds ({n_episodes:,} sampled rollouts)",
            xlabel="Mean return",
        )
        mean_ax.grid(axis="x", alpha=0.25)
        mean_ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))

        return fig


def main():
    """Save the Janken figures from the command line."""
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Plot the Janken model and rollout returns.")
    parser.add_argument("--output-dir", type=Path, default=Path("janken_figures"))
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.episodes < 1 or args.horizon < 1 or args.seed < 0:
        parser.error("--episodes and --horizon must be positive, and --seed must be nonnegative")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mdp = JankenMDP()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = mdp.plot_mdp_tables()
    rollouts = mdp.plot_mdp_rollouts(
        n_episodes=args.episodes, n_horizon=args.horizon, seed=args.seed,
    )
    for name, figure in (("janken_mdp_tables.png", tables), ("janken_rollouts.png", rollouts)):
        path = args.output_dir / name
        figure.savefig(path, dpi=160)
        plt.close(figure)
        print(path.resolve())


if __name__ == "__main__":
    main()
