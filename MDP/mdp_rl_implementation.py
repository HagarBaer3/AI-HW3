from mdp import Action, MDP
from simulator import Simulator
from typing import Dict, List, Tuple
import numpy as np


def value_iteration(mdp, U_init, epsilon=10 ** (-3)):
    # Given the mdp, the initial utility of each state - U_init,
    #   and the upper limit - epsilon.
    # run the value iteration algorithm and
    # return: the utility for each of the MDP's state obtained at the end of the algorithms' run.
    #

    U_final = None
    # TODO:
    # ====== YOUR CODE: ======
    threshold = epsilon * (1 - mdp.gamma) / mdp.gamma
    delta = threshold
    while delta >= threshold:
        U_final = np.copy(U_init)
        delta = 0
        for r in range(mdp.num_row):
            for c in range(mdp.num_col):
                is_terminal = (r, c) in mdp.terminal_states
                is_wall = mdp.board[r][c] == "WALL"
                reward = float(mdp.get_reward((r, c))) if not is_wall else 0
                if is_wall:
                    U_init[r][c] = None
                else:
                    if is_terminal:
                        U_init[r][c] = reward
                    else:
                        next_states = [mdp.step((r, c), action) for action in mdp.actions]
                        utils = [U_final[i][j] for (i, j) in next_states]
                        max_sum = max(
                            [sum([p * u for p, u in zip(mdp.transition_function[a], utils)]) for a in mdp.actions])
                        U_init[r][c] = reward + mdp.gamma * max_sum
                    delta = max(np.abs(U_init[r][c] - U_final[r][c]), delta)
    # ========================
    return U_final


def get_policy(mdp, U):
    # Given the mdp and the utility of each state - U (which satisfies the Belman equation)
    # return: the policy
    #

    policy = None
    # TODO:
    # ====== YOUR CODE: ======
    policy = [[None for _ in range(mdp.num_col)] for _ in range(mdp.num_row)]
    for r in range(mdp.num_row):
        for c in range(mdp.num_col):
            is_terminal = (r, c) in mdp.terminal_states
            is_wall = mdp.board[r][c] == "WALL"
            if is_wall or is_terminal:
                continue
            next_states = [mdp.step((r, c), action) for action in mdp.actions]
            utils = [U[i][j] for (i, j) in next_states]
            sums = [sum([p * u for p, u in zip(mdp.transition_function[a], utils)]) for a in mdp.actions]
            actions = {i: action for i, action in enumerate(mdp.actions)}
            max_sum = max(sums)
            action_index = sums.index(max_sum)
            policy[r][c] = actions[action_index]
    # ========================
    return policy


def policy_evaluation(mdp, policy):
    # Given the mdp, and a policy
    # return: the utility U(s) of each state s
    #
    U = None
    # TODO:
    # ====== YOUR CODE: ======
    U = [[0.0 for _ in range(mdp.num_col)] for _ in range(mdp.num_row)]
    n = mdp.num_row * mdp.num_col
    r_vector = np.array([0.0 for _ in range(n)])
    p_mat = np.array([[0.0 for _ in range(n)] for _ in range(n)])

    state_to_index = lambda s: s[0] * mdp.num_col + s[1]

    for r in range(mdp.num_row):
        for c in range(mdp.num_col):
            is_wall = mdp.board[r][c] == "WALL"
            r_vector[state_to_index((r, c))] = float(mdp.get_reward((r, c))) if not is_wall else 0
            if policy[r][c] is not None:
                probs = mdp.transition_function[Action(policy[r][c])]
                next_states = [mdp.step((r, c), a) for a in mdp.actions]
                for p, next_state in zip(probs, next_states):
                    p_mat[state_to_index((r, c))][state_to_index(next_state)] += p

    u_vector = np.linalg.solve(np.eye(n) - mdp.gamma * p_mat, r_vector)

    for r in range(mdp.num_row):
        for c in range(mdp.num_col):
            is_wall = mdp.board[r][c] == "WALL"
            i = state_to_index((r, c))
            U[r][c] = u_vector[i] if not is_wall else None
    # ========================
    return U


def policy_iteration(mdp, policy_init):
    # Given the mdp, and the initial policy - policy_init
    # run the policy iteration algorithm
    # return: the optimal policy
    #
    optimal_policy = None
    # TODO:
    # ====== YOUR CODE: ======
    optimal_policy = policy_init
    unchanged = False
    while unchanged is False:
        U = policy_evaluation(mdp, optimal_policy)
        unchanged = True
        for r in range(mdp.num_row):
            for c in range(mdp.num_col):
                is_terminal = (r, c) in mdp.terminal_states
                is_wall = mdp.board[r][c] == "WALL"
                if is_wall or is_terminal:
                    # optimal_policy[r][c] = None
                    continue
                next_states = [mdp.step((r, c), action) for action in mdp.actions]
                utils = [U[i][j] for (i, j) in next_states]
                sums = [sum([p * u for p, u in zip(mdp.transition_function[a], utils)]) for a in mdp.actions]
                max_sum = max(sums)
                cur_sum = sum([p * u for p, u in zip(mdp.transition_function[Action(optimal_policy[r][c])], utils)])
                if max_sum > cur_sum:
                    actions = {i: action for i, action in enumerate(mdp.actions)}
                    action_index = sums.index(max_sum)
                    optimal_policy[r][c] = actions[action_index]
                    unchanged = False
    # ========================
    return optimal_policy


def mc_algorithm(
        sim,
        num_episodes,
        gamma,
        num_rows=3,
        num_cols=4,
        actions=[Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT],
        policy=None,
):
    # Given a simulator, the number of episodes to run, the number of rows and columns in the MDP, the possible actions,
    # and an optional policy, run the Monte Carlo algorithm to estimate the utility of each state.
    # Return the utility of each state.

    V = None

    # ====== YOUR CODE: ======
    V = [[0.0 for _ in range(num_cols)] for _ in range(num_rows)]
    Returns = [[[] for _ in range(num_cols)] for _ in range(num_rows)]

    for episode_index, episode_gen in enumerate(sim.replay(num_episodes=num_episodes)):

        episode_steps = {}
        for step_index, step in enumerate(episode_gen):
            state, reward, action, actual_action = step
            episode_steps[step_index] = {'state': state, 'reward': reward}

        G = 0
        for t in range(len(episode_steps) - 1, -1, -1):
            G = gamma * G + episode_steps[t]['reward']
            if episode_steps[t]['state'] not in [episode_steps[i]['state'] for i in range(t)]:
                r, c = episode_steps[t]['state']
                Returns[r][c].append(G)
                V[r][c] = sum(Returns[r][c]) / len(Returns[r][c])
    # =========================

    return V
