from mdp_rl_implementation import value_iteration, get_policy, policy_evaluation, policy_iteration, mc_algorithm
from mdp import MDP, Action, format_transition_function, print_transition_function
from simulator import Simulator


def example_driver():
    """
    This is an example of a driver function, after implementing the functions
    in "mdp_rl_implementation.py" you will be able to run this code with no errors.
    """

    mdp = MDP.load_mdp()

    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
    print("@@@@@@ The board and rewards @@@@@@")
    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')

    mdp.print_rewards()

    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
    print("@@@@@@@@@ Value iteration @@@@@@@@@")
    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')

    U = [[0, 0, 0, 0],
         [0, 0, 0, 0],
         [0, 0, 0, 0]]

    print("\nInitial utility:")
    mdp.print_utility(U)
    print("\nFinal utility:")
    U_new = value_iteration(mdp, U)
    mdp.print_utility(U_new)
    print("\nFinal policy:")
    policy = get_policy(mdp, U_new)
    mdp.print_policy(policy)

    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')
    print("@@@@@@@@@ Policy iteration @@@@@@@@")
    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@')

    print("\nPolicy evaluation:")
    U_eval = policy_evaluation(mdp, policy)
    mdp.print_utility(U_eval)

    policy = [['UP', 'UP', 'UP', None],
              ['UP', None, 'UP', None],
              ['UP', 'UP', 'UP', 'UP']]

    print("\nInitial policy:")
    mdp.print_policy(policy)
    print("\nFinal policy:")
    policy_new = policy_iteration(mdp, policy)
    mdp.print_policy(policy_new)

    print("Done!")


def mc_example_driver():
    policy = [['UP', 'UP', 'UP', None],
              ['UP', None, 'UP', None],
              ['UP', 'UP', 'UP', 'UP']]
    sim = Simulator()
    reward_matrix = mc_algorithm(sim=sim, num_episodes=100, gamma= 0.9, policy=policy)

    # Define the MDP dimensions (adjust based on your problem)
    num_rows = 3
    num_cols = 4
    # Initialize a grid with None values for unvisited states
    grid = [[None for _ in range(num_cols)] for _ in range(num_rows)]

    # Fill the grid with calculated rewards
    for (row, col), value in reward_matrix.items():
        grid[row][col] = value

    # Print the grid
    print("Reward Matrix:")
    for row in grid:
        print(["{:.7f}".format(value) if value is not None else "None" for value in row])

    print("Reward Matrix:")
    print(reward_matrix)



if __name__ == '__main__':
    # run our example
    example_driver()
    mc_example_driver()


