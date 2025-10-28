import numpy as np
import pandas as pd
import random
import pickle
import ast
import matplotlib.pyplot as plt
from env import CellTowerEnv
from agent import SingleAgent

# power level to capacity mappings
MAPPING1 = {
        1: 25,
        2: 35,
        3: 43,
        4: 50
    }
MAPPING2 = {
        1: 8,
        2: 11,
        3: 14,
        4: 17,
        5: 21,
        6: 25,
        7: 28,
        8: 30
    }

rl_ag1 = pd.DataFrame(columns=['state', 'action', 'reward', 'handled', 'dropped'])
rl_ag2 = pd.DataFrame(columns=['state', 'action', 'reward', 'handled', 'dropped'])

def testing_rl(df1, df2):
    # 43-46 dbm
    env1 = CellTowerEnv(MAPPING1, 50)
    # 30-38 dbm
    env2 = CellTowerEnv(MAPPING2, 30)
    
    agent1 = SingleAgent(
        num_power_level=env1.max_power,
        action_size=env1.action_space_size,
        learning_rate=0.7,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
        table='rl/ag1_qtable.npy'
    )
    agent2 = SingleAgent(
        num_power_level=env2.max_power,
        action_size=env2.action_space_size,
        learning_rate=0.7,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01,
        table='rl/ag2_qtable.npy'
    )

    max_steps = len(df1)
    
    for t in range(max_steps):
        calls1 = df1.iloc[t]['calls']
        calls2 = df2.iloc[t]['calls']

        # --- stations handle their own calls ---
        state1 = env1.get_state()
        action1 = agent1.choose_action(state1)
        handled1, dropped1= env1.apply_action(action1, calls1)

        state2 = env2.get_state()
        action2 = agent2.choose_action(state2)
        handled2, dropped2= env2.apply_action(action2, calls2)

        # --- stations handle handoffs ---
        if dropped1 >= 0 and action1[1] == 1:
            added2, failed2 = env2.add_requests(calls1[handled1:])
        else:
            added2 = 0
            failed2 = 0
        if dropped2 >= 0 and action2[1] == 1:
            added1, failed1 = env1.add_requests(calls2[handled2:])
        else:
            added1 = 0
            failed1 = 0
        # --- update how many requests got handled and dropped ---
        handled1 += added1
        dropped2 -= added1
        handled2 += added2
        dropped1 -= added2

        # --- compute rewards ---
        reward1 = env1.compute_reward(action1, handled1, dropped1)
        reward2 = env2.compute_reward(action2, handled2, dropped2)

        rl_ag1.loc[len(rl_ag1)] = [state1, action1, reward1, handled1, dropped1]
        rl_ag2.loc[len(rl_ag2)] = [state2, action2, reward2, handled2, dropped2]

if __name__ == "__main__":
    df1 = pd.read_csv('data/ntraffic_station1.csv')
    df1['calls'] = df1['calls'].apply(ast.literal_eval)
    df2 = pd.read_csv('data/ntraffic_station2.csv')
    df2['calls'] = df2['calls'].apply(ast.literal_eval)
    testing_rl(df1.iloc[800:1000], df2.iloc[800:1000])
    rl_ag1.to_csv('testing/n_rl_ag1.csv', index=False)
    rl_ag2.to_csv('testing/n_rl_ag2.csv', index=False)
