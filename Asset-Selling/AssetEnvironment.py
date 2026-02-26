import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from copy import copy
import math
from collections import namedtuple

"""
Load in excel sheet and retrieve all info
"""

# define state representation
State = namedtuple("State", ["t", "price", "resource", "bias"])

def getAssetEnvInfo(excelFile):

    # policy params
    sheet1 = pd.read_excel(excelFile, sheet_name="Sheet1")
    params = zip(sheet1['param1'], sheet1['param2'])
    param_list = list(params)

    # environment scalars
    sheet3 = pd.read_excel(excelFile, sheet_name="Sheet3")
    env_params = sheet3.iloc[0].to_dict()
    T = int(env_params["TimeHorizon"])
    discount = float(env_params.get("DiscountFactor", 1.0))
    init_price = float(env_params["InitialPrice"])
    init_bias = str(env_params["InitialBias"])
    up_step = float(env_params["UpStep"])
    down_step = float(env_params["DownStep"])
    sigma = float(env_params["Variance"])

    biasdf = pd.read_excel(excelFile, sheet_name="Sheet4")
    states = ["Up", "Neutral", "Down"]
    P = biasdf[["Up", "Neutral", "Down"]].values # transition matrix

    return {"paramList" : param_list,
            "T" : T,
            "discount" : discount,
            "initialPrice" : init_price,
            "initialBias" : init_bias,
            "upStep" : up_step,
            "downStep" : down_step,
            "sigma" : sigma,
            "states" : states,
            "P" : P}


class AssetEnv:

    # we initialize the environment
    def __init__(self, T, init_price, init_bias, states, P, up_step, down_step, sigma, seed=0):

        self.T = T
        self.initialPrice = init_price
        self.initialBias = init_bias
        self.regimes = list(states)
        self.P = P
        self.drift = {"Up" : up_step, "Neutral" : 0.0, "Down" : down_step}
        self.sigma = sigma
        self.rng = np.random.RandomState(seed)
        self.state = None # current state of MDP

    # we call reset to restart the current env path
    def reset(self, seed = None):
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        self.state = State(t = 0, price= self.initialPrice, resource= 1, bias = self.initialBias)
        return self.state
    
    # step through the environment and return (state, reward, done)
    def step(self, action):
        # action = 1 --> sell, action = 0 --> hold asset
        # if we sold asset, need to get current price and subtract from initial to return reward
        if action == 1:
            reward = self.state.price - self.initialPrice
            self.state = self.state._replace(resource=0)
            return self.state, reward, True
        else:
            # calculate the next price using transition matrix
            # 1. get current bias index
            i = self.regimes.index(self.state.bias)
            # 2. randomly move according to transition matrix
            next_bias = self.rng.choice(self.regimes, p = self.P[i])
            self.state = self.state._replace(bias = next_bias)
            # 3. compute random epsilon given drift
            eps = self.rng.normal(loc = self.drift[next_bias], scale = self.sigma)
            # 4. compute price
            next_price = max(0.0, self.state.price + eps)
            self.state = self.state._replace(price = next_price)
            # update time
            self.state = self.state._replace(t = self.state.t + 1)
            done = (self.state.t >= self.T)
            return self.state, 0, done












    




