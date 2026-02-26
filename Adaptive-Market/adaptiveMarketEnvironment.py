import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from copy import copy
import math
from collections import namedtuple

# define state representation
State = namedtuple("State", ["t", "x", "N", "s"])

class MarketEnv:

    """
    This class will initialize our market environment, define the 'step' function, and the reset function.

    Our initialize function will set our month tracker and final horizon, our decision variable (amt of gas we order),
    track the number of sign changes and track the previous sign (initial will be 0), and the random mean of our demand's distribution

    Our step function will have 3 subfunctions:
    1. Our decision variable update function
    2. The month profit update function
    3. The SGD function
    It will also return the next month's random demand (exogenous info)

    Our reset function will call our state initialization, set t = 0, amtOrdered --> random var, numSignChanges = 1, sign = 0
    """

    def __init__(self, thetaStep, demandMean, T = 24, cost = 20.0, price = 26.0, seed = 42):

        self.T = T
        self.cost = cost
        self.price = price
        self.thetaStep = thetaStep
        self.rng = np.random.RandomState(seed)
        self.demandMean = demandMean
        self.State = None

    def reset(self, x0 = 0):

        self.State = State(t = 0, x = x0, N = 1, s = 0)
        return self.State
    
    def sampleDemand(self):

        return self.rng.exponential(self.demandMean)
    
    def gradient(self, w):

        return (self.price - self.cost) if self.State.x < w else (-self.cost)
    
    def alpha(self):

        return self.thetaStep / (self.thetaStep + self.State.N - 1)
    
    def profit(self, w):

        return self.price * min(self.State.x, w) - self.cost * self.State.x
    
    def step(self):
        """
        1. receive the random demand and set = w
        2. calculate profit, gradient, and alpha
        3. update x, N, and s
        4. return state, reward, done, and info (demand/gradient/alpha)
        """
        # our random demand
        w = self.sampleDemand()

        # calculate profit, gradient and alpha
        profit = self.profit(w)
        gradient = self.gradient(w)
        alpha = self.alpha()

        # update x, N, s, and t
        nextX = max(0, self.State.x + alpha * gradient)
        nextN = self.State.N + (1 if gradient * self.State.s < 0 else 0)
        nextS = -1 if gradient < 0 else (1 if gradient > 0 else 0)
        nextT = self.State.t + 1
        nextState = State(nextT, nextX, nextN, nextS)

        # check if time horizon is up
        done = nextT >= self.T

        # update internal state
        self.State = nextState

        return nextState, profit, done, {"demand" : w, "gradient" : gradient, "alpha" : alpha}













        
