import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from copy import copy
import math
from collections import namedtuple

"""
Policies for optimal asset selling
1. Sell-Low --> Params: theta_low (if price goes below, sell), T (horizon)
2. High-Low --> Params: theta_low, theta_high, T
3. Tracking --> Params: theta_track, alpha, T
"""

def sellLow(theta_low, t, T, price, resource):
    if resource <= 0:
        return 0
    if t >= T - 1:
        return 1
    return int(price <= theta_low)

def highLow(theta_low, theta_high, t, T, price, resource):
    if resource <= 0:
        return 0
    if t >= T - 1:
        return 1
    return int(price <= theta_low or price >= theta_high)

def tracking(theta_track, t, T, price, smoothed, resource):
    if resource <= 0:
        return 0
    if t >= T - 1:
        return 1
    return int(price >= smoothed + theta_track)
