#climate SDE model - solved using Euler-Maruyama for repeated time series and each of the climate scenarios

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats as st
import multiprocessing
from multiprocessing import Pool, freeze_support, set_start_method
import logging
import os, sys

log_level = logging.INFO
logging.basicConfig(level=log_level)
logger = multiprocessing.log_to_stderr()

# Read IPCC CO2 emissions projections, data.___ indicates scenario used
data = pd.read_csv(r'Carbon_dioxide_Gt_CO2_yr.csv')
# Relabel columns
data.rename(columns={'ssp370':'SSP3-7.0', 'ssp119':'SSP1-1.9', 'ssp126':'SSP1-2.6', 'ssp245':'SSP2-4.5', 'ssp585':'SSP5-8.5'}, inplace=True)
# Reorder columns to match curve order in plots.
data = data[['years', 'SSP5-8.5', 'SSP3-7.0', 'SSP2-4.5', 'SSP1-2.6', 'SSP1-1.9']]


#constants
yrToSec = 365.25*24*60*60   #model is in seconds, use this as part of C to convert to years
C = (3.985e6)*50/yrToSec    #upper-ocean heat capacity to 50m depth [J/m^2/°C] 
S = 1372                    #solar radiation (divide by 4 to get insolation) [W/m^2]  
alpha = 0.33                #albedo, or planetary reflectivity [unitless]
A = 202                     #climate feedback paramter [W/m^2]
B = 1.9                     #climate feedback parameter [W/m^2/°C]
a = 5.35                    #CO2 forcing coefficient [W/m^2]
pre_ind = 280               #preindustrial CO2 concentration [parts per million; ppm];

years = 80                  #years to run model for to match IPCC projections (over 80 years)
# years = 1                  #years to run model for to match IPCC projections (over 80 years)
T_PI = 13.7                 #pre-industrial average temperature
dt = 1/365                  #step size for solving deterministic part, use dt=1/365 to make each time step a day
repetitions = 10000         #number of times to run time series for
timepoints = int(years/dt)
theta = 1/5                 #5 year window for autocorrelation
sigma = np.sqrt(dt/yrToSec) #magnitude of stochasticity (1-2 degrees over 80 years)
# Scenario labels.
scenarios = data.columns[1:]

count = int(10/dt) #10 is number of years between IPCC projections and divided by dt gives size of linspace needed to interpolate data

# set up figure for projections to be added to
plt.figure(figsize=(6,6))
#set text size (do this first or else it doesn't consistently work!!)
plt.rc('axes', titlesize=20)     # fontsize of the axes title
plt.rc('axes', labelsize=18)     # fontsize of the x and y labels
plt.rc('xtick', labelsize=15)    # fontsize of the tick labels
plt.rc('ytick', labelsize=15)    # fontsize of the tick labels
plt.rc('legend', fontsize=16)    # legend fontsize

# Map scenario label to color for plotting.
colors = {'SSP1-1.9': "deepskyblue",
          'SSP1-2.6': "darkblue",
          'SSP2-4.5': "orange",
          'SSP3-7.0': "red",
          'SSP5-8.5': "darkred"}


def main():

    # Setup a pool of workers. Pool size should not be more than 1/2 the number of
    # logical CPUs or number of scenarios.
    pool_size = min(os.cpu_count()/2, len(scenarios))

    # Multiprocessing starts here: Every process runs a full simulation over all repetitions for one scenario.
    logger.info("Setting up pool of %d workers", pool_size)
    with Pool(pool_size) as pool:
        results = pool.map_async(sde_solve, scenarios)
        results.wait()

    # Gather results after all processes returned.
    logger.info("All workers done, gathering results.")
    temperatures = results.get()

    # Save data to hdf5 (TODO)

    # Run plotting.
    logger.info("Plotting.")
    plot(temperatures)



def get_conc(scenario):
        emis = np.zeros(int(years/dt))
        for i in range(1,len(data.years)-1): #interpolate IPCC projections to have a projection for every timestep
            emis[(i-1)*count:(i-1)*count+count] = np.linspace(data[scenario].values[i], data[scenario].values[i+1], num=count, endpoint=False)
        emis_ppm = dt*emis/7.76 #convert from Gt to ppm CO2, multiply by dt to average emissions across the year

        #add net emissions each year to compute cumulative CO2 concentration
        conc = np.zeros(timepoints)
        conc[0] = 410   #2020 CO2 concentration from IPCC report
        for i in range(1,timepoints):
            conc[i] = conc[i-1] + emis_ppm[i]

        return np.array(conc)


def sde_solve(scenario):
    conc = np.array([get_conc(scenario) for rep in range(repetitions)]).swapaxes(-1,0)
    T = np.zeros_like(conc)
    T[0] = 14.9  #pre-ind was 13.7
    W = np.zeros_like(T)
    rng = np.random.default_rng()
    noise = rng.normal(0, 1, T.shape)

    #run simulation
    logger.info("Starting Euler-Maruyama solver for IPPC scenario %s", scenario)
    for t in range(1, timepoints):
        logger.debug("timepoint %d in scenario %s", t, scenario)
        #solve stochastic equation via Euler Maruyama
        W[t] = W[t-1] - theta*W[t-1]*dt + sigma*noise[t]
        #solve climate model via Euler Maruyama
        T[t] = T[t-1] + dt*(S*(1-alpha)/4 - (A+B*T[t-1]) + a*np.log(conc[t-1]/pre_ind))/C + W[t]

    logger.info("Scenario %s simulation complete.", scenario)
    return T


def plot(temperatures):
    #plot each scenario
    x = np.linspace(2020,2020+years, timepoints)
    for j, T in enumerate(temperatures):
        scenario=scenarios[j]
        plt.plot(x, T.mean(1)-T_PI, color=colors[scenario], label=scenario) #plot mean
        lower, upper = st.t.interval(confidence=0.95, df=timepoints-1, loc=T.mean(1)-T_PI, scale=T.std(1))
        plt.fill_between(x, lower, upper, color=colors[scenario], alpha=0.25) #plot 95% confidence interval window

    plt.legend(loc='upper left')
    plt.xlabel(r"Time (years)")
    plt.ylabel(r"Temperature change ($\degree$C)")

    plt.savefig("temperatures.png")


if __name__ == '__main__':
    # Safety catch if program is "frozen" to produce an executable. See https://docs.python.org/3/library/multiprocessing.html#multiprocessing.freeze_support
    freeze_support()

    # Start the main routine.
    sys.exit(main())
