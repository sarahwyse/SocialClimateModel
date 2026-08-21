#climate SDE model - solved using Euler-Maruyama for repeated time series and each of the climate scenarios

import numpy as np
# import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats as st
import multiprocessing
from multiprocessing import Pool, freeze_support, set_start_method
import logging

logging.basicConfig(level=logging.DEBUG)
logger = multiprocessing.log_to_stderr()
logger.setLevel(logging.DEBUG)

# Read IPCC CO2 emissions projections, data.___ indicates scenario used
data = pd.read_csv(r'Carbon_dioxide_Gt_CO2_yr.csv')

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
# repetitions = 10000         #number of times to run time series for
repetitions = 10 #number of times to run time series for
theta = 1/5                 #5 year window for autocorrelation
sigma = np.sqrt(dt/yrToSec) #magnitude of stochasticity (1-2 degrees over 80 years)

count = int(10/dt) #10 is number of years between IPCC projections and divided by dt gives size of linspace needed to interpolate data


def main():
      #set up figure for projections to be added to
    # plt.figure(figsize=(6,6))
    # #set text size (do this first or else it doesn't consistently work!!)
    # plt.rc('axes', titlesize=20)     # fontsize of the axes title
    # plt.rc('axes', labelsize=18)     # fontsize of the x and y labels
    # plt.rc('xtick', labelsize=15)    # fontsize of the tick labels
    # plt.rc('ytick', labelsize=15)    # fontsize of the tick labels
    # plt.rc('legend', fontsize=16)    # legend fontsize
    # col = ["deepskyblue", "darkblue", "orange", "red", "darkred"]



    args = [(j,rep) for j in range(5) for rep in range(repetitions) ]
    logger.info(args)
    with Pool(48) as pool:
        results = pool.starmap_async(sde_solve, args)
        results.wait()

        logger.info(results.get().shape)
        # emis = np.zeros(int(years/dt))
        # for i in range(1,len(data.years)-1): #interpolate IPCC projections to have a projection for every timestep
        #     emis[(i-1)*count:(i-1)*count+count] = np.linspace(data.iloc[i,j], data.iloc[i+1,j], num=count, endpoint=False)
        # emis_ppm = dt*emis/7.76 #convert from Gt to ppm CO2, multiply by dt to average emissions across the year

        # #add net emissions each year to compute cumulative CO2 concentration
        # conc = np.zeros(int(years/dt)) #track concentration of CO2 in ppm
        # conc[0] = 410   #2020 CO2 concentration from IPCC report
        # for i in range(1,int(years/dt)):
        #     conc[i] = conc[i-1] + emis_ppm[i]

        #set initial conditions

def get_conc(j):
        emis = np.zeros(int(years/dt))
        for i in range(1,len(data.years)-1): #interpolate IPCC projections to have a projection for every timestep
            emis[(i-1)*count:(i-1)*count+count] = np.linspace(data.iloc[i,j], data.iloc[i+1,j], num=count, endpoint=False)
        emis_ppm = dt*emis/7.76 #convert from Gt to ppm CO2, multiply by dt to average emissions across the year

        #add net emissions each year to compute cumulative CO2 concentration
        conc = np.zeros(int(years/dt)) #track concentration of CO2 in ppm
        conc[0] = 410   #2020 CO2 concentration from IPCC report
        for i in range(1,int(years/dt)):
            conc[i] = conc[i-1] + emis_ppm[i]

        return conc


def sde_solve(j, rep):
    conc = get_conc(j)
    T = np.zeros(int(years/dt))
    T[0] = 14.9  #pre-ind was 13.7
    W = np.zeros(int(years/dt)) #stochastic equation initial condition

    #run simulation
    rng = np.random.default_rng(seed=j*5+rep)

    for t in range(1, int(years/dt)):
        #define a random number to add stochasticity
        rand = rng.normal(0, 1, 1)[0]
        #solve stochastic equation via Euler Maruyama
        W[t] = W[t-1] - theta*W[t-1]*dt + sigma*rand
        #solve climate model via Euler Maruyama
        T[t] = T[t-1] + dt*(S*(1-alpha)/4 - (A+B*T[t-1]) + a*np.log(conc[t-1]/pre_ind))/C + W[t]
        logger.info("t=%f\tT=%f\trand=%f", t*dt, T[t], rand)

    return T

# def plot():
#     #plot each scenario
#     x = np.linspace(2020,2020+years, int(years/dt))    
#     plt.plot(x, T.mean(1)-T_PI, color = col[j-1]) #plot mean
#     lower, upper = st.t.interval(confidence=0.95, df=int(years/dt)-1, loc=T.mean(1)-T_PI, scale=T.std(1)) 
#     plt.fill_between(x, lower, upper, color = col[j-1], alpha = 0.25) #plot 95% confidence interval window

#     plt.legend(['SSP5-8.5', '_', 'SSP3-7.0', '_', 'SSP2-4.5', '_', 'SSP1-2.6', '_', 'SSP1-1.9'])  
#     plt.xlabel('Time (years)')
#     plt.ylabel('Temperature change ($\degree$C)')

#     plt.show()

    

if __name__ == '__main__':
    # Safety catch if program is "frozen" to produce an executable. See https://docs.python.org/3/library/multiprocessing.html#multiprocessing.freeze_support
    freeze_support()

    # Start the main routine.
    main()
