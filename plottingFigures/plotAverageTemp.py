#code to plot average temp over the simulations

#import packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#read in data from file
temp = pd.read_csv(r'C:\Users\sarah\Documents\School_Graduate\Thesis\Code\SimulationData\data_temp.csv', header=None)

#find average temperature and standard deviation across the simulations
mean = np.mean(temp, axis=1)-13.7 #subtract off 13.7 to get change since pre-industrial times
std = np.std(temp, axis=1)

#make array for time (to plot values on x-axis)
time = np.arange(2020,2100,1/365)

#plot the average temperature
plt.figure(figsize=(6,5))
plt.plot(time, mean, '-', color='purple')
plt.fill_between(time, mean - 1.96*std, mean + 1.96*std, color='purple', alpha=0.2)
plt.xlabel('Time (years)', fontsize=15)
plt.xlim(2015, 2105)
plt.tick_params(axis='x', labelsize=14)
plt.ylabel('Temperature Change ($\degree$ C)', fontsize=15)
plt.ylim(1, 6)
plt.tick_params(axis='y', labelsize=14)

