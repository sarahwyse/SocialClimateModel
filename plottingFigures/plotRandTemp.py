#code to plot speaking rate of opinion A and temperature figures

#import packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#read in data from file
temp = pd.read_csv(r'C:\Users\sarah\Documents\School_Graduate\Thesis\Code\SimulationData\data_temp.csv', header=None)
r = pd.read_csv(r'C:\Users\sarah\Documents\School_Graduate\Thesis\Code\SimulationData\data_r.csv', header=None)

#use data for each of the indices (min=3043, end_max=3969, overall_max=3375, late tip=5181)
index = 5181

#make array for time (to plot values on x-axis)
time = np.arange(2020,2100,1/365)

#generate figure
fig, ax = plt.subplots(figsize=(6,5))

#plot temperature data
ax.plot(time, temp.iloc[:,index]-13.7, '-', color='purple')
ax.set_xlabel('Time (years)', fontsize=15)
ax.set_xlim(2020, 2100)
ax.tick_params(axis='x', labelsize=14)
ax.set_ylabel('Temperature Change ($\degree$ C)',color='purple', fontsize=15)
ax.set_ylim(1, 6)
ax.tick_params(axis='y', colors="purple", labelsize=14)


#plot speaking rate data
ax1 = ax.twinx()
ax1.plot(time, r.iloc[:,index],'-',color='magenta')
ax1.set_xlim(2020, 2100)
ax1.set_ylabel('Speaking rate of opinion A',color='magenta', fontsize=15)
ax1.set_ylim(0, 1.1)
ax1.tick_params(axis='y', colors="magenta", labelsize=14)
