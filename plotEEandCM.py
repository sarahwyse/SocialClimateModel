#code to plot extreme events counts and committed minority figures

#import packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#read in data from file
EE = pd.read_csv(r'C:\Users\sarah\Documents\School_Graduate\Thesis\Code\SimulationData\data_EE.csv', header=None)
CM = pd.read_csv(r'C:\Users\sarah\Documents\School_Graduate\Thesis\Code\SimulationData\data_CM.csv', header=None)

#use data for each of the indices (min=3043, end_max=3969, overall_max=3375, late tip=5181)
index = 5181

#make array for time (to plot values on x-axis)
time = np.arange(2020,2100,1/365)
years = np.arange(2020,2100,1)

#group EE data into bins for each year (there are 80 years being simulated)
EE_counts = np.zeros(int(80))
EE_counts[0] = 0 
for i in range(80):
    #sum the counts for each year (each 365 data points)
    EE_counts[i] = np.sum(EE.iloc[i*365:(i+1)*365, index])

#generate figure
fig, ax = plt.subplots(figsize=(6,5))

#plot extreme events data
plt.bar(years, EE_counts, color='purple')
ax.set_xlabel('Time (years)', fontsize=15)
ax.set_xlim(2020, 2100)
ax.tick_params(axis='x', labelsize=14)
ax.set_ylabel('Number of extreme events', color='purple', fontsize=15)
ax.set_ylim(0, 16)
ax.set_yticks([0,4,8,12,16])
ax.tick_params(axis='y', colors="purple", labelsize=14)

#plot decaying cumulative sum and dashed line for tipping point
ax1 = ax.twinx()
ax1.plot(time, CM.iloc[:,[index]],'-',color='magenta')
ax1.axhline(y=0.3086, color='magenta', linestyle='--') #, linewidth=2
ax1.set_ylabel('Decaying cumulative sum',color='magenta', fontsize=15)
ax1.set_ylim(0, 0.35)
ax1.set_yticks([0,0.1,0.2,0.3])
ax1.tick_params(axis='y', colors="magenta", labelsize=14)
