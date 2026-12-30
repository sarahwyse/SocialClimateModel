#code to plot violin for no tiping points, heat map for tipping point simulations
#import packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#read in data from file
temp = pd.read_csv(r'C:\Users\sarah\Documents\School_Graduate\Thesis\Code\SimulationData\data_temp.csv', header=None)
r = pd.read_csv(r'C:\Users\sarah\Documents\School_Graduate\Thesis\Code\SimulationData\data_r.csv', header=None)


#get final temparture and speaking rate at the end of each simualtion
temp_final = temp.iloc[-1,:]
r_final = r.iloc[-1,:]

#separate temperature data into tip and no-tip using indices, get year of any tips
        #simulations that had a tipping event have r=1 at the end of the simulation
index_tip = np.array([])
year = np.array([])
index_noTip = np.array([])

for i in range(10000):
    if r_final[i] == 1:
        index_tip = np.append(index_tip,i)
        year = np.append(year, (r.iloc[:,i]==1).idxmax()/365+2020)
    else:
        index_noTip = np.append(index_noTip,i)

#round values to plot in heatmap
year = np.floor(year) #round down to current year
temp_heatmap = round(temp_final[index_tip]-13.7,1) #round to closest .1 and subtract 13.7 to get temperature change

#build contingency table fot heatmap
heatData = pd.crosstab(temp_heatmap, year)
heatData = heatData.reindex(columns=['2020.0', '2021.0', *heatData.columns], fill_value=0)

#violin plot for no tip, subtract 13.7 from final temperature values to get the change from pre-industrial times
plt.figure(figsize=(3, 4)) 
sns.violinplot(temp_final[index_noTip]-13.7, color="purple")
plt.ylabel('2100 temperature change ($\degree$ C)', fontsize=15)
plt.xlabel('No tipping point', fontsize=15)
plt.ylim(1, 6)
plt.tick_params(axis='y', labelsize=14)


#heat map for tipping point
plt.figure(figsize=(6,5))
ax = sns.heatmap(heatData, annot=False, fmt="d", cmap="rocket_r", cbar=True, xticklabels=20, yticklabels=7)
plt.ylabel('2100 temperature change ($\degree$ C)', fontsize=15)
plt.xlabel('Time of tip (years)', fontsize=15)
ax.invert_yaxis()
plt.xticks(rotation=0)
plt.tick_params(axis='x', labelsize=13)
plt.tick_params(axis='y', labelsize=13)