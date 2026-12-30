#code used to pull out the case studies (e.g., highest max temp)

#import packages
import numpy as np
import pandas as pd

#read in data from file
temp = pd.read_csv(r'C:\Users\sarah\Documents\School_Graduate\Thesis\Code\SimulationData\data_temp.csv', header=None)
r = pd.read_csv(r'C:\Users\sarah\Documents\School_Graduate\Thesis\Code\SimulationData\data_r.csv', header=None)

#get index of min final temp (min overall is not required since the overall min is the initial condition)
min_temp_index = (temp.iloc[:, [-1]]).idxmin()
#3043 - value of ____

#get index of max temp at end
max_temp_index = (temp.iloc[:, [-1]]).idxmax()
#3969 - value of ___

#get index of maximum overall temp (find max of each row/simulation, then max of the simualtions)
overall_max_temp_index = np.argmax(temp.max(axis=1))
#3375 - value of ____


#find index of r=1 for each simulation, choose one with a late tipping point (there are many)
index_r1 = r.eq(1).idxmax(axis=1)

#5181 has a late tip (10 years before end of simulations) - value of ____