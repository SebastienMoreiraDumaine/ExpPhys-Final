import numpy as np


for i in range(1, 100):
    sum = np.cos(2*np.pi*i/100) * np.sin(2*np.pi*i/100)

for i in range(1, 100):
    sum2 = np.cos(2*np.pi*i/100) * np.cos(2*np.pi*i/100)

for i in range(1, 100):
    sum3 = np.cos(2*np.pi*i/100) * np.cos(2*np.pi*i/100)

print(sum, sum2, sum3)