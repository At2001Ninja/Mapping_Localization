import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import re

data1 = np.loadtxt("/home/hs-coburg.de/nir6645s/dataset/dataset/poses/02.txt")
data2 = pd.read_csv("/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/results_semanitc/res_seq-02_vc-100cm.csv")

x1 = data1[:,0]
y1 = data1[:,1]

def get_xy(pose_str):
    nums = re.findall(r'-?\d+\.\d+e[+-]\d+|-?\d+\.\d+', pose_str)
    nums = [float(n) for n in nums]
    x = nums[3]
    y = nums[7]
    return x, y
    
x2, y2 = zip(*data2['pose'].apply(get_xy))
xg, yg = zip(*data2['gt_pose'].apply(get_xy))

plt.plot(x2, y2, color='blue', label='Estimated')
plt.plot(xg, yg, color='red', label='Ground Truth')

plt.xlabel('X')
plt.ylabel('Y')
plt.title('Trajectory Comparison')
plt.legend()
plt.axis('equal')
plt.grid(True)
plt.show()

