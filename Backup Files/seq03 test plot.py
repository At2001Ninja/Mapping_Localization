import numpy as np

poses = np.loadtxt("/home/hs-coburg.de/nir6645s/dataset/dataset/poses/03.txt")

x = poses[:, 3]
z = poses[:, 11]

frames = list(range(0, 801, 50))

print("Frame    X(m)     Z(m)    Heading(deg)")
print("----------------------------------------")

for f in frames:
    if f == 0:
        dx = x[1] - x[0]
        dz = z[1] - z[0]
    else:
        dx = x[f] - x[f-1]
        dz = z[f] - z[f-1]

    heading = np.degrees(np.arctan2(dz, dx))

    print(f"{f:5d}  {x[f]:8.2f}  {z[f]:8.2f}  {heading:10.2f}")

