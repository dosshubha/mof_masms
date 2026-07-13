# from tof import * #make sure to uncomment this and have the tof.py from navicat volcanic in the path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


ltof = -10
htof = 10
t = 473.15  # temperature
dGr = -151.1  # the reaction energy
x1 = np.linspace(-60, -10.0, 100)  # the limits of the descriptors on the x-axis
x2 = np.linspace(-95, -40.0, 100)  # the limits of the descriptors on the y-axis
coeff = [
    0,
    0,
    0,
    1,
    0,
    0,
    1,
]  # coefficient vector for identifying INT and TS in the cycle
tof_grid = np.zeros((len(x1), len(x2)))
for i in range(len(x1)):
    for j in range(len(x2)):
        a = np.array(
            [
                0.0,
                x1[i],
                lsr_int3[0][0] * x1[i] + lsr_int3[0][1] * x2[j] + lsr_int3[1],
                lsr_ts1[0][0] * x1[i] + lsr_ts1[0][1] * x2[j] + lsr_ts1[1],
                x2[j],
                lsr_int5[0][0] * x1[i] + lsr_int5[0][1] * x2[j] + lsr_int5[1],
                lsr_ts2[0][0] * x1[i] + lsr_ts2[0][1] * x2[j] + lsr_ts2[1],
            ]
        )
        tof = calc_tof(a, dGr, t, coeff, exact=True)[0]
        tof_grid[j, i] = np.log10(tof)
tof_grid = np.clip(tof_grid, ltof, htof)
fig, ax = plt.subplots(figsize=(4, 4))
cset = ax.imshow(
    # x1,
    # x2,
    tof_grid[::-1, :],
    extent=[x1.min(), x1.max(), x2.min(), x2.max()],
    cmap="RdYlBu_r",
    aspect="auto",
)
ax.set_xlim(x1.min(), x1.max())
ax.set_ylim(x2.min(), x2.max())
cbar = fig.colorbar(cset, location="top")
cbar.set_label(r"TOF(s$^{-1}$)", fontsize=18)
cbar.ax.tick_params(labelsize=14)
ax.set_xlabel(r"FECB [kcal/mol]", fontsize=18)
ax.set_ylabel(r"FEOF [kcal/mol]", fontsize=18)

ax.minorticks_on()
ax.tick_params(bottom=True, top=True, left=True, right=True)
ax.tick_params(which="major", length=8, width=1, direction="in", labelsize=15)
ax.tick_params(which="minor", length=4, width=1, direction="in", top=True, right=True)
plt.tight_layout()
# fig.savefig("/home/sdas/Downloads/TOF-Cu.png",dpi=600)
