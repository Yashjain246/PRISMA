# PRISMA designs

Query: n_h = 1.376, n_d = 1.39 (preset blood_jurkat)
Rules: Rmin<=0.1; objective max_fom
Configurations considered: 372. At least one design meets the request.


| # | stack | buffer nm | metal nm | top nm | S (deg/RIU) | FWHM (deg) | R_min | R_min diseased | FoM (1/RIU) | ok | ±5 % yield | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | MgF2/Ag/BSA | 2052.2 | 15.05 | 3.245 | 51.25 | 0.0163 | 0.100 | 0.721 | 3144 | yes | 0.42 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.72) |
| 2 | LiF/Ag/BSA | 2497.4 | 15.66 | 2.696 | 42.27 | 0.0191 | 0.095 | 0.765 | 2210 | yes | 0.46 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.76) |
| 3 | MgF2/Ag/graphenex1 | 1738.2 | 15.22 | 0.340 | 51.91 | 0.0369 | 0.083 | 0.542 | 1405 | yes | 0.56 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.54) |
| 4 | LiF/Ag/WS2x1 | 2261.9 | 15.01 | 0.800 | 41.60 | 0.0303 | 0.100 | 0.658 | 1373 | no | 0.46 | violates rules (closest found) |
| 5 | MgF2/Ag/WS2x2 | 1693.4 | 15.01 | 1.600 | 49.55 | 0.0365 | 0.092 | 0.477 | 1358 | yes | 0.48 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.48) |
