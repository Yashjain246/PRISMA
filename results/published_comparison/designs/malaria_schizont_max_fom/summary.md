# PRISMA designs

Query: n_h = 1.408, n_d = 1.371 (preset malaria_schizont)
Rules: Rmin<=0.1; objective max_fom
Configurations considered: 372. At least one design meets the request.


| # | stack | buffer nm | metal nm | top nm | S (deg/RIU) | FWHM (deg) | R_min | R_min diseased | FoM (1/RIU) | ok | ±5 % yield | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | LiF/Ag/BSA | 1396.7 | 15.08 | 2.320 | 51.93 | 0.0181 | 0.100 | 0.570 | 2874 | yes | 0.42 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.57) |
| 2 | MgF2/Ag/BSA | 1060.8 | 17.11 | 4.089 | 59.87 | 0.0218 | 0.012 | 0.565 | 2743 | yes | 0.57 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.57) |
| 3 | MgF2/Ag/WSe2x3 | 1089.7 | 15.58 | 2.100 | 58.19 | 0.0235 | 0.087 | 0.178 | 2477 | yes | 0.29 | satisfies all rules |
| 4 | MgF2/Ag/WS2x3 | 1077.0 | 15.36 | 2.400 | 57.63 | 0.0234 | 0.051 | 0.244 | 2462 | yes | 0.47 | satisfies all rules |
| 5 | LiF/Ag/WS2x1 | 1341.6 | 15.37 | 0.800 | 51.19 | 0.0246 | 0.100 | 0.355 | 2084 | no | 0.42 | violates rules (closest found) |
