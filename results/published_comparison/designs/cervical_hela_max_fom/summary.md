# PRISMA designs

Query: n_h = 1.368, n_d = 1.392 (preset cervical_hela)
Rules: Rmin<=0.1; objective max_fom
Configurations considered: 372. At least one design meets the request.


| # | stack | buffer nm | metal nm | top nm | S (deg/RIU) | FWHM (deg) | R_min | R_min diseased | FoM (1/RIU) | ok | ±5 % yield | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | MgF2/Ag/BSA | 2493.9 | 15.02 | 2.959 | 48.02 | 0.0160 | 0.100 | 0.961 | 3011 | no | 0.45 | violates rules (closest found) |
| 2 | MgF2/Ag/graphenex1 | 2013.8 | 15.47 | 0.340 | 48.77 | 0.0392 | 0.099 | 0.863 | 1245 | yes | 0.45 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.86) |
| 3 | MgF2/Ag/WS2x2 | 1900.5 | 15.01 | 1.600 | 46.81 | 0.0406 | 0.099 | 0.777 | 1152 | yes | 0.45 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.78) |
| 4 | LiF/Ag/WS2x1 | 2499.4 | 16.03 | 0.800 | 39.85 | 0.0358 | 0.100 | 0.911 | 1114 | yes | 0.43 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.91) |
| 5 | MgF2/Ag/WSe2x2 | 1884.1 | 15.01 | 1.400 | 47.32 | 0.0450 | 0.100 | 0.773 | 1053 | yes | 0.44 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.77) |
