# PRISMA designs

Query: n_h = 1.34, n_d = 1.35
Rules: Rmin<=0.1; objective max_fom
Configurations considered: 372. At least one design meets the request.


| # | stack | buffer nm | metal nm | top nm | S (deg/RIU) | FWHM (deg) | R_min | R_min diseased | FoM (1/RIU) | ok | ±5 % yield | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CYTOP/Ag/BSA | 1992.3 | 15.02 | 2.170 | 47.31 | 0.0126 | 0.096 | 0.577 | 3756 | yes | 0.45 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.58) |
| 2 | CYTOP/Ag/WS2x1 | 1836.4 | 15.01 | 0.800 | 46.58 | 0.0189 | 0.099 | 0.472 | 2461 | yes | 0.43 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.47) |
| 3 | CYTOP/Ag/WSe2x1 | 1822.2 | 15.01 | 0.700 | 46.86 | 0.0201 | 0.100 | 0.466 | 2328 | no | 0.43 | violates rules (closest found) |
| 4 | CYTOP/Ag/graphenex1 | 1747.6 | 15.06 | 0.340 | 47.72 | 0.0261 | 0.099 | 0.450 | 1827 | yes | 0.44 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.45) |
| 5 | CYTOP/Ag/MoSe2x1 | 1693.3 | 15.04 | 0.700 | 47.02 | 0.0293 | 0.095 | 0.372 | 1603 | yes | 0.47 | satisfies all rules; diseased-sample dip is shallow (R_min = 0.37) |
