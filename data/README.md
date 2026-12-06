# Data

The experiments use the public solar and wind data of the State Grid renewable-energy generation
forecasting competition:

> Y. Chen and J. Xu, "Solar and wind power data from the Chinese State Grid Renewable Energy
> Generation Forecasting Competition," *Scientific Data*, vol. 9, no. 1, p. 577, 2022.
> https://doi.org/10.1038/s41597-022-01696-6

Download the site files from the data record linked in that article and place them here, unchanged:

```
data/
  data_solar/
    Solar station site 1 (Nominal capacity-50MW).xlsx
    ...
    Solar station site 8 (Nominal capacity-30MW).xlsx
  data_wind/
    Wind farm site 1 (Nominal capacity-99MW).xlsx
    ...
    Wind farm site 6 (Nominal capacity-96MW).xlsx
```

Sites 1-8 of the paper are the eight solar stations and sites 9-14 the six wind farms, in the order
listed in `src/common.py` (`SITES`). The exact file names expected by the loader are listed there as
well. The data are not redistributed in this repository; their license is the one stated in the
data record.

The first run of any script converts each workbook into a cached pickle under `outputs/cache/`.
