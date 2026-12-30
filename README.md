# Customer Segmentation

[Read the research report (PDF)](https://aseef-portfolio.vercel.app/reports/customer-segmentation.pdf)

This project groups 440 wholesale customers by annual spending across six product categories. Channel and Region provide context for interpreting the groups and are excluded from model fitting.

## Results

**K-Means with two clusters** identified 252 Fresh and Frozen-oriented customers and 188 Grocery and household-oriented customers. The second group accounted for 42.7% of customers and 57.7% of observed spending.

| Primary model metric | Result |
|---|---:|
| Silhouette score | 0.2903 |
| Davies–Bouldin index | 1.3515 |
| Mean adjusted Rand index across 20 random seeds | 1.0000 |
| Mean adjusted Rand index across 20 subsamples of 80% | 0.9690 |

The analysis compares K-Means, Ward agglomerative clustering and DBSCAN after applying log1p and standardizing each feature. The two-cluster K-Means solution was more stable under subsampling than the three-cluster alternative, although the groups overlap.

![Median spending by segment relative to the overall median](figures/primary_relative_spending.png)

## Run

From the project root, run the following commands in a Python environment (tested with Python 3.13.1).

```sh
python -m pip install -r requirements.txt
python customer_segmentation.py
```

The script reads `Wholesale customers data.csv` and regenerates the [figures](figures/) and [results](results/).

## Data

Margarida Cardoso (2013). [Wholesale customers](https://doi.org/10.24432/C5030X). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
