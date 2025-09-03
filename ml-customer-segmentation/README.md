# Customer Segmentation (KMeans)

Cluster customers by purchase behavior for downstream targeting and analysis.

## How to Run
```bash
pip install -r requirements.txt
python segment.py
```

Outputs:
- `customer_segments.csv` with a `segment` label per customer

## Notes
- Revenue log transform to reduce skew
- Standardization before KMeans
- Reproducible clusters with fixed random seed
