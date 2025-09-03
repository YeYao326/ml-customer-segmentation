import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import math

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = df.copy()
    feats['log_revenue'] = (feats['revenue'] + 1).apply(lambda x: math.log(x))
    return feats[['orders','total_qty','log_revenue','avg_discount']]

def kmeans_segment(feats: pd.DataFrame, k: int = 4, random_state: int = 42):
    scaler = StandardScaler()
    X = scaler.fit_transform(feats)
    km = KMeans(n_clusters=k, n_init='auto', random_state=random_state)
    labels = km.fit_predict(X)
    return labels

def main():
    df = pd.read_csv('data/customer_metrics.csv')
    feats = build_features(df)
    labels = kmeans_segment(feats, k=4, random_state=42)
    df['segment'] = labels
    print("Cluster counts:")
    print(df['segment'].value_counts().sort_index())
    df.to_csv('customer_segments.csv', index=False)
    print("Saved -> customer_segments.csv")

if __name__ == '__main__':
    main()