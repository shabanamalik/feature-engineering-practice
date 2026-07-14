# feature-engineering-practice
# AI/ML Learning Journey — Feature Engineering & Extraction

Personal practice repository documenting my hands-on journey learning AI/ML fundamentals, built as part of my AI Engineering certification path (McKinsey Forward + self-study).

I'm learning "topic-led, not source-led" — picking one concept at a time, understanding the *why* behind every formula and line of code, and practicing on real datasets before moving on.

## Topics covered so far

- [x] **Pandas fundamentals** — Series, DataFrames, boolean filtering, data cleaning, `apply`/`map`, `groupby`, `pivot_table`, `merge`/`concat`
- [x] **Feature Scaling**
  - Min-Max Scaling
  - Absolute Maximum Scaling
  - Normalization (vector norm)
  - Standardization (Z-score)
  - Robust Scaling
- [x] **Feature Extraction**
  - Statistical methods — mean, median, std, correlation matrix
  - Dimensionality Reduction — PCA (Principal Component Analysis)
- [ ] Dimensionality Reduction — LDA, t-SNE *(upcoming)*
- [ ] Feature extraction for text, signals, images *(upcoming)*

## Datasets used

- [Titanic Passengers](https://www.kaggle.com/datasets/yasserh/titanic-dataset) (Kaggle)
- [House Prices](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) (Kaggle)

> Datasets aren't included in this repo — download from the links above and place them in a local `data/` folder before running the notebooks.

## Tools & libraries

```
pandas
scikit-learn
matplotlib
seaborn
numpy
```

## Suggested structure

```
├── notebooks/
│   ├── 01-pandas-fundamentals.ipynb
│   ├── 02-data-cleaning.ipynb
│   ├── 05-feature-scaling.ipynb
│   └── 07-feature-extraction-pca.ipynb
├── data/              # not pushed to GitHub — see Datasets section
├── requirements.txt
└── README.md
```

## Sample — PCA implementation

A snippet from my feature extraction practice, reducing Titanic's numeric features into 2 principal components:

```python
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv('titanic.csv')
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Exclude ID and target columns — they aren't real features
num_cols = df.select_dtypes(include='number').columns
num_cols = num_cols.drop(['PassengerId', 'Survived'])

# Scale before PCA — required, since PCA is sensitive to feature magnitude
scaler = StandardScaler()
scaled_data = scaler.fit_transform(df[num_cols])

# Reduce to 2 principal components
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(scaled_data)
reduced_df = pd.DataFrame(reduced_data, columns=['PC1', 'PC2'])

print(reduced_df.head())
print("Explained variance:", pca.explained_variance_ratio_)
```

## Notes

This is a running log of daily practice — code is intentionally simple and iterative as I build my ML foundations step by step, concept by concept.

## Connect

Following along or have feedback? Find me on [www.linkedin.com/in/shabanamalik786](#).
