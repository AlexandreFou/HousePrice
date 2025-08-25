import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    'Surface': [50, 60, 70, 80, 90],
    'Chambres': [1, 2, 2, 3, 3],
    'Prix': [100000, 120000, 130000, 150000, 160000]
}

df = pd.DataFrame(data)
print(df)
X = df[['Surface', 'Chambres']]
y = df['Prix']

model = LinearRegression()
model.fit(X, y)

nouvelle_maison = [[75, 2]]
prix_pred = model.predict(nouvelle_maison)
print(f"Prix prédit : {prix_pred[0]:.2f} $")
