from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_iris

x, y = load_iris(return_X_y=True)

model = KNeighborsClassifier(n_neighbors=3).fit(x, y)

print(model.predict([x[0]]))
