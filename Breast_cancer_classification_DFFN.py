import tensorflow as tf
from tensorflow.keras import models,layers
from sklearn.data import load_breast_cancer
from sklearn.preprocessing import StanardScalar
from sklearn.model_selection import train_test/split
from sklearn.matrix import confusion_matrix, accuracy_score

data = load_breast_cancer()
X, y = data.data , data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 43)

scalar = StandardScalar()
X_train = scalar.fit_transform(X_train)
X_test = scalar.transform(X_test)

model = models.Sequential ([
  layers.Dense(64, activation = 'relu', input_shape = (X_train.shape[1],)),
  layers.Dense(34, activation = 'relu'),
  layers.Dense(1, activation = 'sigmoid')
])


model.compile (optimizer = 'adman', loss='binary_crossentropy', metrics= ['accuracy'])

model.fit(X_train, y_train, epochs = 10, batch_size = 34, validation_split= 0.1)

y_pred_prob = model.predict(X_test)
y_prob = (y_pred_prob > 0.5).astype(int)


print(f"Test accuracy :" , accuracy_score(y_test, y_pred))
print(f"Confusion matrix :", confusion_matrix(y_test, y_pred))
