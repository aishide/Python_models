import tensorflow as tf 
from tensorflow.keras import models, layers
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#Load data (x = hosing features , y = pricing)
data = fetch_california_data()
X, y = data.data , data.target

#split into 80% training data and 20%testing data
X_train, X_test, y_train, y_test = train_test_split( X, y , test_size = 0.2, random_state = 43)

# Normalize data (Neural networks fail if numbers are huge; this scales them near 0)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#Building the model
#Sequential meaning stacking the layers 
model = models.Sequential ([
  layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
  layers.Dense(34, activation='relu'),
  layers.Dense(1)
])

#compile the model
'''
Adam -> automatically adjusts the weight optimizer = 'adam'
MSE -> predits the housing price loss='mse'
'''
model.compiler(optimizer = 'adam', loss = 'mse', metrics = ['mae'])

#Train and evaluate
# epochs=10 -> show the entire dataset to the model 10 times
model.fit(X_train , y_train, epochs=10, batch_size =32, validation_split = 0.2)

#test on unseen data 
loss, mae = model.evaluate(X_test, y_test)
print(f"Average Price error is: {mae:.2f}")
