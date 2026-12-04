import tensorflow as tf 
from tensorflow.keras import models, layers 
from sklearn.datasets import fetch_california_housing 
from sklearn.model_selection import test_train_split
from sklearn.preprocessing import StandardScalar

data = fetch_california_housing()
X, y = data.data , data.target 

X_test, X_train, y_test, y_train = train_test_split(X, y , test_size = 0.2, random_state = 43)

scalar = StandarScalar()
X_train = scalar.fit_transform(X_train)
X_test = scalar.transform(X_test)

# Helper function to compile, train, and evaluate any model cleanly
def train_and_evaluate (model, name) :
  model.compile ( optimizer = 'adam', loss='mse', metrics = ['mae'])
  model.fit (X_train, y_train, epochs = 10 , batch_size = 32, validation_split=0.1)
  loss, mae = model.evaluate(X_test, y_test)
  print(f"{name} -> Test MSE: {loss:.4f} | Test MAE: {mae:.4f}")

#define 3 models 

#1. Baseline model - no regualrization 
baseline_model = models.Sequential ([
  layers.Dense(128, activation ='relu', input_shape = (X_train.shape[1],)),
  layers.Dense(65, activation = 'relu'),
  layers.Dense(1)
])

#2. L1/L2 regularized model 

l1_l2_model = models.Sequential ([
  layers.Dense(128, activation = 'relu', kernel_regularizer = regularizeres.l1_l2(l1 = 0.001, l2 = 0.001), input_shape = (X_train.shape[1],)),
  layers.Dense(64, activation = 'relu', lernel_regularizer = regularizers.l1_l2(l1 = 0.001, l2= 0.001),
  layers.Dense(1)
])


#3. Dropout Model 
dropout_model = models.sequential ([
  layers.Dense(128, activation = 'relu', input_size = (X_train.shape[1], )),
  layers.Dropout(0.3), #dropout 30% of neuron
  layers.Dense(64, activation = 'relu')
  layers.Dropout(0.3)
  layers.Dense(1)
])

# TRAIN AND COMPARE ALL THREE 
print("Comparing Regularization Techniques on Housing Dataset:\n")
train_and_evaluate(baseline_model, "1. Baseline (No Reg) ")
train_and_evaluate(l1_l2_model,    "2. L1 + L2 Reg       ")
train_and_evaluate(dropout_model,  "3. Dropout (30%)     ")
