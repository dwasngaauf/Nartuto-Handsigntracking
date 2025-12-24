import numpy as np
import pandas as pd
from keras.layers import LSTM, Dense, Dropout
from keras.models import Sequential
from sklearn.model_selection import train_test_split

print("Reading data...")
Bird = pd.read_csv(r"D:\qd\Handsigntracking\data\bird.txt", header=None)
Horse = pd.read_csv(r"D:\qd\Handsigntracking\data\horse.txt", header=None)  
Tiger = pd.read_csv(r"D:\qd\Handsigntracking\data\tiger.txt", header=None)

print(f"Bird: {len(Bird)} samples, {Bird.shape[1]} features")
print(f"Horse: {len(Horse)} samples, {Horse.shape[1]} features")  
print(f"Tiger: {len(Tiger)} samples, {Tiger.shape[1]} features")

X = []
y = []
no_of_timesteps = 10

dataset = Bird.iloc[:,:].values
n_sample = len(dataset)
for i in range(no_of_timesteps, n_sample):
    X.append(dataset[i-no_of_timesteps:i, :])
    y.append(0)  # Bird = 0

dataset = Horse.iloc[:,:].values
n_sample = len(dataset)
for i in range(no_of_timesteps, n_sample):
    X.append(dataset[i-no_of_timesteps:i, :])
    y.append(1)  # Horse = 1

dataset = Tiger.iloc[:,:].values
n_sample = len(dataset)
for i in range(no_of_timesteps, n_sample):
    X.append(dataset[i-no_of_timesteps:i, :])
    y.append(2)  # Tiger = 2

X, y = np.array(X), np.array(y)
print(f"Dataset shape: {X.shape}")
print(f"Labels - Bird: {np.sum(y==0)}, Horse: {np.sum(y==1)}, Tiger: {np.sum(y==2)}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Sequential()
model.add(LSTM(units=64, return_sequences=True, input_shape=(X.shape[1], X.shape[2])))
model.add(Dropout(0.3))
model.add(LSTM(units=64, return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(units=64))
model.add(Dropout(0.3))
model.add(Dense(units=32, activation='relu'))
model.add(Dense(units=3, activation='softmax'))

model.compile(
    optimizer="adam", 
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("Model summary:")
model.summary()

print("Start training...")
history = model.fit(
    X_train, y_train, 
    epochs=30,
    batch_size=32,
    validation_data=(X_test, y_test),
    verbose=1
)

model.save("hand_sign_model.h5")
print("done saving model: hand_sign_model.h5")

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTraining result:")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

print("Completed training!")