import numpy as np
# https://www.tensorflow.org/guide/keras/rnn
from keras.layers import LSTM, Dense, Conv1D
from keras.models import Sequential
from Evaluation import evaluation


def Model_RNN(train_data, train_target, test_data, test_target, batch_size):
    out, model = RNN_train(train_data, train_target, test_data, test_target, batch_size)  # RNN
    pred = out
    Eval = evaluation(pred, test_target)
    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0
    return Eval, pred


def RNN_train(trainX, trainY, testX, testY, batch_size):
    batch_size = 4
    Train_X = np.resize(trainX, (trainX.shape[0], 1, 256))
    Test_X = np.resize(testX, (testX.shape[0], 1, 256))

    model = Sequential()
    model.add(LSTM(10, activation='relu', input_shape=(1, Train_X.shape[2])))
    model.add(Dense(trainY.shape[1]))
    model.compile(loss='mean_squared_error', optimizer='adam')
    model.fit(Train_X, trainY, epochs=10)
    testPredict = model.predict(Test_X)
    return testPredict, model
