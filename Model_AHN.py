import keras
import numpy as np
from keras import layers
from keras import backend as K
from keras.models import Sequential
from keras.layers import Conv1D, LSTM, Dense, Activation
from Evaluation import evaluation


def Model_AutoEn_Feat(data, Target):
    # This is the size of our encoded representations
    encoding_dim = 200  # 32 floats -> compression of factor 24.5, assuming the input is 784 floats
    # This is our input image
    input_img = keras.Input(shape=(data.shape))
    # "encoded" is the encoded representation of the input
    encoded = layers.Dense(encoding_dim, activation='relu')(input_img)
    # "decoded" is the lossy reconstruction of the input
    decoded = layers.Dense(Target.shape[1], activation='sigmoid')(encoded)

    # This model maps an input to its reconstruction
    autoencoder = keras.Model(input_img, decoded)
    # This model maps an input to its encoded representation
    encoder = keras.Model(input_img, encoded)
    # This is our encoded (32-dimensional) input
    encoded_input = keras.Input(shape=(encoding_dim,))
    # Retrieve the last layer of the autoencoder model
    decoder_layer = autoencoder.layers[-1]
    # Create the decoder model
    decoder = keras.Model(encoded_input, decoder_layer(encoded_input))
    autoencoder.compile(optimizer='adam', loss='binary_crossentropy')
    inp = autoencoder.input  # input placeholder
    outputs = [layer.output for layer in autoencoder.layers]  # all layer outputs
    functors = [K.function([inp], [out]) for out in outputs]  # evaluation functions
    test = data[:][np.newaxis, ...]
    tets = test[0, :, :]
    Feat = np.asarray(functors[1]([tets])).squeeze()
    return Feat


# Define RC-LSTM model
def build_model(Train_Data, Train_Target, Test_Data, Test_Target, batch_size):
    Train_Data = np.reshape(Train_Data, (Train_Data.shape[0], 1, Train_Data.shape[1]))
    Test_Data = np.reshape(Test_Data, (Test_Data.shape[0], 1, Test_Data.shape[1]))
    model = Sequential()
    # Convolutional layers
    model.add(Conv1D(64, 3, padding='same', input_shape=(1, Train_Data.shape[2])))
    model.add(Activation('relu'))
    # Residual connection
    residual = Conv1D(128, 1, padding='same')(model.layers[-1].output)
    model.add(Conv1D(128, 3, padding='same'))
    model.add(Activation('relu'))
    # model.add(Add()([residual, model.layers[-1].output]))
    # LSTM layer
    model.add(LSTM(64, return_sequences=True))
    model.add(Dense(Train_Target.shape[1]))
    model.compile(optimizer='Adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(Train_Data, Train_Target, epochs=5)
    pred = model.predict(Test_Data)

    return pred, model


def Model_AHN(Data, Target, batch_size):
    Feat = Model_AutoEn_Feat(Data, Target)

    learnperc = round(Feat.shape[0] * 0.75)  # Split Training and Testing Datas
    train_data = Feat[:learnperc, :]
    train_target = Target[:learnperc, :]
    test_data = Feat[learnperc:, :]
    test_target = Target[learnperc:, :]

    out, model = build_model(train_data, train_target, test_data, test_target, batch_size)
    pred = np.asarray(out)
    pred = np.reshape(pred, (pred.shape[0], pred.shape[2]))
    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0

    Eval = evaluation(pred, test_target)
    return Eval, pred


