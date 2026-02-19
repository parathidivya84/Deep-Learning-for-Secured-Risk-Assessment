import numpy as np
from Evaluation import evaluation
from tensorflow.keras import layers, models


def residual_block(x, filters, kernel_size=3, strides=1):
    shortcut = x

    y = layers.Conv1D(filters, kernel_size, padding='same', strides=strides)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation('relu')(y)

    y = layers.Conv1D(filters, kernel_size, padding='same')(y)
    y = layers.BatchNormalization()(y)

    if strides > 1:
        shortcut = layers.Conv1D(filters, 1, strides=strides, padding='same')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    y = layers.add([y, shortcut])
    y = layers.Activation('relu')(y)
    return y


def build_resnet(input_shape, num_classes, batch_size):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv1D(64, 7, strides=2, padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling1D(pool_size=3, strides=2, padding='same')(x)

    x = residual_block(x, 64)
    x = residual_block(x, 64)
    x = residual_block(x, 128, strides=2)
    x = residual_block(x, 128)

    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    return model


def Model_Resnet(train_data, train_target, test_data, test_target, batch_size):

    Train_x = np.reshape(train_data, (train_data.shape[0], 1, train_data.shape[1]))
    Test_x = np.reshape(test_data, (test_data.shape[0], 1, test_data.shape[1]))
    input_shape = Train_x.shape[1:]
    num_classes = train_target.shape[1]
    model = build_resnet(input_shape, num_classes, batch_size)
    model.compile(optimizer='Adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()
    model.fit(Train_x, train_target)
    pred = model.predict(Test_x)
    pred = np.asarray(pred)
    Eval = evaluation(pred, test_target)
    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0
    return Eval, pred

