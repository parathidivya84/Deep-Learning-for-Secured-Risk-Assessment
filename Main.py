import pandas as pd
from numpy import matlib
from tinyec import registry
from ABE import ABE
from AES import AES
from CBOA import CBOA
from DES import DES
from ECC import ECC
from EOO import EOO
from Global_vars import Global_vars
from HECC import HECC
from Model_AHN import Model_AHN
from Model_AutoEn import Model_AutoEn
from Model_LSTM import Model_LSTM
from Model_RNN import Model_RNN
from Model_Resnet import Model_Resnet
from Obj_fun import objfun
from Plot_results import *
from Proposed import Proposed
from ROF import ROF
from SSA import SSA

#  Read the dataset
an = 0
if an == 1:
    Data = pd.read_csv('./Dataset/Dataset_1/APA-DDoS-Dataset/APA-DDoS-Dataset.csv')
    datas = Data.drop(['frame.time', 'ip.src', 'ip.dst', 'Label'], axis=1)
    Datas = np.asarray(datas)
    labels = Data.get(['Label'])
    tar = np.asarray(labels)
    # unique coden
    df = pd.DataFrame(tar)
    uniq = df[0].unique()
    Tar = np.asarray(df[0])
    target = np.zeros((Tar.shape[0], len(uniq)))  # create within rage zero values
    for uni in range(len(uniq)):
        index = np.where(Tar == uniq[uni])
        target[index[0], uni] = 1
    np.save('Data.npy', Datas)  # Save the Data
    np.save('Target.npy', target)  # Save the Target

#  Read the Encryption dataset
an = 0
if an == 1:
    Data = pd.read_csv('./Dataset/Encryption_Dataset/diabetes.csv')
    datas = Data.drop(['Outcome'], axis=1)
    Datas = np.asarray(datas)
    labels = Data.get(['Outcome'])
    tar = np.asarray(labels)
    # unique coden
    df = pd.DataFrame(tar)
    uniq = df[0].unique()
    Tar = np.asarray(df[0])
    target = np.zeros((Tar.shape[0], len(uniq)))  # create within rage zero values
    for uni in range(len(uniq)):
        index = np.where(Tar == uniq[uni])
        target[index[0], uni] = 1
    np.save('Encryption_Data.npy', Datas)  # Save the Data
    np.save('Encryption_Target.npy', target)  # Save the Target

# Classification
an = 0
if an == 1:
    Feature = np.load('Data.npy', allow_pickle=True)
    Target = np.load('Target.npy', allow_pickle=True)
    Feat = Feature
    EVAL = []
    batch_size = [4, 8, 16, 32, 64]
    for act in range(len(batch_size)):
        learnperc = round(Feat.shape[0] * 0.75)  # Split Training and Testing Datas
        Train_Data = Feat[:learnperc, :]
        Train_Target = Target[:learnperc, :]
        Test_Data = Feat[learnperc:, :]
        Test_Target = Target[learnperc:, :]
        Eval = np.zeros((5, 25))
        Eval[0, :], pred1 = Model_Resnet(Train_Data, Train_Target, Test_Data, Test_Target, batch_size[act])  # Model DTCNN
        Eval[1, :], pred2 = Model_LSTM(Train_Data, Train_Target, Test_Data, Test_Target, batch_size[act])  # Model LSTM
        Eval[2, :], pred3 = Model_AutoEn(Train_Data, Train_Target, Test_Data, Test_Target, batch_size[act])  # Model AutoEn
        Eval[3, :], pred4 = Model_RNN(Train_Data, Train_Target, Test_Data,
                                      Test_Target, batch_size[act])  # Model GRU
        Eval[4, :], pred5 = Model_AHN(Feature, Target, batch_size[act])  # Model AutoEn + ResLSTM
        EVAL.append(Eval)
    np.save('Eval_all.npy', EVAL)  # Save Eval all

# Optimization for Cryptography
an = 0
if an == 1:
    Feature = np.load('Encryption_Data.npy', allow_pickle=True)
    Target = np.load('Encryption_Target.npy', allow_pickle=True)
    curve = registry.get_curve('brainpoolP256r1')
    Blocksize = [5, 10, 15, 20, 25]
    for j in range(len(Blocksize)):
        blocl = Blocksize
        Feat = Feature
        Target = Target
        Global_vars.Feat = Feature
        Global_vars.Target = Target
        Global_vars.Curves = curve
        Npop = 10  # no of population
        Chlen = 16
        xmin = matlib.repmat((0 * np.zeros((1, Chlen))), Npop, 1)
        xmax = matlib.repmat((1 * np.ones((1, Chlen))), Npop, 1)
        initsol = np.zeros(xmin.shape)
        for p1 in range(Npop):
            for p2 in range(Chlen):
                initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
        fname = objfun  # objective function
        Max_iter = 50  # maximum iterations

        print("EOO...")
        [bestfit1, fitness1, bestsol1, time1] = EOO(initsol, fname, xmin, xmax, Max_iter)

        print("RFO...")
        [bestfit2, fitness2, bestsol2, time2] = ROF(initsol, fname, xmin, xmax, Max_iter)

        print("CBOA...")
        [bestfit3, fitness3, bestsol3, time3] = CBOA(initsol, fname, xmin, xmax, Max_iter)

        print("SSA...")
        [bestfit4, fitness4, bestsol4, time4] = SSA(initsol, fname, xmin, xmax, Max_iter)

        print("PROPOSED...")
        [bestfit5, fitness5, bestsol5, time5] = Proposed(initsol, fname, xmin, xmax, Max_iter)

        BestSol = [bestsol1.squeeze(), bestsol2.squeeze(), bestsol3.squeeze(), bestsol4.squeeze(), bestsol5.squeeze()]
        np.save('BestSol_cls.npy', np.asarray(BestSol))

# Cryptography
an = 0
if an == 1:
    Data = np.load('Encryption_Data.npy', allow_pickle=True)
    curve = np.load('Curves.npy', allow_pickle=True)
    BestSol = np.load('BestSol_cls.npy', allow_pickle=True)
    EVAL = []
    NoOfBlocks = [5, 10, 15, 20, 25]
    Eval = np.zeros((5, 4))
    for n in range(len(NoOfBlocks)):
        for j in range(BestSol.shape[0]):
            sol = np.round(BestSol[j, :]).astype(np.int16)
            Eval[j, :] = HECC(Data, curve, NoOfBlocks[n])
        Eval[0, :] = AES(Data)
        Eval[1, :] = DES(Data)
        Eval[2, :] = ABE(Data)
        Eval[3, :] = ECC(Data)
        Eval[4, :] = HECC(Data, curve, NoOfBlocks[n])
        EVAL.append(Eval)
    Eval_all = np.asarray(EVAL)
    Encryption_Time = Eval_all[:, :, 0]
    Decryption_Time = Eval_all[:, :, 1]
    Memory_size = Eval_all[:, :, 2]
    Computational_time = Eval_all[:, :, 3]
    np.save('Encryption_time.npy', Encryption_Time)
    np.save('Decryption_time.npy', Decryption_Time)
    np.save('Memory Size.npy', Memory_size)
    np.save('Total Consumption time.npy', Computational_time)

plotConvResults()
ROC_curve()
Plot_Batchsize()
Plot_Kfold()
Plot_encryption()
