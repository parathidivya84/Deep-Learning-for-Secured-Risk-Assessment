import numpy as np
import warnings
from sklearn.metrics import roc_curve, roc_auc_score
from itertools import cycle
from prettytable import PrettyTable

warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt


def Statistical(val):
    v = np.zeros(5)
    v[0] = max(val)
    v[1] = min(val)
    v[2] = np.mean(val)
    v[3] = np.median(val)
    v[4] = np.std(val)
    return v


def plotConvResults():
    # matplotlib.use('TkAgg')
    Fitness = np.load('Fitness.npy', allow_pickle=True)
    Algorithm = ['TERMS', 'EOO', 'RFO', 'CBOA', 'SSA', 'ESSA']
    Terms = ['BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD']
    Datasize = [500, 1000, 1500, 2000, 2500]
    for i in range(5):
        Conv_Graph = np.zeros((5, 5))
        for j in range(5):  # for 5 algms
            Conv_Graph[j, :] = Statistical(Fitness[i, j, :])

        Table = PrettyTable()
        Table.add_column(Algorithm[0], Terms)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], Conv_Graph[j, :])
        print('--------------------------------------------------Datasize-', Datasize[i], ' Statistical Analysis  ',
              '--------------------------------------------------')
        print(Table)

        length = np.arange(50)
        Conv_Graph = Fitness[i]
        plt.plot(length, Conv_Graph[0, :], color='r', linewidth=3, marker='*', markerfacecolor='red',
                 markersize=12, label='EOO')
        plt.plot(length, Conv_Graph[1, :], color='g', linewidth=3, marker='*', markerfacecolor='green',
                 markersize=12, label='RFO')
        plt.plot(length, Conv_Graph[2, :], color='b', linewidth=3, marker='*', markerfacecolor='blue',
                 markersize=12, label='CBOA')
        plt.plot(length, Conv_Graph[3, :], color='m', linewidth=3, marker='*', markerfacecolor='magenta',
                 markersize=12, label='SSA')
        plt.plot(length, Conv_Graph[4, :], color='k', linewidth=3, marker='*', markerfacecolor='black',
                 markersize=12, label='ESSA')
        plt.xlabel('No. of Iteration')
        plt.ylabel('Cost Function')
        plt.legend(loc=1)
        # plt.savefig("./Results/Conv_%s.png" % (i + 1))
        plt.show()


def ROC_curve():
    lw = 2
    cls = ['Resnet', 'RNN', 'Autoencoder', 'LSTM', 'AttHN']
    Actual = np.load('Target.npy', allow_pickle=True)
    colors = cycle(["#fe2f4a", "#0165fc", "#ffff14", "lime",
                    "black"])
    for i, color in zip(range(len(cls)), colors):  # For all classifiers
        Predicted = np.load('Y_Score.npy', allow_pickle=True)[0][i]
        false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual.ravel(), Predicted.ravel())
        roc_auc = roc_auc_score(Actual.ravel(), Predicted.ravel())
        roc_auc = roc_auc * 100
        plt.plot(
            false_positive_rate1,
            true_positive_rate1,
            color=color,
            lw=lw,
        label=f'{cls[i]} (AUC = {roc_auc:.2f} %)')
    plt.plot([0, 1], [0, 1], "k--", lw=lw)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontname="Arial", fontsize=15, fontweight='bold', color='k')
    plt.ylabel("True Positive Rate", fontname="Arial", fontsize=15, fontweight='bold', color='k')
    plt.xticks(fontname="Arial", fontsize=15, fontweight='bold', color='#1d3557')
    plt.yticks(fontname="Arial", fontsize=15, fontweight='bold', color='#1d3557')
    plt.title("ROC Curve")
    plt.legend(loc="lower right", prop={'weight':'bold', 'size':12})
    path = "./Results/ROC.png"
    plt.savefig(path)
    plt.show()


def Plot_Batchsize():
    eval = np.load('Evaluates.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'NPV', 'FDR', 'F1 Score', 'MCC',
             'FOR', 'PT',
             'BA', 'FM', 'BM', 'MK', 'PLHR', 'lrminus', 'DOR', 'Prevalence', 'TS']
    Graph_Term = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    for i in range(eval.shape[0]):
        for j in range(len(Graph_Term)):
            Graph = np.zeros((eval.shape[1], eval.shape[2]))
            for k in range(eval.shape[1]):
                for l in range(eval.shape[2]):
                    Graph[k, l] = eval[i, k, l, Graph_Term[j] + 4]

            fig = plt.figure()
            fig.canvas.manager.set_window_title('Batch Size')
            ax = fig.add_axes([0.15, 0.1, 0.7, 0.8])
            X = np.arange(5)
            ax.bar(X + 0.00, Graph[:, 0], color='#FFC125', edgecolor='w', width=0.15, label="Resnet")
            ax.bar(X + 0.15, Graph[:, 1], color='#8DEEEE', edgecolor='w', width=0.15, label="RNN")
            ax.bar(X + 0.30, Graph[:, 2], color='#FF1493', edgecolor='w', width=0.15, label="Autoencoder")
            ax.bar(X + 0.45, Graph[:, 3], color='#21fc0d', edgecolor='w', width=0.15, label="LSTM")
            ax.bar(X + 0.60, Graph[:, 4], color='k', edgecolor='w', width=0.15, label="AttHN")

            plt.xticks(X + 0.15, ('4', '8', '16', '32', '64'))
            plt.xlabel('Batch Size', fontname="Arial", fontsize=12, fontweight='bold', color='#35530a')
            plt.ylabel(Terms[Graph_Term[j]], fontname="Arial", fontsize=12, fontweight='bold', color='#35530a')
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.14), ncol=3, fancybox=True,
                       shadow=False)
            path = "./Results/Journal/Batch_Size_%s_bar.png" % (Terms[Graph_Term[j]])
            plt.savefig(path)
            plt.show()


def Plot_Kfold():
    eval = np.load('Eval_all_KFolds.npy', allow_pickle=True)
    Terms = ['Accuracy', 'F1 Score', 'TS', 'DOR', 'BA', 'FM', 'BM', 'Sensitivity', 'MCC', 'Specificity', 'Precision',
             'FPR', 'FNR', 'NPV',
             'FDR', 'FOR', 'PT',
             'MK', 'PLHR', 'lrminus', 'Prevalence']
    Classifier = ['TERMS', 'Resnet', 'RNN', 'Autoencoder', 'LSTM', 'AttHN']
    for i in range(eval.shape[0]):
        value1 = eval[i, :, 4:]

        Table = PrettyTable()
        Table.add_column(Classifier[0], Terms[0:5])
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value1[j, 0:5])
        print('-------------------------------------------------- KFOld-', i + 1,
              'Classifier Comparison',
              '--------------------------------------------------')
        print(Table)


def Plot_Encryp():
    for n in range(1):
        Time = np.load('Encryption_time.npy', allow_pickle=True)[n]
        Graph_Time = Time

        X = np.arange(5)
        plt.plot(X, Graph_Time[:, 0], color='#00FF00', linewidth=3, marker='*', markerfacecolor='red',
                 markersize=17,
                 label="EOO-OK-HECC")
        plt.plot(X, Graph_Time[:, 1], color='#FFFF00', linewidth=3, marker='*', markerfacecolor='green',
                 markersize=17,
                 label='RFO-OK-HECC')
        plt.plot(X, Graph_Time[:, 2], color='#4169E1', linewidth=3, marker='*', markerfacecolor='magenta',
                 markersize=17,
                 label="CBOA-OK-HECC")
        plt.plot(X, Graph_Time[:, 3], color='#FF69B4', linewidth=3, marker='*', markerfacecolor='blue',
                 markersize=17,
                 label="SSA-OK-HECC")
        plt.plot(X, Graph_Time[:, 4], color='k', linewidth=3, marker='*', markerfacecolor='black',
                 markersize=17,
                 label="ESSA-OK-HECC")
        plt.xticks(X, ['500', '1000', '1500', '2000', '2500'])
        plt.ylabel('Encryption time')
        plt.xlabel('DataSize (KB)')
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
        path = "./Results/encry_time_enc.png"
        plt.savefig(path)
        plt.show()

        fig = plt.figure()
        ax = fig.add_axes([0.12, 0.12, 0.8, 0.8])
        X = np.arange(5)
        ax.bar(X + 0.00, Graph_Time[:, 5], color='#FF9912', width=0.10, label="RSA")
        ax.bar(X + 0.10, Graph_Time[:, 6], color='#00EEEE', width=0.10, label="ElGamal")
        ax.bar(X + 0.20, Graph_Time[:, 7], color='#D15FEE', width=0.10, label="ECC")
        ax.bar(X + 0.30, Graph_Time[:, 8], color='#FFAEB9', width=0.10, label="HECC")
        ax.bar(X + 0.40, Graph_Time[:, 4], color='k', width=0.10, label="ESSA-OK-HECC")
        plt.xticks(X + 0.20, ['500', '1000', '1500', '2000', '2500'])
        plt.ylabel('Encryption time')
        plt.xlabel('DataSize (KB)')
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.13), ncol=3, fancybox=True, shadow=True)
        path = "./Results/encry_time_enc_mod.png"
        plt.savefig(path)
        plt.show()


def Plot_Decryp():
    Time = np.load('Decryption_time.npy', allow_pickle=True)[0]
    Graph_Time = Time

    X = np.arange(5)

    plt.plot(X, Graph_Time[:, 0], color='#00FF00', linewidth=3, marker='*', markerfacecolor='red',
             markersize=17,
             label="EOO-OK-HECC")
    plt.plot(X, Graph_Time[:, 1], color='#FFFF00', linewidth=3, marker='*', markerfacecolor='green',
             markersize=17,
             label='RFO-OK-HECC')
    plt.plot(X, Graph_Time[:, 2], color='#4169E1', linewidth=3, marker='*', markerfacecolor='magenta',
             markersize=17,
             label="CBOA-OK-HECC")
    plt.plot(X, Graph_Time[:, 3], color='#FF69B4', linewidth=3, marker='*', markerfacecolor='blue',
             markersize=17,
             label="SSA-OK-HECC")
    plt.plot(X, Graph_Time[:, 4], color='k', linewidth=3, marker='*', markerfacecolor='black',
             markersize=17,
             label="ESSA-OK-HECC")
    plt.xticks(X, ['500', '1000', '1500', '2000', '2500'])
    plt.ylabel('Decryption time')
    plt.xlabel('DataSize (KB)')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
    path = "./Results/decrypt_time_enc.png"
    plt.savefig(path)
    plt.show()

    fig = plt.figure()
    ax = fig.add_axes([0.12, 0.12, 0.8, 0.8])
    X = np.arange(5)
    ax.bar(X + 0.00, Graph_Time[:, 5], color='#FF9912', width=0.10, label="RSA")
    ax.bar(X + 0.10, Graph_Time[:, 6], color='#00EEEE', width=0.10, label="ElGamal")
    ax.bar(X + 0.20, Graph_Time[:, 7], color='#D15FEE', width=0.10, label="ECC")
    ax.bar(X + 0.30, Graph_Time[:, 8], color='#FFAEB9', width=0.10, label="HECC")
    ax.bar(X + 0.40, Graph_Time[:, 4], color='k', width=0.10, label="ESSA-OK-HECC")
    plt.xticks(X + 0.20, ['500', '1000', '1500', '2000', '2500'])
    plt.ylabel('Decryption time')
    plt.xlabel('DataSize (KB)')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.13), ncol=3, fancybox=True, shadow=True)
    path = "./Results/decrypt_time_enc_mod.png"
    plt.savefig(path)
    plt.show()


def plot_Total_comp_time():
    Time = np.load('Total Consumption time.npy', allow_pickle=True)[0]
    Graph_Time = Time
    X = np.arange(5)

    plt.plot(X, Graph_Time[:, 0], color='#00FF00', linewidth=3, marker='*', markerfacecolor='red',
             markersize=17,
             label="EOO-OK-HECC")
    plt.plot(X, Graph_Time[:, 1], color='#FFFF00', linewidth=3, marker='*', markerfacecolor='green',
             markersize=17,
             label='RFO-OK-HECC')
    plt.plot(X, Graph_Time[:, 2], color='#4169E1', linewidth=3, marker='*', markerfacecolor='magenta',
             markersize=17,
             label="CBOA-OK-HECC")
    plt.plot(X, Graph_Time[:, 3], color='#FF69B4', linewidth=3, marker='*', markerfacecolor='blue',
             markersize=17,
             label="SSA-OK-HECC")
    plt.plot(X, Graph_Time[:, 4], color='k', linewidth=3, marker='*', markerfacecolor='black',
             markersize=17,
             label="ESSA-OK-HECC")
    plt.xticks(X + 0.20, ['500', '1000', '1500', '2000', '2500'])
    plt.ylabel('Total Computational time')
    plt.xlabel('DataSize (KB)')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
    path = "./Results/Total_Comput_time_enc.png"
    plt.savefig(path)
    plt.show()

    fig = plt.figure()
    ax = fig.add_axes([0.12, 0.12, 0.8, 0.8])
    X = np.arange(5)
    ax.bar(X + 0.00, Graph_Time[:, 5], color='#FF9912', width=0.10, label="RSA")
    ax.bar(X + 0.10, Graph_Time[:, 6], color='#00EEEE', width=0.10, label="ElGamal")
    ax.bar(X + 0.20, Graph_Time[:, 7], color='#D15FEE', width=0.10, label="ECC")
    ax.bar(X + 0.30, Graph_Time[:, 8], color='#FFAEB9', width=0.10, label="HECC")
    ax.bar(X + 0.40, Graph_Time[:, 4], color='k', width=0.10, label="ESSA-OK-HECC")
    plt.xticks(X + 0.20, ['500', '1000', '1500', '2000', '2500'])
    plt.ylabel('Total Computational time')
    plt.xlabel('DataSize (KB)')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.13), ncol=3, fancybox=True, shadow=True)
    path = "./Results/Total_Comput_time_enc_mod.png"
    plt.savefig(path)
    plt.show()


def plot_key_sencitivity():
    senc = np.load('Key_sensitivity.npy', allow_pickle=True)[0]
    sencitivity = senc
    X = np.arange(sencitivity.shape[0])
    plt.plot(X, sencitivity[:, 0], color='#00FF00', linewidth=3, marker='*', markerfacecolor='red',
             markersize=17,
             label="EOO-OK-HECC")
    plt.plot(X, sencitivity[:, 1], color='#FFFF00', linewidth=3, marker='*', markerfacecolor='green',
             markersize=17,
             label='RFO-OK-HECC')
    plt.plot(X, sencitivity[:, 2], color='#4169E1', linewidth=3, marker='*', markerfacecolor='magenta',
             markersize=17,
             label="CBOA-OK-HECC")
    plt.plot(X, sencitivity[:, 3], color='#FF69B4', linewidth=3, marker='*', markerfacecolor='blue',
             markersize=17,
             label="SSA-OK-HECC")
    plt.plot(X, sencitivity[:, 4], color='k', linewidth=3, marker='*', markerfacecolor='black',
             markersize=17,
             label="ESSA-OK-HECC")
    plt.xticks(X, ['1', '2', '3', '4', '5'])
    plt.xlabel('Cases')
    plt.ylabel('Correlation Coefficient')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
    path = "./Results/Key_sen_enc.png"
    plt.savefig(path)
    plt.show()

    fig = plt.figure()
    ax = fig.add_axes([0.12, 0.12, 0.8, 0.8])
    X = np.arange(5)
    ax.bar(X + 0.00, sencitivity[:, 5], color='#FF9912', width=0.10, label="RSA")
    ax.bar(X + 0.10, sencitivity[:, 6], color='#00EEEE', width=0.10, label="ElGamal")
    ax.bar(X + 0.20, sencitivity[:, 7], color='#D15FEE', width=0.10, label="ECC")
    ax.bar(X + 0.30, sencitivity[:, 8], color='#FFAEB9', width=0.10, label="HECC")
    ax.bar(X + 0.40, sencitivity[:, 4], color='k', width=0.10, label="ESSA-OK-HECC")
    plt.xticks(X + 0.20, ['1', '2', '3', '4', '5'])
    plt.xlabel('Cases')
    plt.ylabel('Correlation Coefficient')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.13), ncol=3, fancybox=True, shadow=True)
    path = "./Results/Key_sen_enc_mod.png"
    plt.savefig(path)
    plt.show()


def plot_CPA_KPA():
    for a in range(1):
        Eval = np.load('CPA_attack.npy', allow_pickle=True)[a]
        learnper = [10, 20, 30, 40, 50]

        X = np.arange(5)
        plt.plot(learnper, Eval[:, 0], color='#00FF00', linewidth=3, marker='*', markerfacecolor='red',
                 markersize=14,
                 label="EOO-OK-HECC")
        plt.plot(learnper, Eval[:, 1], color='#FFFF00', linewidth=3, marker='*', markerfacecolor='green',
                 markersize=14,
                 label="RFO-OK-HECC")
        plt.plot(learnper, Eval[:, 2], color='#4169E1', linewidth=3, marker='*', markerfacecolor='magenta',
                 markersize=14,
                 label="CBOA-OK-HECC")
        plt.plot(learnper, Eval[:, 3], color='#FF69B4', linewidth=3, marker='*', markerfacecolor='blue',
                 markersize=14,
                 label="SSA-OK-HECC")
        plt.plot(learnper, Eval[:, 4], color='k', linewidth=3, marker='*', markerfacecolor='k', markersize=14,
                 label="ESSA-OK-HECC")
        x = [10, 20, 30, 40, 50]
        labels = ['1', '2', '3', '4', '5']
        plt.xticks(x, labels)
        plt.xlabel('Case')
        plt.ylabel('Correlation Coefficient')
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                   ncol=3, fancybox=True, shadow=True)
        path = "./Results/CPA_Algorithm_%s.png" % (str(a + 1))
        plt.savefig(path)
        plt.show()

        fig = plt.figure()
        ax = fig.add_axes([0.12, 0.12, 0.8, 0.8])
        X = np.arange(5)
        ax.bar(X + 0.00, Eval[:, 5], color='#FF9912', width=0.10, label="RSA")
        ax.bar(X + 0.10, Eval[:, 6], color='#00EEEE', width=0.10, label="ElGamal")
        ax.bar(X + 0.20, Eval[:, 7], color='#D15FEE', width=0.10, label="ECC")
        ax.bar(X + 0.30, Eval[:, 8], color='#FFAEB9', width=0.10, label="HECC")
        ax.bar(X + 0.40, Eval[:, 4], color='k', width=0.10, label="ESSA-OK-HECC")
        plt.xticks(X + 0.20, ('1', '2', '3', '4', '5'))
        plt.xlabel('Case')
        plt.ylabel('Correlation Coefficient')
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.13),
                   ncol=3, fancybox=True, shadow=True)
        path = "./Results/CPA_Mod_%s.png" % (str(a + 1))
        plt.savefig(path)
        plt.show()

        Eval = np.load('KPA_attack.npy', allow_pickle=True)[a]
        learnper = [10, 20, 30, 40, 50]

        X = np.arange(5)
        plt.plot(learnper, Eval[:, 0], color='#aaff32', linewidth=3, marker='*', markerfacecolor='red',
                 markersize=14,
                 label="EOO-OK-HECC")
        plt.plot(learnper, Eval[:, 1], color='#ad03de', linewidth=3, marker='*', markerfacecolor='green',
                 markersize=14,
                 label="RFO-OK-HECC")
        plt.plot(learnper, Eval[:, 2], color='#017b92', linewidth=3, marker='*', markerfacecolor='magenta',
                 markersize=14,
                 label="CBOA-OK-HECC")
        plt.plot(learnper, Eval[:, 3], color='#8c564b', linewidth=3, marker='*', markerfacecolor='blue',
                 markersize=14,
                 label="SSA-OK-HECC")
        plt.plot(learnper, Eval[:, 4], color='k', linewidth=3, marker='*', markerfacecolor='k', markersize=14,
                 label="ESSA-OK-HECC")
        x = [10, 20, 30, 40, 50]
        labels = ['1', '2', '3', '4', '5']
        plt.xticks(x, labels)
        plt.xlabel('Case')
        plt.ylabel('Correlation Coefficient')
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                   ncol=3, fancybox=True, shadow=True)
        path = "./Results/KPA_Algorithm_%s.png" % (str(a + 1))
        plt.savefig(path)
        plt.show()

        fig = plt.figure()
        ax = fig.add_axes([0.12, 0.12, 0.8, 0.8])
        X = np.arange(5)
        ax.bar(X + 0.00, Eval[:, 5], color='#FF9912', width=0.10, label="RSA")
        ax.bar(X + 0.10, Eval[:, 6], color='#00EEEE', width=0.10, label="ElGamal")
        ax.bar(X + 0.20, Eval[:, 7], color='#D15FEE', width=0.10, label="ECC")
        ax.bar(X + 0.30, Eval[:, 8], color='#FFAEB9', width=0.10, label="HECC")
        ax.bar(X + 0.40, Eval[:, 4], color='k', width=0.10, label="ESSA-OK-HECC")
        plt.xticks(X + 0.20, ('1', '2', '3', '4', '5'))
        plt.xlabel('Case')
        plt.ylabel('Correlation Coefficient')
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.13),
                   ncol=3, fancybox=True, shadow=True)
        path = "./Results/KPA_mod_%s.png" % (str(a + 1))
        plt.savefig(path)
        plt.show()


def plot_Memory_size():
    Terms = ['Memory Size']
    Graph_Term = [0]
    Graph = np.load('Memory Size.npy', allow_pickle=True)[0]
    X = np.arange(5)
    plt.plot(X, Graph[:, 0], color='#00FF00', linewidth=3, marker='*', markerfacecolor='red',
             markersize=17,
             label="EOO-OK-HECC")
    plt.plot(X, Graph[:, 1], color='#FFFF00', linewidth=3, marker='*', markerfacecolor='green',
             markersize=17,
             label='RFO-OK-HECC')
    plt.plot(X, Graph[:, 2], color='#4169E1', linewidth=3, marker='*', markerfacecolor='magenta',
             markersize=17,
             label="CBOA-OK-HECC")
    plt.plot(X, Graph[:, 3], color='#FF69B4', linewidth=3, marker='*', markerfacecolor='blue',
             markersize=17,
             label="SSA-OK-HECC")
    plt.plot(X, Graph[:, 4], color='k', linewidth=3, marker='*', markerfacecolor='black',
             markersize=17,
             label="ESSA-OK-HECC")
    plt.xticks(X, ['500', '1000', '1500', '2000', '2500'])
    plt.xlabel('DataSize (KB)')
    plt.ylabel(Terms[Graph_Term[0]])
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True)
    path = "./Results/%s_line_enc.png" % (Terms[Graph_Term[0]])
    plt.savefig(path)
    plt.show()

    fig = plt.figure()
    ax = fig.add_axes([0.12, 0.12, 0.8, 0.8])
    X = np.arange(5)
    ax.bar(X + 0.00, Graph[:, 5], color='#FF9912', width=0.10, label="RSA")
    ax.bar(X + 0.10, Graph[:, 6], color='#00EEEE', width=0.10, label="ElGamal")
    ax.bar(X + 0.20, Graph[:, 7], color='#D15FEE', width=0.10, label="ECC")
    ax.bar(X + 0.30, Graph[:, 8], color='#FFAEB9', width=0.10, label="HECC")
    ax.bar(X + 0.40, Graph[:, 4], color='k', width=0.10, label="ESSA-OK-HECC")
    plt.xticks(X + 0.20, ['500', '1000', '1500', '2000', '2500'])
    plt.xlabel('DataSize (KB)')
    plt.ylabel(Terms[Graph_Term[0]])
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.13), ncol=3, fancybox=True, shadow=True)
    path = "./Results/%s_bar_enc.png" % (Terms[Graph_Term[0]])
    plt.savefig(path)
    plt.show()


def Plot_encryption():
    plot_CPA_KPA()
    plot_key_sencitivity()
    Plot_Encryp()
    Plot_Decryp()
    plot_Total_comp_time()
    plot_Memory_size()


if __name__ == '__main__':
    # plotConvResults()
    ROC_curve()
    # Plot_Batchsize()
    # Plot_Kfold()
    # Plot_encryption()
