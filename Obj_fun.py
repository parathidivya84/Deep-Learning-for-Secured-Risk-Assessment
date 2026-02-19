import sys
import time
import numpy as np
from Global_vars import Global_vars
from HECC import encrypt_HECC, decrypt_HECC


def objfun(Soln):
    curve = Global_vars.Curves
    byt = Global_vars.Bytes
    Fitn = np.zeros(Soln.shape[0])
    dimension = len(Soln.shape)
    if dimension == 2:
        for i in range(Soln.shape[0]):
            sol = np.round(Soln[i, :]).astype(np.int16)
            privkey = sol.astype(np.str)
            privkey = int(''.join(privkey))
            pubKey = privkey * curve.g
            policy = 'encrypt'
            Size = np.zeros(Global_vars.Plain_Text.shape[0])
            Time = np.zeros(Global_vars.Plain_Text.shape[0])
            for j in range(Global_vars.Plain_Text.shape[0]):
                for k in range(byt):
                    ct = time.time()
                    plain = Global_vars.Plain_Text[j, k]
                    plain_text = bytes(plain, 'utf-8')
                    encryptedMsg = encrypt_HECC(plain_text, pubKey)
                    decryptedMsg = decrypt_HECC(encryptedMsg, privkey)
                    Size[j] = Size[j] + sys.getsizeof(plain_text) + sys.getsizeof(decryptedMsg) + sys.getsizeof(
                        encryptedMsg)
                    Time[j] = Time[j] + (time.time() - ct)
            Fitn[i] = np.mean(Size) + np.mean(Time)
        return Fitn
    else:
        sol = np.round(Soln).astype(np.int16)
        privkey = sol.astype(np.str)
        privkey = int(''.join(privkey))
        pubKey = privkey * curve.g
        Size = np.zeros(Global_vars.Plain_Text.shape[0])
        Time = np.zeros(Global_vars.Plain_Text.shape[0])
        for j in range(Global_vars.Plain_Text.shape[0]):
            for k in range(byt):
                ct = time.time()
                plain = Global_vars.Plain_Text[j, k]
                plain_text = bytes(plain, 'utf-8')
                policy = 'encrypt'
                encryptedMsg = encrypt_HECC(plain_text, pubKey)
                decryptedMsg = decrypt_HECC(encryptedMsg, privkey)
                Size[j] = Size[j] + sys.getsizeof(plain_text) + sys.getsizeof(decryptedMsg) + sys.getsizeof(
                    encryptedMsg)
                Time[j] = Time[j] + (time.time() - ct)
        Fit = np.mean(Size) + np.mean(Time)
        return Fit
