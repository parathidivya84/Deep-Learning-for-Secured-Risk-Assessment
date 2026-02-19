import time

import numpy as np
from Crypto.Cipher import AES
import hashlib, secrets, binascii
from tinyec import registry
from Crypto.Random import get_random_bytes
import tracemalloc
curve = registry.get_curve('brainpoolP256r1')
import sys


def encrypt_AES_GCM(msg, secretKey):
    aesCipher = AES.new(secretKey, AES.MODE_GCM)
    ciphertext, authTag = aesCipher.encrypt_and_digest(msg)
    return (ciphertext, aesCipher.nonce, authTag)


def decrypt_AES_GCM(ciphertext, nonce, authTag, secretKey):
    aesCipher = AES.new(secretKey, AES.MODE_GCM, nonce)
    plaintext = aesCipher.decrypt_and_verify(ciphertext, authTag)
    return plaintext


def ecc_point_to_256_bit_key(point):
    sha = hashlib.sha256(int.to_bytes(point.x, 32, 'big'))
    sha.update(int.to_bytes(point.y, 32, 'big'))
    return sha.digest()


def encrypt_HECC(msg, pubKey):
    ciphertextPrivKey = secrets.randbelow(curve.field.n)
    sharedECCKey = ciphertextPrivKey * pubKey
    secretKey = ecc_point_to_256_bit_key(sharedECCKey)
    ciphertext, nonce, authTag = encrypt_AES_GCM(msg, secretKey)
    ciphertextPubKey = ciphertextPrivKey * curve.g
    return ciphertext, nonce, authTag, ciphertextPubKey


def decrypt_HECC(encryptedMsg, privKey):
    (ciphertext, nonce, authTag, ciphertextPubKey) = encryptedMsg
    sharedECCKey = privKey * ciphertextPubKey
    secretKey = ecc_point_to_256_bit_key(sharedECCKey)
    plaintext = decrypt_AES_GCM(ciphertext, nonce, authTag, secretKey)
    return plaintext


def get_memory_size(obj):
    return sys.getsizeof(obj)


def HECC(data, curve, NoOfBlocks):
    plaintext = str(data)
    key = get_random_bytes(32)  # 256-bit key
    tracemalloc.start()
    ct = time.time()
    ciphertext, iv, ciphertextPubKey, authTag = encrypt_HECC(plaintext, key)
    ENC_time = time.time() - ct
    decrypted_plaintext = decrypt_HECC(ciphertext, key)
    mem_size = get_memory_size(plaintext)
    DEC_Time = time.time() - ENC_time
    Compt_Time = ENC_time + DEC_Time
    return [ENC_time, DEC_Time, mem_size, Compt_Time]


