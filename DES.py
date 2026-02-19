from Crypto.Cipher import DES as des
from Crypto.Util.Padding import pad, unpad
import time
import tracemalloc
import sys


def encrypt_des(plaintext, key):
    cipher = des.new(key, des.MODE_ECB)
    padded_plaintext = pad(plaintext.encode(), des.block_size)
    ciphertext = cipher.encrypt(padded_plaintext)
    return ciphertext


def decrypt_des(ciphertext, key):
    cipher = des.new(key, des.MODE_ECB)
    decrypted_plaintext = cipher.decrypt(ciphertext)
    unpadded_plaintext = unpad(decrypted_plaintext, des.block_size)
    return unpadded_plaintext.decode()


def get_memory_size(obj):
    return sys.getsizeof(obj)


def DES(data):
    plaintext = str(data)
    key = b"01234567"  # 8-byte key
    tracemalloc.start()
    ct = time.time()
    ciphertext = encrypt_des(plaintext, key)
    ENC_time = time.time() - ct
    decrypted_plaintext = decrypt_des(ciphertext, key)
    mem_size = get_memory_size(plaintext)
    DEC_Time = time.time() - ENC_time
    Compt_Time = ENC_time + DEC_Time
    return [ENC_time, DEC_Time, mem_size, Compt_Time]
