from Crypto.Cipher import AES as aes
from Crypto.Util.Padding import pad, unpad
from Crypto.Random import get_random_bytes
import tracemalloc
import time
import sys


def encrypt_aes(plaintext, key):
    cipher = aes.new(key, aes.MODE_CBC)
    ciphertext = cipher.encrypt(pad(plaintext.encode(), aes.block_size))
    return ciphertext, cipher.iv


def decrypt_aes(ciphertext, key, iv):
    cipher = aes.new(key, aes.MODE_CBC, iv)
    decrypted_plaintext = unpad(cipher.decrypt(ciphertext), aes.block_size)
    return decrypted_plaintext.decode()


def get_memory_size(obj):
    return sys.getsizeof(obj)


def AES(data):
    plaintext = str(data)
    key = get_random_bytes(32)  # 256-bit key
    tracemalloc.start()
    ct = time.time()
    ciphertext, iv = encrypt_aes(plaintext, key)
    ENC_time = time.time() - ct
    decrypted_plaintext = decrypt_aes(ciphertext, key, iv)
    mem_size = get_memory_size(plaintext)
    DEC_Time = time.time() - ENC_time
    Compt_Time = ENC_time + DEC_Time
    return [ENC_time, DEC_Time, mem_size, Compt_Time]
