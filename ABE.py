from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from Crypto.Util.Padding import pad, unpad
import time
import sys


def encrypt_ABE(data, key):
    # Convert int to bytes and then encrypt
    message_bytes = data.to_bytes(8, byteorder='big')  # Assuming 8 bytes for an int
    cipher = AES.new(key, AES.MODE_ECB)
    ciphertext = cipher.encrypt(pad(message_bytes, AES.block_size))
    return ciphertext


def decrypt_ABE(ciphertext, key):
    cipher = AES.new(key, AES.MODE_ECB)
    decrypted_bytes = unpad(cipher.decrypt(ciphertext), AES.block_size)
    # Convert decrypted bytes back to int
    decrypted_data = int.from_bytes(decrypted_bytes, byteorder='big')
    return decrypted_data


def get_memory_size(obj):
    return sys.getsizeof(obj)


def ABE(data):
    Plain = int(data[0, 0])
    # Generate a symmetric key
    key = get_random_bytes(16)  # 128-bit key for AES
    ct = time.time()
    encrypted_data = encrypt_ABE(Plain, key)
    ENC_time = time.time() - ct
    decrypted_data = decrypt_ABE(encrypted_data, key)
    DEC_Time = time.time() - ENC_time
    mem_size = get_memory_size(data)

    Compt_Time = ENC_time + DEC_Time
    return [ENC_time, DEC_Time, mem_size, Compt_Time]
