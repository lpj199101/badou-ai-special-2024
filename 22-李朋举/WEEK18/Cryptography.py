import ecdsa
import hashlib
import base58

'''
2.密码学基础

2.1 哈希函数与数字指纹技术
区块链技术中使用的哈希函数主要包括 SHA-256、RIPEMD160 等密码学哈希算法。SHA-256 是最常用的哈希函数，具有以下特性：
•输入任意长度的数据，输出固定长度（256 位）的哈希值
•计算效率高，适合大规模应用
•具有强抗碰撞性，难以找到两个不同的输入产生相同的输出
在比特币中，地址生成过程涉及双重哈希：首先使用 SHA-256 计算公钥的哈希，然后使用 RIPEMD160 计算 SHA-256 结果的哈希。这种双重哈希设计提高了地址的安全性和唯一性。
哈希函数在区块链中的应用包括：
•区块哈希计算：确保区块内容的完整性
•交易哈希：唯一标识每笔交易
•地址生成：从公钥生成比特币地址
•默克尔树：高效验证交易集合的完整性

在实际代码实现中，哈希函数的使用非常普遍。例如，比特币的交易哈希计算：
def calculate_transaction_hash(transaction):
    """计算交易的双重SHA-256哈希"""
    tx_data = transaction.serialize()  # 将交易序列化为字节流
    hash1 = hashlib.sha256(tx_data).digest()
    hash2 = hashlib.sha256(hash1).digest()
    return hash2[::-1].hex()  # 反转并转换为十六进制字符串


2.2 非对称加密与数字签名系统
非对称加密是区块链安全的核心技术，使用公钥和私钥对进行加密和解密。在区块链中，私钥用于对交易进行签名，公钥用于验证签名的有效性。这种机制确保了只有私钥持有者能够授权交易，同时其他人可以验证交易的合法性。
椭圆曲线密码学（ECC）是区块链中广泛使用的非对称加密算法，特别是 secp256k1 曲线。secp256k1 是比特币、以太坊等主流区块链平台使用的标准曲线，具有以下特点：
•安全性高：256 位密钥提供与 RSA 3072 位密钥相当的安全性
•计算效率高：相比其他椭圆曲线算法，secp256k1 的计算速度更快
•标准化程度高：被广泛应用于密码学库和硬件设备
数字签名的生成和验证过程如下：

# 生成密钥对
private_key = ecdsa.SigningKey.generate(curve=ecdsa.SECP256k1)
public_key = private_key.get_verifying_key()
# 对交易进行签名
transaction_data = b"Transaction data to sign"
signature = private_key.sign(transaction_data)
# 验证签名
try:
    public_key.verify(signature, transaction_data)
    print("Signature is valid")
except ecdsa.BadSignatureError:
    print("Signature is invalid")
在实际应用中，签名过程还需要考虑随机数的生成、哈希函数的选择等因素，以确保签名的安全性。例如，比特币使用 Schnorr 签名算法（从 Taproot 升级开始支持），相比传统的 ECDSA 签名具有更高的安全性和效率。


2.3 椭圆曲线密码学在区块链中的应用
椭圆曲线密码学（ECC）在区块链中发挥着关键作用，主要应用包括：
•密钥对生成：每个用户拥有一个私钥和对应的公钥
•数字签名：用于授权和验证交易
•密钥交换：用于安全通信和密钥协商
secp256k1 曲线是比特币系统使用的标准椭圆曲线，其参数定义如下：
•曲线方程：y² = x³ + 7 (mod p)
•质数 p = 2²⁵⁶ - 2³² - 977
•基点 G 的坐标经过特殊选择，确保安全性
在 Python 中，可以使用ecdsa库实现 secp256k1 曲线的相关操作：

import ecdsa
# 生成secp256k1密钥对
curve = ecdsa.SECP256k1
private_key = ecdsa.SigningKey.generate(curve=curve)
public_key = private_key.get_verifying_key()
# 打印密钥信息
print(f"Private key: {private_key.to_string().hex()}")
print(f"Public key: {public_key.to_string('compressed').hex()}")
# 签名示例
message = b"Hello, Blockchain!"
signature = private_key.sign(message)
print(f"Signature: {signature.hex()}")
# 验证签名
try:
    public_key.verify(signature, message)
    print("Signature verified successfully")
except ecdsa.BadSignatureError:
    print("Signature verification failed")
椭圆曲线密码学的优势在于相同安全级别下密钥长度更短，计算效率更高。这对于资源受限的设备（如移动钱包）特别重要。同时，椭圆曲线的数学特性使得基于离散对数问题的密码学难题具有良好的安全性。



密钥生成图解:

    私钥 (256位随机数)
        |
        v (ECDSA椭圆曲线算法)
    公钥 (512位)
        |
        v (SHA256 + RIPEMD160)
    公钥哈希 (160位)
        |
        v (Base58编码)
    比特币地址 (如: 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa)

数字签名原理图解:
    交易数据                          验证方
        |                                |
        v (哈希)                         |
    交易哈希                           |
        |                                |
        v (私钥签名)                     |
    数字签名                          /|\
        |______________________________/ |
                                         |
                                         v (公钥验证)
                                       验证结果
                                         (是/否)
'''

# 椭圆曲线加密（ECDSA）完整实现
class BitcoinWallet:
    """比特币钱包实现（基于secp256k1曲线）"""

    def __init__(self):
        # 生成私钥（使用secp256k1曲线）
        self.private_key = ecdsa.SigningKey.generate(curve=ecdsa.SECP256k1)
        self.public_key = self.private_key.get_verifying_key()

    def get_private_key_hex(self) -> str:
        """获取十六进制私钥"""
        return self.private_key.to_string().hex()

    def get_public_key_hex(self) -> str:
        """获取十六进制公钥"""
        return self.public_key.to_string().hex()

    def get_bitcoin_address(self) -> str:
        """生成比特币地址"""
        # 1. 公钥哈希：公钥 -> SHA256 -> RIPEMD160
        public_key_bytes = self.public_key.to_string()
        sha256_hash = hashlib.sha256(public_key_bytes).digest()
        ripemd160_hash = hashlib.new('ripemd160', sha256_hash).digest()

        # 2. 添加版本字节（0x00表示比特币主网）
        versioned_hash = b'\x00' + ripemd160_hash

        # 3. 计算校验和：两次SHA256取前4字节
        checksum = hashlib.sha256(hashlib.sha256(versioned_hash).digest()).digest()[:4]

        # 4. 拼接并Base58编码
        binary_address = versioned_hash + checksum
        bitcoin_address = base58.b58encode(binary_address).decode()

        return bitcoin_address

    def sign_transaction(self, transaction_data: str) -> str:
        """签名交易"""
        tx_hash = hashlib.sha256(transaction_data.encode()).digest()
        signature = self.private_key.sign(tx_hash)
        return signature.hex()

    @staticmethod
    def verify_signature(public_key_hex: str, transaction_data: str, signature_hex: str) -> bool:
        """验证签名"""
        try:
            public_key = ecdsa.VerifyingKey.from_string(
                bytes.fromhex(public_key_hex),
                curve=ecdsa.SECP256k1
            )
            tx_hash = hashlib.sha256(transaction_data.encode()).digest()
            signature = bytes.fromhex(signature_hex)
            return public_key.verify(signature, tx_hash)
        except:
            return False


# 使用示例
wallet = BitcoinWallet()
print(f"私钥: {wallet.get_private_key_hex()}")
print(f"公钥: {wallet.get_public_key_hex()}")
print(f"比特币地址: {wallet.get_bitcoin_address()}")

# 签名验证示例
tx_data = "Send 1 BTC to address 1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa"
signature = wallet.sign_transaction(tx_data)
print(f"签名: {signature}")

is_valid = BitcoinWallet.verify_signature(
    wallet.get_public_key_hex(),
    tx_data,
    signature
)
print(f"签名验证结果: {is_valid}")



