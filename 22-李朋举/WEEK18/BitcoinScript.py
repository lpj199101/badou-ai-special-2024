

'''
比特币脚本执行图解 :
    P2PKH交易验证流程:

    解锁脚本: [签名, 公钥]
    锁定脚本: [OP_DUP, OP_HASH160, 公钥哈希, OP_EQUALVERIFY, OP_CHECKSIG]

    执行步骤:
    1. 压入签名 → 栈: [签名]
    2. 压入公钥 → 栈: [签名, 公钥]
    3. OP_DUP → 栈: [签名, 公钥, 公钥]
    4. OP_HASH160 → 栈: [签名, 公钥, 公钥哈希]
    5. 压入目标公钥哈希 → 栈: [签名, 公钥, 公钥哈希, 目标哈希]
    6. OP_EQUALVERIFY → 比较两个哈希，相等则继续
    7. OP_CHECKSIG → 使用公钥验证签名
    8. 栈顶为True → 交易有效

'''
import hashlib


class BitcoinScript:
    """比特币脚本解释器"""

    def __init__(self):
        self.stack = []
        self.alt_stack = []

    def reset(self):
        """重置解释器状态"""
        self.stack = []
        self.alt_stack = []

    def execute(self, script: list[str], pubkey: str, signature: str) -> bool:
        """执行脚本"""
        self.reset()

        for opcode in script:
            if opcode == "OP_DUP":
                if self.stack:
                    self.stack.append(self.stack[-1])

            elif opcode == "OP_HASH160":
                if self.stack:
                    data = self.stack.pop()
                    # SHA256 + RIPEMD160
                    sha256_hash = hashlib.sha256(data.encode()).digest()
                    ripemd160_hash = hashlib.new('ripemd160', sha256_hash).hexdigest()
                    self.stack.append(ripemd160_hash)

            elif opcode == "OP_EQUALVERIFY":
                if len(self.stack) < 2:
                    return False
                a = self.stack.pop()
                b = self.stack.pop()
                if a != b:
                    return False

            elif opcode == "OP_CHECKSIG":
                if len(self.stack) < 2:
                    return False
                pubkey = self.stack.pop()
                sig = self.stack.pop()

                # 验证签名
                # 实际实现需要ECDSA验证
                # 这里简化处理
                if pubkey == pubkey and sig == signature:
                    self.stack.append(True)
                else:
                    self.stack.append(False)

            else:
                # 压入数据
                self.stack.append(opcode)

        # 最终栈顶必须为True
        return self.stack and self.stack[-1] is True


# 标准P2PKH脚本示例
def test_p2pkh_script():
    # 公钥哈希（地址对应的哈希）
    pubkey_hash = "a94a8fe5ccb19ba61c4c0873d391e987982fbbd3"
    # 公钥和签名
    pubkey = "04678afdb0fe5548271967f1a67130b7105cd6a828e03909a67962e0ea1f61deb649f6bc3f4cef38c4f35504e51ec112de5c384df7ba0b8d578a4c702b6bf11d5f "
    signature = "3045022100..."

    # 锁定脚本（ScriptPubKey）
    locking_script = [
        "OP_DUP",
        "OP_HASH160",
        pubkey_hash,
        "OP_EQUALVERIFY",
        "OP_CHECKSIG"
    ]

    # 解锁脚本（ScriptSig）
    unlocking_script = [signature, pubkey]

    # 完整脚本
    full_script = unlocking_script + locking_script

    # 执行脚本
    script_interpreter = BitcoinScript()
    result = script_interpreter.execute(full_script, pubkey, signature)

    print(f"脚本执行结果: {result}")
    print(f"最终栈状态: {script_interpreter.stack}")


test_p2pkh_script()