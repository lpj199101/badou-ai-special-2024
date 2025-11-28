import hashlib
import time
import json
from typing import List, Dict, Any

'''
1.核心数据结构
 
区块链的核心数据结构是区块（Block），每个区块包含区块头和区块体两部分。
区块头包含前一个区块的哈希值、时间戳、随机数（Nonce）、默克尔根等关键信息；区块体包含该区块内的所有交易记录。

什么是哈希？
Hash，一般翻译为“散列”，也有直接音译为“哈希”的，这就是把任意长度的输入通过散列算法，变换成固定长度(128位)的输出，该输出就是散列值（哈希值）；
这种转换是一种压缩映射，也就是，散列值的空间通常远小于输入的空间，不同的输入可能会散列成相同的输出，所以不可能从散列值来唯一的确定输入值。
简单的说就是一种将任意长度的消息压缩到某一固定长度的消息摘要的函数。
所有散列函数都有如下一个基本特性**：根据同一散列函数计算出的散列值如果不同，那么输入值肯定也不同。但是，根据同一散列函数计算出的散列值如果相同，输入值不一定相同**。

链式结构通过哈希指针将各个区块按时间顺序连接起来，形成不可篡改的账本。每个区块的头包含前一个区块的哈希值，这种设计确保了区块链的不可篡改性：任何对历史区块的修改都会导致后续所有区块的哈希值失效。
哈希指针的技术实现基于密码学哈希函数，通常采用 SHA-256 算法。哈希函数具有以下特性：
        •输入的微小变化会导致输出的巨大变化（雪崩效应）
        •无法从哈希值反向推导出原始输入
        •计算速度快，适合大规模应用
在实际实现中，区块的哈希值计算包括区块头的所有字段，确保区块内容的完整性。例如，比特币的区块哈希计算包括：
        •版本号
        •前一个区块的哈希值
        •默克尔根
        •时间戳
        •难度目标
        •随机数
这种设计使得篡改区块链需要重新计算所有后续区块的哈希值，在计算上是不可行的。

区块结构图解 ：
+--------------------------- BLOCK ---------------------------+
|                                                             |
|  Index: 12345                                               |
|  Timestamp: 2025-11-27T14:30:00Z                            |
|  Prev_Block_Hash: 0000a1b2c3d4e5f6...                       |
|  Merkle_Root: f9e8d7c6b5a4...                               |
|  Nonce: 87654321                                            |
|                                                             |
|  +---------------- TRANSACTIONS -------------------------+  |
|  |                                                        |  |
|  |  Tx1: {sender: A, recipient: B, amount: 1.5, id: ...} |  |
|  |  Tx2: {sender: C, recipient: D, amount: 0.8, id: ...} |  |
|  |  ...                                                  |  |
|  +--------------------------------------------------------+  |
|                                                             |
|  Hash: 0000f9e8d7c6b5a4... (当前区块哈希)                    |
+-------------------------------------------------------------+
          |
          v
+--------------------------- BLOCK ---------------------------+
|  Prev_Block_Hash指向前一区块的Hash                          |
+-------------------------------------------------------------+


默克尔树图解 ：
    默克尔树（Merkle Tree）是区块链中用于高效验证数据完整性的数据结构。在比特币中，默克尔树用于组织和验证区块中的交易，
    每个叶子节点是交易的哈希值，父节点是其两个子节点的哈希值，最终形成一个根哈希（默克尔根）。
默克尔树的主要优势包括：
    •高效验证：只需 O (log n) 的时间复杂度即可验证交易是否存在于区块中
    •节省存储空间：节点只需存储默克尔根而非所有交易
    •快速同步：节点可以通过交换默克尔证明来验证交易的存在性

                    Merkle Root (H1234)
                           |
            +-------------+-------------+
            |                           |
        H12 (H(H1+H2))           H34 (H(H3+H4))
            |                           |
    +-------+-------+           +-------+-------+
    |               |           |               |
H1 (Tx1哈希)    H2 (Tx2哈希) H3 (Tx3哈希)    H4 (Tx4哈希)

验证过程：要验证 Tx2 是否存在，只需提供 H1、H34，计算 H12=H (H1+H2)，再计算 H1234=H (H12+H34)，与默克尔根对比即可。

'''


class Transaction:
    """交易类：表示区块链中的一笔交易"""
    def __init__(self, sender: str, recipient: str, amount: float, data: str = ""):
        self.sender = sender  # 发送方地址
        self.recipient = recipient  # 接收方地址
        self.amount = amount  # 交易金额
        self.timestamp = time.time()  # 交易时间戳
        self.data = data  # 附加数据
        self.transaction_id = self.calculate_tx_id()  # 交易ID

    def calculate_tx_id(self) -> str:
        """计算交易ID（哈希值）"""
        tx_string = f"{self.sender}{self.recipient}{self.amount}{self.timestamp}{self.data}"
        return hashlib.sha256(tx_string.encode()).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，便于序列化"""
        return {
            "sender": self.sender,
            "recipient": self.recipient,
            "amount": self.amount,
            "timestamp": self.timestamp,
            "data": self.data,
            "transaction_id": self.transaction_id
        }


class Block:
    """区块类：区块链的基本单元"""
    def __init__(self, index: int, transactions: List[Transaction], prev_block_hash: str):
        self.index = index  # 区块高度
        self.timestamp = time.time()  # 区块创建时间戳
        self.transactions = transactions  # 交易列表
        self.prev_block_hash = prev_block_hash  # 前一区块哈希
        self.nonce = 0  # 随机数（用于PoW）
        self.merkle_root = self.calculate_merkle_root()  # 默克尔根
        self.hash = self.calculate_hash()  # 当前区块哈希

    def calculate_merkle_root(self) -> str:
        """计算交易默克尔根"""
        if not self.transactions:
            return hashlib.sha256(b"").hexdigest()

        # 获取所有交易ID
        tx_ids = [tx.transaction_id for tx in self.transactions]

        # 构建默克尔树
        while len(tx_ids) > 1:
            if len(tx_ids) % 2 != 0:
                tx_ids.append(tx_ids[-1])  # 奇数个节点时复制最后一个

            new_tx_ids = []
            for i in range(0, len(tx_ids), 2):
                combined = tx_ids[i] + tx_ids[i + 1]
                new_hash = hashlib.sha256(combined.encode()).hexdigest()
                new_tx_ids.append(new_hash)

            tx_ids = new_tx_ids

        return tx_ids[0]

    def calculate_hash(self) -> str:
        """计算区块哈希值"""
        block_string = json.dumps({
            "index": self.index,
            "timestamp": self.timestamp,
            "merkle_root": self.merkle_root,
            "prev_block_hash": self.prev_block_hash,
            "nonce": self.nonce
        }, sort_keys=True).encode()

        return hashlib.sha256(block_string).hexdigest()

    def mine_block(self, difficulty: int) -> None:
        """工作量证明挖矿"""
        target = "0" * difficulty
        while self.hash[:difficulty] != target:
            self.nonce += 1
            self.hash = self.calculate_hash()

        print(f"区块挖矿成功！Nonce: {self.nonce}, Hash: {self.hash}")


class Blockchain:
    """区块链主类"""
    def __init__(self):
        self.chain: List[Block] = []
        self.pending_transactions: List[Transaction] = []
        self.difficulty = 4  # 挖矿难度
        self.create_genesis_block()  # 创建创世区块

    def create_genesis_block(self) -> None:
        """创建创世区块（第一个区块）"""
        genesis_tx = Transaction("Genesis", "First User", 100, "Genesis Transaction")
        genesis_block = Block(0, [genesis_tx], "0")
        genesis_block.mine_block(self.difficulty)
        self.chain.append(genesis_block)

    @property
    def last_block(self) -> Block:
        """获取最后一个区块"""
        return self.chain[-1]

    def add_transaction(self, transaction: Transaction) -> None:
        """添加交易到待处理队列"""
        self.pending_transactions.append(transaction)

    def mine_pending_transactions(self, miner_address: str) -> None:
        """挖矿并打包待处理交易"""
        # 添加挖矿奖励交易
        reward_tx = Transaction("Network", miner_address, 12.5, "Mining Reward")
        self.pending_transactions.append(reward_tx)

        # 创建新区块
        new_block = Block(
            index=len(self.chain),
            transactions=self.pending_transactions,
            prev_block_hash=self.last_block.hash
        )

        # 挖矿
        new_block.mine_block(self.difficulty)

        # 添加到链
        self.chain.append(new_block)

        # 清空待处理交易
        self.pending_transactions = []

    def is_chain_valid(self) -> bool:
        """验证区块链完整性"""
        for i in range(1, len(self.chain)):
            current_block = self.chain[i]
            previous_block = self.chain[i - 1]

            # 验证当前区块哈希
            if current_block.hash != current_block.calculate_hash():
                return False

            # 验证前一区块哈希引用
            if current_block.prev_block_hash != previous_block.hash:
                return False

            # 验证默克尔根
            if current_block.merkle_root != current_block.calculate_merkle_root():
                return False

        return True