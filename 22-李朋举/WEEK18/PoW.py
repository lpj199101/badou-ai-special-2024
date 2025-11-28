import hashlib
import time
import matplotlib.pyplot as plt
import numpy as np

'''
3 共识机制：去中心化决策算法

3.1 工作量证明（PoW）机制详解
工作量证明（PoW）是比特币采用的共识机制，通过 "挖矿" 来竞争区块生成权。矿工需要通过大量计算找到一个随机数（Nonce），使得区块头的哈希值满足特定的难度要求（通常是哈希值以若干个零开头）。
PoW 机制的核心要素包括：
•难度调整：比特币每 2016 个区块（约 14 天）自动调整一次难度，确保平均出块时间为 10 分钟
•挖矿奖励：成功挖出区块的矿工获得区块奖励（目前为 6.25 BTC）和交易手续费
•算力竞争：矿工通过投入算力来提高找到有效 Nonce 的概率
难度调整算法的实现如下：

def calculate_new_difficulty(previous_blocks, target_time_per_block=600):
    """计算新的难度值"""
    # 前2016个区块的总时间
    total_time = sum(block.timestamp - previous_blocks[i-1].timestamp 
                    for i, block in enumerate(previous_blocks[1:], 1))
    
    # 预期总时间
    expected_time = len(previous_blocks) * target_time_per_block
    
    # 调整难度（保持在1-20倍之间）
    new_difficulty = previous_blocks[-1].difficulty * (total_time / expected_time)
    return max(1, min(new_difficulty, 20 * previous_blocks[-1].difficulty))
截至 2025 年 9 月，比特币挖矿难度已达到 134.7 万亿，全网算力超过 600 EH/s(61)。这表明网络的安全性和去中心化程度不断提高。
PoW 机制的优缺点分析：
•优点：安全性高、去中心化程度高、历史证明可靠
•缺点：能耗高、效率低、存在算力集中化风险

3.2 权益证明（PoS）及其他共识算法
权益证明（PoS）是一种替代 PoW 的共识机制，通过 "币龄" 来选择区块生产者，而非算力投入。持有代币越多、时间越长的用户，获得记账权的概率越大。
PoS 机制的主要特点：
•能源效率高：相比 PoW 减少 99% 以上的能源消耗
•安全性：通过经济激励确保网络安全
•确定性：交易确认时间更短，通常在秒级
以太坊在 2022 年完成了从 PoW 到 PoS 的转换（The Merge），转换后的主要变化包括：
•验证者质押：至少需要 32 ETH 才能成为验证者
•出块奖励：根据质押金额和网络参与度分配
•安全性：通过 BLS 签名实现高效的多签验证
除了 PoW 和 PoS，还有其他共识机制：
•委托权益证明（DPoS）：如 EOS、TRON，通过选举产生代表节点
•实用拜占庭容错（PBFT）：如 Hyperledger Fabric，适用于联盟链
•权威证明（PoA）：如币安链，由预先选定的节点负责出块
各种共识机制的性能对比：

共识机制	安全性	去中心化程度	 交易速度	   能源消耗	  主要应用
PoW	    高	    高	         低（7 TPS） 	  极高	   比特币
PoS	    高	    中高	     高（10k+ TPS）	  低	   以太坊 2.0
DPoS	中高	中	         极高（100k+ TPS） 低	   EOS、TRON
PBFT	高	    低	         高（1000+ TPS）	  低	   联盟链




 PoW 难度调整图解：
    区块高度: 2016        区块高度: 4032        区块高度: 6048
        |                     |                     |
        v                     v                     v
    +----------+         +----------+         +----------+
    | 难度: 16 |         | 难度: 17 |         | 难度: 16 |
    | 出块: 10分钟 |      | 出块: 11分钟 |      | 出块: 9分钟 |
    +----------+         +----------+         +----------+
        |                     |                     |
        v                     v                     v
    每2016个区块调整一次难度，目标保持10分钟出块
 
 
 

'''


# 工作量证明PoW 算法完整实现
class ProofOfWork:
    """工作量证明算法实现"""

    def __init__(self, difficulty: int = 4):
        self.difficulty = difficulty
        self.target = "0" * difficulty

    def mine(self, data: str) -> tuple[int, str, float]:
        """执行挖矿"""
        nonce = 0
        start_time = time.time()

        while True:
            # 构建待哈希数据
            input_data = f"{data}{nonce}"
            # 计算哈希
            hash_result = hashlib.sha256(input_data.encode()).hexdigest()

            # 检查是否满足难度要求
            if hash_result[:self.difficulty] == self.target:
                end_time = time.time()
                elapsed_time = end_time - start_time
                return nonce, hash_result, elapsed_time

            nonce += 1
            # 每10000次迭代打印进度
            if nonce % 10000 == 0:
                print(f"尝试Nonce: {nonce}, 当前哈希: {hash_result}")


# 测试不同难度下的挖矿时间
def test_pow_difficulty():
    difficulties = range(1, 6)
    times = []

    for difficulty in difficulties:
        pow = ProofOfWork(difficulty)
        nonce, hash_result, elapsed_time = pow.mine("test block data")
        times.append(elapsed_time)
        print(f"难度: {difficulty}, Nonce: {nonce}, 哈希: {hash_result}, 耗时: {elapsed_time:.2f}秒")

    # 绘制难度-时间关系图
    plt.figure(figsize=(10, 6))
    plt.plot(difficulties, times, 'b-o')
    plt.xlabel('难度（前导零数量）')
    plt.ylabel('挖矿时间（秒）')
    plt.title('PoW难度与挖矿时间关系')
    plt.grid(True)
    plt.show()


# 运行测试
test_pow_difficulty()


# ---------------- pow 安全性分析 ----------------------------

def analyze_pow_security():
    """分析PoW的安全性"""
    # 假设全网算力：10^20哈希/秒（比特币实际算力）
    network_hashrate = 10 ** 20
    # 难度：前导零数量
    difficulty = 18
    # 目标哈希值范围：16^64 / 16^difficulty
    total_possible_hashes = 16 ** 64
    target_hashes = 16 ** (64 - difficulty)

    # 计算找到有效哈希的概率
    success_probability = target_hashes / total_possible_hashes
    print(f"找到有效哈希的概率: {success_probability:.2e}")

    # 计算平均需要的哈希次数
    avg_hashes_needed = 1 / success_probability
    print(f"平均需要哈希次数: {avg_hashes_needed:.2e}")

    # 计算平均挖矿时间（秒）
    avg_time_seconds = avg_hashes_needed / network_hashrate
    print(f"平均挖矿时间: {avg_time_seconds / 60:.2f}分钟")

    # 51%攻击难度分析
    attacker_hashrate = 0.51 * network_hashrate
    attack_time = avg_hashes_needed / attacker_hashrate
    print(f"51%攻击需要的时间: {attack_time / 3600:.2f}小时")


analyze_pow_security()
