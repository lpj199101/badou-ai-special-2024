import lz4.frame
import msgpack
import os


# 区块链存储优化
class BlockchainStorage:
    """区块链存储优化"""

    def __init__(self, data_dir: str = "blockchain_data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

    def save_block_compressed(self, block: Dict[str, Any]) -> None:
        """压缩存储区块"""
        # 使用msgpack序列化
        serialized = msgpack.packb(block)

        # 使用LZ4压缩
        compressed = lz4.frame.compress(serialized)

        # 保存到文件
        block_hash = block['hash'][:16]  # 使用哈希前缀作为文件名
        filepath = os.path.join(self.data_dir, f"{block_hash}.blk")

        with open(filepath, 'wb') as f:
            f.write(compressed)

    def load_block_compressed(self, block_hash_prefix: str) -> Dict[str, Any]:
        """加载压缩的区块"""
        filepath = os.path.join(self.data_dir, f"{block_hash_prefix}.blk")

        with open(filepath, 'rb') as f:
            compressed = f.read()

        # 解压缩
        serialized = lz4.frame.decompress(compressed)

        # 反序列化
        block = msgpack.unpackb(serialized)

        return block


# 性能测试
def test_storage_performance():
    import time
    import json

    # 创建测试区块数据
    test_block = {
        "index": 1000,
        "hash": "0000" + "a" * 60,
        "prev_block_hash": "0000" + "b" * 60,
        "timestamp": time.time(),
        "nonce": 123456789,
        "merkle_root": "c" * 64,
        "transactions": [
            {"id": f"tx{i}", "amount": i * 0.1} for i in range(1000)
        ]
    }

    # 测试标准JSON存储
    start = time.time()
    json_data = json.dumps(test_block).encode()
    json_time = time.time() - start
    json_size = len(json_data)

    # 测试压缩存储
    storage = BlockchainStorage()
    start = time.time()
    storage.save_block_compressed(test_block)
    compressed_time = time.time() - start

    # 获取压缩文件大小
    compressed_size = os.path.getsize(os.path.join(
        storage.data_dir,
        f"{test_block['hash'][:16]}.blk"
    ))

    print(f"JSON存储: {json_size}字节, {json_time:.4f}秒")
    print(f"压缩存储: {compressed_size}字节, {compressed_time:.4f}秒")
    print(f"压缩率: {compressed_size / json_size * 100:.1f}%")


test_storage_performance()