import socket
import threading
import json
import time
from typing import List, Dict, Any


'''
4 网络协议：P2P 通信与分布式架构
4.1 点对点网络架构设计
区块链网络采用点对点（P2P）架构，没有中心化的服务器，所有节点地位平等。这种设计确保了网络的去中心化和抗审查性。P2P 网络的核心组件包括：
节点类型：
    •全节点：存储完整区块链数据，参与区块验证和传播
    •轻节点：只存储区块头信息，依赖全节点获取交易数据
    •矿工节点：参与挖矿，竞争区块生成权
    •种子节点：帮助新节点发现网络中的其他节点
节点发现机制：
    •硬编码种子节点：新节点启动时连接到预设的种子节点
    •地址交换：节点通过交换已知节点列表来扩展网络连接
    •随机漫步：节点随机选择邻居节点进行连接

4.2 数据传播与区块同步机制
区块链网络中的数据传播采用洪泛（Flooding）机制，新产生的区块或交易通过 Gossip 协议在网络中传播。传播过程包括：
1.新区块产生后，矿工向其直接连接的节点广播
2.接收到新区块的节点验证其有效性
3.如果有效，节点将区块转发给其他邻居节点
4.重复此过程，直到全网大部分节点收到新区块
为了提高传播效率，现代区块链网络采用了多种优化策略：
    •智能传播：优先向具有高带宽和低延迟的节点传播
    •批量传输：将多个区块打包传输，减少网络开销
    •确认机制：接收方返回确认信息，确保数据可靠传输
区块同步机制确保所有节点保持一致的账本状态。当新节点加入网络时，需要同步历史区块数据：
    •快速同步：只下载区块头和交易哈希，然后通过默克尔证明验证
    •完整同步：下载所有区块数据，重新验证每个交易
    •按需同步：根据请求只下载特定区间的区块
在比特币中，区块同步使用 GetBlocks 和 GetData 消息：

GetBlocks: 请求特定高度范围内的区块头
GetData:   请求特定区块或交易的数据

4.3 分布式系统的容错与一致性
分布式系统面临的主要挑战是在部分节点失效或恶意行为的情况下保持系统一致性。区块链通过多种技术来解决这些问题：
拜占庭容错（BFT）：
    •定义：系统能够容忍不超过 1/3 的恶意节点
    •实现：通过多轮投票和多数决来达成共识
    •应用：PBFT、PoW、PoS 等都具有一定的容错能力
一致性算法：
    •最长链规则：比特币采用 "最长链即正确链" 的规则
    •最终性：某些 PoS 系统提供即时最终性（如 Casper）
    •分叉处理：当出现分叉时，节点自动切换到最长链
容错机制的实现：
    •心跳检测：节点定期发送心跳包，检测邻居节点的存活状态
    •备份机制：重要数据在多个节点上进行备份
    •恢复策略：当节点失效时，能够从其他节点恢复状态
在实际系统中，还需要考虑网络分区（Network Partition）的情况。当网络被分成多个部分时，不同分区可能产生不同的链。系统需要在网络恢复后进行重新同步，通常采用最长链规则来解决分歧。
一些先进的区块链系统采用了更复杂的容错机制。例如，Tendermint 采用 Tendermint Core 实现 BFT 共识，能够在 2/3 节点正常工作的情况下保证系统的安全性和活性。



P2P 网络拓扑图解 :
                        +-------------+
                        | 种子节点     |
                        +-------------+
                               |
                    +----------+----------+
                    |          |          |
                +-------+  +-------+  +-------+
                |节点A  |  |节点B  |  |节点C  |
                +-------+  +-------+  +-------+
                    |          |          |
                    |      +---+---+      |
                    +------>节点D<------+
                           +-------+

区块链同步流程图解 :
                        新节点加入网络
                            |
                            v
                        连接到种子节点
                            |
                            v
                        请求区块头列表
                            |
                            v
                        验证区块头（哈希链）
                            |
                            v
                        下载缺失区块
                            |
                            v
                        验证区块内容（默克尔根、PoW）
                            |
                            v
                        完成同步，成为全节点


'''

class P2PNode:
    """P2P网络节点实现"""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.peers: List[tuple[str, int]] = []
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.running = False

    def start(self) -> None:
        """启动节点"""
        self.running = True
        self.socket.bind((self.host, self.port))
        self.socket.listen(5)

        # 启动监听线程
        listen_thread = threading.Thread(target=self.listen_for_connections)
        listen_thread.daemon = True
        listen_thread.start()

        print(f"节点已启动: {self.host}:{self.port}")

    def listen_for_connections(self) -> None:
        """监听新连接"""
        while self.running:
            try:
                client_socket, address = self.socket.accept()
                print(f"新连接: {address}")

                # 处理客户端连接
                client_thread = threading.Thread(
                    target=self.handle_client,
                    args=(client_socket, address)
                )
                client_thread.daemon = True
                client_thread.start()

                # 添加到对等节点列表
                self.peers.append((address[0], address[1]))

            except Exception as e:
                if self.running:
                    print(f"连接错误: {e}")

    def handle_client(self, client_socket: socket.socket, address: tuple[str, int]) -> None:
        """处理客户端消息"""
        while self.running:
            try:
                data = client_socket.recv(4096)
                if not data:
                    break

                message = json.loads(data.decode())
                self.process_message(message, client_socket)

            except Exception as e:
                print(f"处理消息错误: {e}")
                break

        client_socket.close()

    def process_message(self, message: Dict[str, Any], client_socket: socket.socket) -> None:
        """处理收到的消息"""
        msg_type = message.get("type")

        if msg_type == "block":
            print(f"收到新区块: {message['data']['hash'][:10]}...")
            # 验证区块并添加到链
            # ...

        elif msg_type == "transaction":
            print(f"收到新交易: {message['data']['transaction_id'][:10]}...")
            # 验证交易并添加到待处理队列
            # ...

        elif msg_type == "peer_list":
            print(f"收到对等节点列表: {message['data']}")
            # 更新对等节点列表
            # ...

    def connect_to_peer(self, peer_host: str, peer_port: int) -> bool:
        """连接到对等节点"""
        try:
            peer_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            peer_socket.connect((peer_host, peer_port))
            self.peers.append((peer_host, peer_port))

            # 发送握手消息
            handshake_msg = json.dumps({
                "type": "handshake",
                "data": {
                    "host": self.host,
                    "port": self.port,
                    "timestamp": time.time()
                }
            })
            peer_socket.send(handshake_msg.encode())
            peer_socket.close()

            print(f"已连接到对等节点: {peer_host}:{peer_port}")
            return True

        except Exception as e:
            print(f"连接对等节点失败: {e}")
            return False

    def broadcast(self, message: Dict[str, Any]) -> None:
        """广播消息到所有对等节点"""
        message_json = json.dumps(message)

        for peer_host, peer_port in self.peers:
            try:
                peer_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                peer_socket.connect((peer_host, peer_port))
                peer_socket.send(message_json.encode())
                peer_socket.close()

            except Exception as e:
                print(f"广播到 {peer_host}:{peer_port} 失败: {e}")

    def stop(self) -> None:
        """停止节点"""
        self.running = False
        self.socket.close()
        print("节点已停止")


# 使用示例
if __name__ == "__main__":
    # 创建节点1
    node1 = P2PNode("localhost", 5001)
    node1.start()

    # 创建节点2
    node2 = P2PNode("localhost", 5002)
    node2.start()

    # 节点2连接到节点1
    node2.connect_to_peer("localhost", 5001)

    # 节点1广播区块
    block_data = {
        "type": "block",
        "data": {
            "index": 1,
            "hash": "0000a1b2c3d4e5f6...",
            "prev_block_hash": "0000000000000000..."
        }
    }
    node1.broadcast(block_data)

    # 保持运行
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        node1.stop()
        node2.stop()