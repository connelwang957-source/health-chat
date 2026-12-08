#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""首次初始化：等待依赖服务 → 建知识图谱 → 建文献向量库。

适用场景：新机器 clone 下来、`data/` 还在，但 Neo4j / Milvus 里没有数据。
（本机已初始化过的话，本脚本检测到数据会自动跳过。）

用法::

    python scripts/bootstrap.py                 # 全量：建图 + 建向量
    python scripts/bootstrap.py --limit 300     # 只建前 300 条疾病（快速试跑）
    python scripts/bootstrap.py --skip-graph    # 只建向量库
    python scripts/bootstrap.py --force         # 已有数据也强制重建

前置：依赖服务已启动（`docker compose -f deploy/docker-compose.yml up -d`），
      并在 `.env` 里配好 NEO4J_* / MILVUS_*（没有 .env 时用 config.py 默认值）。
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def wait_port(host: str, port: int, label: str, timeout: float) -> bool:
    """轮询等待 TCP 端口就绪。"""
    deadline = time.time() + timeout
    while time.time() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1.5)
            if sock.connect_ex((host, port)) == 0:
                print(f"  [OK]   {label:<8} {host}:{port}")
                return True
        print(f"  [..]   {label:<8} {host}:{port} 等待中")
        time.sleep(2)
    print(f"  [FAIL] {label:<8} {host}:{port} 超时")
    return False


def run_module(module: str, extra: list[str]) -> int:
    cmd = [sys.executable, "-X", "utf8", "-m", module, *extra]
    print("  $ " + " ".join(cmd))
    return subprocess.run(cmd, cwd=str(ROOT)).returncode


def graph_node_count() -> int:
    from neo4j import GraphDatabase

    from xinglin.config import NEO4J_CONFIG

    driver = GraphDatabase.driver(
        NEO4J_CONFIG["uri"],
        auth=(NEO4J_CONFIG["user"], NEO4J_CONFIG["password"]),
        connection_timeout=5,
    )
    try:
        with driver.session(database=NEO4J_CONFIG["database"]) as session:
            return session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    finally:
        driver.close()


def milvus_row_count() -> int:
    from pymilvus import MilvusClient

    from xinglin.config import MILVUS_CONFIG

    client = MilvusClient(uri=MILVUS_CONFIG["uri"])
    try:
        if MILVUS_CONFIG["collection"] not in client.list_collections():
            return 0
        stats = client.get_collection_stats(MILVUS_CONFIG["collection"])
        return int(stats.get("row_count", 0))
    finally:
        client.close()


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="杏林大健康问答系统 · 首次数据初始化")
    parser.add_argument("--timeout", type=float, default=180,
                        help="等待依赖服务的超时秒数（默认 180）")
    parser.add_argument("--limit", type=int, default=None,
                        help="只导入前 N 条疾病（快速验证用；默认全量 8808 条）")
    parser.add_argument("--skip-graph", action="store_true", help="跳过知识图谱")
    parser.add_argument("--skip-vectors", action="store_true", help="跳过向量库")
    parser.add_argument("--force", action="store_true", help="已有数据也强制重建")
    args = parser.parse_args(argv)

    from xinglin.config import MILVUS_CONFIG, NEO4J_CONFIG

    neo = urlparse(NEO4J_CONFIG["uri"])
    milvus = urlparse(MILVUS_CONFIG["uri"])
    neo_host, neo_port = neo.hostname or "127.0.0.1", neo.port or 7687
    milvus_host, milvus_port = milvus.hostname or "127.0.0.1", milvus.port or 19530

    print("== 1/3 等待依赖服务 ==")
    if not wait_port(neo_host, neo_port, "Neo4j", args.timeout):
        print("  请确认 Neo4j 已启动（docker compose -f deploy/docker-compose.yml up -d）")
        return 1
    if not args.skip_vectors and not wait_port(milvus_host, milvus_port, "Milvus", args.timeout):
        print("  请确认 Milvus 已启动（docker compose -f deploy/docker-compose.yml up -d）")
        return 1

    if not args.skip_graph:
        print("== 2/3 知识图谱 ==")
        try:
            existing = graph_node_count()
        except Exception as exc:            # noqa: BLE001 —— 库不存在时给出可执行提示
            print(f"  [FAIL] 连不上库 {NEO4J_CONFIG['database']}：{exc}")
            print("  社区版 Neo4j 只有一个默认库，请在 .env 设 NEO4J_DATABASE=neo4j")
            return 1
        if existing and not args.force:
            print(f"  [SKIP] 已有 {existing} 个节点，跳过建图（--force 可强制重建）")
        else:
            extra = ["--write"]
            if args.limit:
                extra += ["--limit", str(args.limit)]
            if run_module("xinglin.domain.graph.build_graph", extra) != 0:
                print("  [FAIL] 建图失败")
                return 1

    if not args.skip_vectors:
        print("== 3/3 文献向量库 ==")
        rows = milvus_row_count()
        if rows and not args.force:
            print(f"  [SKIP] 集合 {MILVUS_CONFIG['collection']} 已有 {rows} 条，跳过"
                  "（--force 可强制重建）")
        else:
            from xinglin.config import HF_HUB_OFFLINE

            print("  提示：首次运行会下载嵌入模型（约 470MB），并重新切分 data/pdfs 下的 PDF")
            if HF_HUB_OFFLINE:
                print("  [警告] 当前 HF_HUB_OFFLINE=true：本机若没有缓存模型，向量化会失败。")
                print("         首次运行请在 .env 里设 HF_HUB_OFFLINE=false，"
                      "或先手动下载模型。")
            if run_module("xinglin.domain.rag.vectorstore", ["--rebuild"]) != 0:
                print("  [FAIL] 建向量库失败")
                return 1

    print("\n完成。启动方式：")
    print("  python -m xinglin.interfaces.web --mode hybrid --port 8000")
    print("  或双击 run_web.bat / run_cli.bat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
