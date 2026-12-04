# -*- coding: utf-8 -*-
"""KAG 实验的 LightRAG 双服务生命周期管理。

run.py 检测到 KAG 实验时自动执行：
1. 停掉可能残留的 9001/8079 服务；
2. 启动 9001（lightrag-llm-api.py）并预加载本次实验的专家模型，
   避免实验中途切换模型导致显存碎片化 / 生成挂死；
3. 以 LLM_MODEL 环境变量启动 8079（lightrag_QA_api_local.py <数据集>），
   使其内部从一开始就使用同一模型，全程零模型切换；
4. 实验结束（无论成败）自动停掉两个服务。
"""
import os
import socket
import subprocess
import sys
import time

import requests

_PORTS = (9001, 8079)


def _pids_on_port(port):
    """返回正在监听该端口的所有 PID（Windows netstat 解析）。"""
    try:
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return set()
    pids = set()
    for line in out.splitlines():
        parts = line.split()
        # TCP    127.0.0.1:9001    0.0.0.0:0    LISTENING    12345
        if len(parts) >= 5 and parts[1].endswith(f":{port}") and parts[3] == "LISTENING":
            try:
                pids.add(int(parts[4]))
            except ValueError:
                pass
    return pids


def _kill_port(port):
    for pid in _pids_on_port(port):
        print(f"[lightrag-manager] 停止端口 {port} 上的残留进程 pid={pid}")
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)


def _wait_port(port, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                return True
        except OSError:
            time.sleep(2)
    return False


class KAGServiceManager:
    def __init__(self, args):
        self.expert_model = args.expert_model
        combined = f"{args.dev_filename} {args.data_dir}"
        self.dataset = "DialMed" if "DialMed" in combined else "MedDG"
        self.lightrag_dir = os.path.dirname(os.path.abspath(__file__))  # src/extra_scripts/lightrag/
        self.pkg_dir = os.path.dirname(self.lightrag_dir)               # src/extra_scripts/
        self.src_dir = os.path.dirname(self.pkg_dir)                    # src/
        self.root = os.path.dirname(self.src_dir)                       # 项目根
        self.lightrag_root = os.path.join(self.root, "third_party", "LightRAG-main")
        self.procs = []

    # ---------- 生命周期 ----------
    def start(self):
        print(f"[lightrag-manager] 检测到 KAG 实验（{self.dataset}），重启 LightRAG 双服务并预加载模型：{self.expert_model}")
        self.stop()
        self._clear_llm_cache()
        self._start_9001()
        self._start_8079()
        print("[lightrag-manager] 双服务就绪，开始实验")

    def _clear_llm_cache(self):
        """清空当前数据集的 KAG LLM 响应缓存（kv_store_llm_response_cache.json）。

        该缓存 key 只含 prompt、不含模型名，且会持久化到磁盘并随 8079 启动重新加载。
        若不清空，先跑 llama 再跑 qwen 时，后者会直接命中前者缓存的响应。
        图谱（graphml）/向量索引（vdb_*）/文档状态等与模型无关，保留不动。
        """
        cache_file = os.path.join(
            self.lightrag_root, f"dickens_{self.dataset}", "kv_store_llm_response_cache.json"
        )
        if os.path.exists(cache_file):
            os.remove(cache_file)
            print(f"[lightrag-manager] 已清空 KAG LLM 响应缓存：{cache_file}")
        else:
            print(f"[lightrag-manager] 无残留 LLM 响应缓存：{cache_file}")

    def stop(self):
        for p in self.procs:
            try:
                p.terminate()
            except Exception:
                pass
        self.procs = []
        for port in _PORTS:
            _kill_port(port)
        print("[lightrag-manager] LightRAG 服务已全部停止")

    # ---------- 各服务 ----------
    def _start_9001(self):
        _kill_port(9001)
        script = os.path.join(self.lightrag_dir, "lightrag-llm-api.py")
        self.procs.append(subprocess.Popen([sys.executable, "-u", script], cwd=self.src_dir))
        if not _wait_port(9001, 120):
            self.stop()
            raise RuntimeError("9001 服务启动超时")
        self._preload_model()

    def _preload_model(self):
        """POST 探活 + 预加载专家模型；API 内部异常也返回 200，因此必须校验 content 非空。"""
        url = "http://127.0.0.1:9001/lightrag/chat/completions"
        body = {"messages": [{"role": "user", "content": "hi"}], "model": self.expert_model}
        for attempt in range(1, 4):
            print(f"[lightrag-manager] 预加载 9001 模型（第 {attempt}/3 次探测，首次加载约 1-2 分钟）...")
            try:
                r = requests.post(url, json=body, timeout=600)
                content = r.json()["choices"][0]["message"]["content"]
                if r.status_code == 200 and content:
                    print(f"[lightrag-manager] 9001 模型已就绪（content len={len(content)}）")
                    return
                print("[lightrag-manager] 9001 返回空内容，重试")
            except Exception as e:
                print(f"[lightrag-manager] 9001 探测异常：{e}")
            time.sleep(5)
        self.stop()
        raise RuntimeError("9001 模型预加载失败")

    def _start_8079(self):
        _kill_port(8079)
        script = os.path.join(self.lightrag_dir, "lightrag_QA_api_local.py")
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = self.lightrag_root if not existing else existing + os.pathsep + self.lightrag_root
        env["LLM_MODEL"] = self.expert_model
        self.procs.append(subprocess.Popen([sys.executable, "-u", script, self.dataset], cwd=self.src_dir, env=env))
        if not _wait_port(8079, 300):
            self.stop()
            raise RuntimeError("8079 服务启动超时")
        self._probe_8079()

    def _probe_8079(self):
        url = "http://127.0.0.1:8079/v1/chat/completions"
        body = {"messages": [{"role": "user", "content": "hi"}]}
        for attempt in range(1, 3):
            print(f"[lightrag-manager] 探测 8079（第 {attempt}/2 次）...")
            try:
                r = requests.post(url, json=body, timeout=600)
                content = r.json()["choices"][0]["message"]["content"]
                if r.status_code == 200 and content:
                    print("[lightrag-manager] 8079 就绪")
                    return
                print("[lightrag-manager] 8079 返回空内容，重试")
            except Exception as e:
                print(f"[lightrag-manager] 8079 探测异常：{e}")
            time.sleep(5)
        self.stop()
        raise RuntimeError("8079 探测失败")
