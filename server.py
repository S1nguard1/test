"""
server.py

运行一个 aiohttp 应用，负责：
- 提供静态前端页面
- 提供 WebSocket /ws 给前端实时推送分析结果
- 后台周期性从 RTSP 拉流（使用 OpenCV），对每帧计算亮度与简单运动检测

用法示例：
  python server.py --rtsp rtsp://localhost:554/live/stream --host 0.0.0.0 --port 8000

"""
import asyncio
import argparse
import json
import time
from aiohttp import web
import cv2
import numpy as np

ROOT = 'app/static'


async def index(request):
    return web.FileResponse(f"{ROOT}/index.html")


class Analyzer:
    def __init__(self, rtsp_url, interval=0.04):
        self.rtsp = rtsp_url
        self.interval = interval
        self._stop = False
        self._clients = set()
        self._loop = None

    def register(self, ws):
        self._clients.add(ws)

    def unregister(self, ws):
        self._clients.discard(ws)

    async def broadcast(self, msg: dict):
        if not self._clients:
            return
        text = json.dumps(msg)
        to_remove = []
        for ws in list(self._clients):
            try:
                await ws.send_str(text)
            except Exception:
                to_remove.append(ws)
        for ws in to_remove:
            self._clients.discard(ws)

    async def run(self):
        # OpenCV VideoCapture may block; run in threadpool to avoid blocking event loop
        loop = asyncio.get_event_loop()
        self._loop = loop
        await loop.run_in_executor(None, self._run_blocking)

    def _run_blocking(self):
        cap = cv2.VideoCapture(self.rtsp)
        if not cap.isOpened():
            print(f"[Analyzer] 无法打开流: {self.rtsp}")
            return

        prev_gray = None
        last_send = 0.0
        try:
            while not self._stop:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.1)
                    continue

                # Resize to speed up processing
                h, w = frame.shape[:2]
                small = cv2.resize(frame, (w//2, h//2))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

                # brightness: mean pixel value
                brightness = float(np.mean(gray))

                # motion: frame difference
                motion_level = 0.0
                if prev_gray is not None:
                    diff = cv2.absdiff(gray, prev_gray)
                    _, th = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
                    motion_level = float(np.sum(th) / 255) / (th.shape[0] * th.shape[1])

                prev_gray = gray

                # prepare message
                msg = {
                    'ts': int(time.time() * 1000),
                    'brightness': round(brightness, 2),
                    'motion': round(motion_level, 4),
                }

                # broadcast via the main asyncio loop from this worker thread
                if self._loop is not None:
                    try:
                        asyncio.run_coroutine_threadsafe(self.broadcast(msg), self._loop)
                    except Exception:
                        pass

                # throttle
                time.sleep(self.interval)
        finally:
            cap.release()

    def stop(self):
        self._stop = True


async def websocket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)

    app = request.app
    analyzer: Analyzer = app['analyzer']
    analyzer.register(ws)
    print('[WS] client connected')

    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                # Echo or handle commands
                data = msg.data.strip()
                if data == 'ping':
                    await ws.send_str('pong')
            elif msg.type == web.WSMsgType.ERROR:
                print('ws connection closed with exception %s' % ws.exception())
    finally:
        analyzer.unregister(ws)
        print('[WS] client disconnected')

    return ws


def create_app(rtsp_url):
    app = web.Application()
    app.router.add_get('/', index)
    app.router.add_get('/ws', websocket_handler)
    app.router.add_static('/static/', path=ROOT, show_index=True)

    analyzer = Analyzer(rtsp_url)
    app['analyzer'] = analyzer

    async def on_startup(app):
        loop = asyncio.get_event_loop()
        app['analyzer_task'] = loop.create_task(analyzer.run())

    async def on_cleanup(app):
        app['analyzer'].stop()
        t = app.get('analyzer_task')
        if t:
            await t

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rtsp', required=True, help='RTSP/RTMP/HLS url to pull (e.g. rtsp://localhost:554/live/stream)')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()

    app = create_app(args.rtsp)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
