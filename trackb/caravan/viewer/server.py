import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from trackb.caravan.arena import BOT, Arena
from trackb.caravan.game import LIVE_RULES, RULES
from trackb.common import get_device

HOST = "0.0.0.0"
PORT = 7870
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
MAX_GAMES = 1024
DEFAULT_GAMES = 256


class ArenaHandler(BaseHTTPRequestHandler):
    arena = None
    lock = threading.Lock()

    def do_GET(self):
        try:
            self.route()
        except Exception as error:
            self.reply(500, "text/plain", str(error).encode())

    def route(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/":
            with open(PAGE, "rb") as f:
                self.reply(200, "text/html; charset=utf-8", f.read())
            return
        if url.path == "/api/models":
            with self.lock:
                body = {"models": self.arena.list_models(), "rules": RULES, "default_rules": LIVE_RULES}
            self.reply_json(body)
            return
        if url.path == "/api/game":
            with self.lock:
                body = self.arena.play_one(self.seats(query), self.number(query, "seed", 0), self.text(query, "rules", LIVE_RULES))
            self.reply_json(body)
            return
        if url.path == "/api/arena":
            games = min(MAX_GAMES, self.number(query, "games", DEFAULT_GAMES))
            with self.lock:
                body = self.arena.play_batch(self.seats(query), games, self.number(query, "seed", 0), self.text(query, "rules", LIVE_RULES))
            self.reply_json(body)
            return
        self.reply(404, "text/plain", b"not found")

    def seats(self, query):
        seats = self.text(query, "seats", ",".join([BOT] * 4)).split(",")
        return seats[:4]

    def number(self, query, key, default):
        if key in query:
            return int(query[key][0])
        return default

    def text(self, query, key, default):
        if key in query:
            return query[key][0]
        return default

    def reply_json(self, body):
        self.reply(200, "application/json", json.dumps(body).encode())

    def reply(self, code, kind, data):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    ArenaHandler.arena = Arena(get_device())
    ArenaHandler.arena.list_models()
    server = ThreadingHTTPServer((HOST, args.port), ArenaHandler)
    print("arena viewer on http://%s:%d" % (HOST, args.port), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
