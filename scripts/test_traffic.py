import socket
import threading
import time

HOST = "127.0.0.1"
PORT = 9999


def server():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen(1)

        print("Test server listening...")

        conn, addr = s.accept()

        with conn:
            data = conn.recv(1024)
            print("Received:", data.decode())


thread = threading.Thread(target=server, daemon=True)
thread.start()

time.sleep(1)

with socket.create_connection((HOST, PORT)) as client:
    client.sendall(b"AI_IDS_TEST")

print("Test traffic sent.")
