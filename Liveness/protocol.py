import socket
import threading

HOST_PORT = 50050
ENCLAVE_PORT = 50051
BUFFER_SIZE = 4096

def handle_proxy_client(conn):
    try:
        # Read full request from host
        request = b""
        while True:
            part = conn.recv(BUFFER_SIZE)
            if not part:
                break
            request += part
            if len(part) < BUFFER_SIZE:
                break

        # Forward to enclave
        s_enclave = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s_enclave.connect(('localhost', ENCLAVE_PORT))
        s_enclave.sendall(request)

        # Get response from enclave
        response = b""
        while True:
            part = s_enclave.recv(BUFFER_SIZE)
            if not part:
                break
            response += part
            if len(part) < BUFFER_SIZE:
                break
        s_enclave.close()
        conn.sendall(response)
        print("Request forwarded to enclave and response sent back to host.")

    except Exception as e:
        print(f"Proxy error: {e}")
    finally:
        conn.close()

def proxy():
    s_host = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s_host.bind(('localhost', HOST_PORT))
    s_host.listen(10)  # Allow many queued connections!
    print(f"Protocol proxy listening on port {HOST_PORT}...")

    while True:
        conn, addr = s_host.accept()
        t = threading.Thread(target=handle_proxy_client, args=(conn,))
        t.daemon = True
        t.start()

if __name__ == "__main__":
    proxy()
