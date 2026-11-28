"""Six collective operations over a loopback TCP connection per rank."""
import argparse
import json
import socket
from concurrent.futures import ThreadPoolExecutor

OPERATIONS = ("broadcast", "scatter", "gather", "scatterv", "gatherv", "alltoall")


def send(stream, value):
    stream.write(json.dumps(value).encode("ascii") + b"\n")
    stream.flush()


def receive(stream):
    return json.loads(stream.readline())


def worker(address, rank, ranks, operation):
    with socket.create_connection(address, timeout=10) as connection:
        with connection.makefile("rwb") as stream:
            if operation == "gather":
                data = rank**2
            elif operation == "gatherv":
                data = [rank] * (rank + 1)
            elif operation == "alltoall":
                data = [100 * rank + j for j in range(ranks)]
            else:
                data = None
            send(stream, [rank, data])
            return receive(stream)


def collective(operation, ranks, inputs):
    if operation == "broadcast":
        return ["message from rank 0"] * ranks
    if operation == "scatter":
        return [[2*r, 2*r+1] for r in range(ranks)]
    if operation == "scatterv":
        source = list(range(ranks*(ranks+1)//2))
        return [source[r*(r+1)//2:(r+1)*(r+2)//2] for r in range(ranks)]
    if operation == "gather":
        return [inputs] + [None]*(ranks-1)
    if operation == "gatherv":
        return [[item for chunk in inputs for item in chunk]] + [None]*(ranks-1)
    return [[inputs[src][dest] for src in range(ranks)] for dest in range(ranks)]


def run(operation, ranks):
    from contextlib import ExitStack
    with socket.socket() as server, ThreadPoolExecutor(max_workers=ranks) as pool:
        server.bind(("127.0.0.1", 0))
        server.listen(ranks)
        server.settimeout(10)
        futures = [pool.submit(worker, server.getsockname(), r, ranks, operation)
                   for r in range(ranks)]
        with ExitStack() as stack:
            streams, inputs = [None]*ranks, [None]*ranks
            for _ in range(ranks):
                connection, _ = server.accept()
                stack.enter_context(connection)
                connection.settimeout(10)
                stream = stack.enter_context(connection.makefile("rwb"))
                rank, data = receive(stream)
                streams[rank], inputs[rank] = stream, data
            for stream, data in zip(streams, collective(operation, ranks, inputs)):
                send(stream, data)
        return [future.result() for future in futures]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=(*OPERATIONS, "all"))
    parser.add_argument("ranks", type=int)
    args = parser.parse_args()
    if not 1 <= args.ranks <= 40:
        parser.error("ranks must be between 1 and 40")
    for operation in OPERATIONS if args.operation == "all" else (args.operation,):
        print(operation, run(operation, args.ranks))
