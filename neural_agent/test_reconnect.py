from concurrent.futures import ThreadPoolExecutor
import unittest

import grpc

from .cancellation import ensure_active
from .proto import lab_pb2 as pb
from .proto import lab_pb2_grpc
from .transport import worker_channel
from .worker import serve_worker


class Broker(lab_pb2_grpc.NeuralServicer):
    def __init__(self):
        self.sessions = []
        self.events = []

    def Connect(self, requests, context):
        self.sessions.append(next(requests).ready)
        if len(self.sessions) == 1:
            yield pb.Request(id=1, training=pb.Training(head="policy"))
            self.events.append(next(requests))
            context.abort(grpc.StatusCode.UNAVAILABLE, "old broker stopped")
        if len(self.sessions) == 2:
            yield pb.Request(id=1, inference=pb.Inference())
            self.events.append(next(requests))
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "do not retry auth failures")
        context.abort(grpc.StatusCode.INTERNAL, "unexpected session")


class FakeWorker:
    def __init__(self):
        self.cancelled = False

    def train(self, job, send_progress, cancel, send_checkpoint):
        send_progress(pb.Progress(step=1, steps=20))
        self.cancelled = cancel.wait(3)
        ensure_active(cancel)
        return pb.Trained()

    def infer(self, data, cancel):
        ensure_active(cancel)
        return pb.Predictions(rows=[pb.Prediction(values=[1.0])])


class TestReconnect(unittest.TestCase):
    def test_job_cancellation_and_persistent_worker(self):
        with ThreadPoolExecutor(2) as pool:
            broker = Broker()
            server = grpc.server(pool)
            lab_pb2_grpc.add_NeuralServicer_to_server(broker, server)
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            try:
                with worker_channel(f"127.0.0.1:{port}") as channel:
                    worker = FakeWorker()
                    result = serve_worker(worker, channel, "test-worker", reconnect=True)
            finally:
                server.stop(0).wait()
        self.assertIn("PERMISSION_DENIED", result)
        self.assertTrue(worker.cancelled)
        self.assertEqual(broker.sessions, ["test-worker", "test-worker"])
        self.assertEqual([(e.id, e.WhichOneof("event")) for e in broker.events],
                         [(1, "progress"), (1, "predictions")])
