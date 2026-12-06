import unittest
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import grpc
import torch

from . import vr_pb2 as pb
from .test_vr import sample_observation
from .worker import PROTOCOL, connect


class WorkerProtocolTest(unittest.TestCase):
    def exchange(self, audit, requests):
        events = []

        def serve(incoming, _context):
            events.append(next(incoming))
            for req in requests:
                yield req
                events.append(next(incoming))

        with ThreadPoolExecutor(max_workers=1) as pool, TemporaryDirectory() as scratch:
            server = grpc.server(pool)
            method = grpc.stream_stream_rpc_method_handler(
                serve, request_deserializer=pb.Event.FromString, response_serializer=pb.Request.SerializeToString)
            server.add_generic_rpc_handlers((grpc.method_handlers_generic_handler(
                "pokerlab.vr.v1.Worker", {"Connect": method}),))
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            try:
                with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
                    connect(channel, torch.device("cpu"), scratch, audit)
            finally:
                server.stop(0).wait()
        return events

    def test_v14_parent_and_v17_capabilities_on_deployed_stream(self):
        obs = sample_observation().SerializeToString()
        ready, frozen, infer, release, legacy_fit = self.exchange(False, (
            pb.Request(id=1, freeze=pb.Freeze(iteration=1)),
            pb.Request(id=2, infer=pb.Infer(role="predictive", observations=[obs])),
            pb.Request(id=3, release=pb.Release()),
            pb.Request(id=4, fit=pb.Fit(cold_start=True)),
        ))
        self.assertEqual(ready.ready, PROTOCOL)
        self.assertEqual({f.name for f, _ in ready.ListFields()}, {
            "ready", "supports_logical_batch", "supports_reference_fit", "supports_partitioned_pi",
            "supports_one_pass", "supports_advantage_epochs", "supports_league",
            "supports_advantage_tail", "supports_r_target_cap", "supports_adamw_decay_transition",
            "supports_learning_rate_transition",
            "supports_hand_features",
        })
        self.assertEqual(frozen.WhichOneof("event"), "result")
        self.assertEqual(list(infer.predictions.rows[0].slots), [0.] * 6)
        self.assertEqual([x.WhichOneof("event") for x in (release, legacy_fit)], ["error", "error"])

    def test_audit_has_no_training_capabilities_or_candidate_route(self):
        ready, prepare, candidate = self.exchange(True, (
            pb.Request(id=1, prepare=pb.Prepare()),
            pb.Request(id=2, audit_load=pb.AuditLoad(candidate=pb.Link())),
        ))
        self.assertEqual(ready, pb.Event(ready=PROTOCOL + "-audit"))
        self.assertEqual(prepare.WhichOneof("event"), "error")
        self.assertIn("R/r audit pair", candidate.error)
