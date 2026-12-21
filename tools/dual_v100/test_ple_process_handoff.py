"""Prove sealed CPU window transport over two separate local worker processes.

Payload is copied, using multiprocessing pipes only as an experiment. This does
not exercise the engine wire, CUDA or real NF4 row lookup.
"""

from contextlib import ExitStack
import multiprocessing as mp
import struct
import unittest

from tools.dual_v100.ple_handoff import Handoff

HEADER = struct.Struct('<IQ')
RECEIVE_LIMIT = 65536


def worker(work, ack):
    with work, ack:
        while True:
            frame = work.recv_bytes(RECEIVE_LIMIT)
            if not frame:
                break
            slot, generation = HEADER.unpack_from(frame)
            payload = frame[HEADER.size:]
            if slot not in (0, 1) or not generation or not payload or len(payload) % 2:
                raise ValueError('invalid fixture frame')
            ack.send_bytes(frame)


class ProcessHandoffTest(unittest.TestCase):
    def setup_pair(self, stack):
        ctx = mp.get_context('spawn')
        pair = []
        for _ in (0, 1):
            read, write = ctx.Pipe(duplex=False)
            ack_read, ack_write = ctx.Pipe(duplex=False)
            for pipe in (read, write, ack_read, ack_write):
                stack.callback(pipe.close)
            process = ctx.Process(target=worker, args=(read, ack_write))
            process.start()
            stack.callback(self.cleanup_process, process)
            read.close()
            ack_write.close()
            pair.append((process, write, ack_read))
        self.assertEqual(len({p.pid for p, _, _ in pair}), 2)
        return pair

    @staticmethod
    def cleanup_process(process):
        if process.is_alive():
            process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
        process.close()

    def receive(self, port):
        self.assertTrue(port.poll(5), 'worker acknowledgement timed out')
        return port.recv_bytes(RECEIVE_LIMIT)

    def test_two_workers_match_bytes_and_slow_ack_blocks_reuse(self):
        h = Handoff(width=2, capacity=8)
        with ExitStack() as stack:
            pair = self.setup_pair(stack)
            for expected_generation in (1, 2):
                ticket = h.publish(0, (1,), 2, lambda *_: (0x8000, 0x3F80))
                self.assertEqual(ticket.generation, expected_generation)
                header = HEADER.pack(ticket.slot, ticket.generation)
                expected = header + bytes.fromhex('0080803f00000000')
                for rank, (_, send, _) in enumerate(pair):
                    words = h.acquire(ticket, rank)
                    send.send_bytes(header + struct.pack('<4H', *words))
                # Retire acknowledgements in reverse order; the first is not sufficient.
                self.assertEqual(self.receive(pair[1][2]), expected)
                h.finish(ticket, 1)
                with self.assertRaisesRegex(RuntimeError, 'busy'):
                    h.publish(0, (1,), 1, lambda *_: (0, 0))
                self.assertEqual(self.receive(pair[0][2]), expected)
                h.finish(ticket, 0)
            for process, port, _ in pair:
                port.send_bytes(b'')
                process.join(5)
                self.assertEqual(process.exitcode, 0)


if __name__ == '__main__':
    unittest.main()
