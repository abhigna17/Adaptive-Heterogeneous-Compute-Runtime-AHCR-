"""Simple scheduler skeleton that chooses device based on heuristics or a trained model."""
import json
import random

DEVICES = ['cpu', 'gpu', 'fpga']

class SimpleScheduler:
    def __init__(self):
        self.profile_db = {}

    def predict(self, kernel_meta):
        # placeholder: random or heuristic-based decision
        shape = kernel_meta.get('shape', (64,64))
        if shape[0]*shape[1] > 10000:
            return 'gpu'
        return random.choice(DEVICES)

    def update_profile(self, kernel_meta, device, latency_ms):
        key = json.dumps(kernel_meta, sort_keys=True)
        self.profile_db.setdefault(key, []).append((device, latency_ms))

if __name__ == '__main__':
    sch = SimpleScheduler()
    print(sch.predict({'name':'matmul','shape':(128,128)}))
