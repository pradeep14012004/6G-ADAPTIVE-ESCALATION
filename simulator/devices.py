"""Thread-safe virtual healthcare device and control state machine."""
import time, threading
import numpy as np
from simulator.traffic_patterns import PATTERN_MAP
from config import (DEVICE_PRIORITIES, DEVICE_RECOVER_SECONDS, DEVICE_ACTIVE_SECONDS,
    DEVICE_DEFAULT_PUBLISH_SECONDS, DEVICE_RECOVERY_PUBLISH_SECONDS,
    DEVICE_EMERGENCY_PUBLISH_SECONDS, DEVICE_INITIAL_BANDWIDTH_MBPS,
    DEVICE_INITIAL_LATENCY_MS, DEVICE_INITIAL_PACKET_LOSS, DEVICE_INITIAL_SIGNAL_DBM,
    SIMULATOR_SEED)
STATES=["ACTIVE","THROTTLED","RECOVERING"]
class MedicalDevice:
    def __init__(self, device_id, device_type):
        if device_type not in DEVICE_PRIORITIES: raise ValueError(f"Unknown device type: {device_type}")
        self.device_id=device_id; self.device_type=device_type
        self.priority=DEVICE_PRIORITIES[device_type]
        seed=SIMULATOR_SEED+sum((i+1)*ord(ch) for i,ch in enumerate(device_id))
        self.rng=np.random.default_rng(seed)
        self.current_bandwidth=DEVICE_INITIAL_BANDWIDTH_MBPS
        self.latency=DEVICE_INITIAL_LATENCY_MS; self.packet_loss=DEVICE_INITIAL_PACKET_LOSS
        self.signal_strength=DEVICE_INITIAL_SIGNAL_DBM; self.status="ACTIVE"
        self.publish_interval=DEVICE_DEFAULT_PUBLISH_SECONDS; self.max_bandwidth=None
        self._state="ACTIVE"; self._state_since=time.monotonic(); self._lock=threading.Lock()
    def _tick_state(self):
        now=time.monotonic()
        with self._lock:
            if self._state=="THROTTLED" and now-self._state_since>DEVICE_RECOVER_SECONDS:
                self._state="RECOVERING"; self._state_since=now
                self.publish_interval=max(DEVICE_RECOVERY_PUBLISH_SECONDS,self.publish_interval*0.5)
            elif self._state=="RECOVERING" and now-self._state_since>DEVICE_ACTIVE_SECONDS:
                self._state="ACTIVE"; self._state_since=now
                self.publish_interval=DEVICE_DEFAULT_PUBLISH_SECONDS; self.max_bandwidth=None
                self.priority=DEVICE_PRIORITIES[self.device_type]
    def get_state(self):
        with self._lock: return self._state
    def update_state(self):
        self._tick_state(); metrics=PATTERN_MAP[self.device_type](self.rng)
        with self._lock:
            bw=metrics["bandwidth"]
            if self.max_bandwidth is not None: bw=min(bw,self.max_bandwidth)
            self.current_bandwidth=bw; self.latency=metrics["latency"]
            self.packet_loss=metrics["packet_loss"]; self.signal_strength=metrics["signal_strength"]
            self.status=metrics["status"] if self._state=="ACTIVE" else self._state
    def apply_control(self,cmd):
        with self._lock:
            if "publish_interval" in cmd: self.publish_interval=max(0.01,float(cmd["publish_interval"])/1000)
            if "max_bandwidth" in cmd: self.max_bandwidth=max(0.0,float(cmd["max_bandwidth"]))
            if "priority" in cmd: self.priority=int(cmd["priority"])
            if cmd.get("throttle"): self._state="THROTTLED"; self._state_since=time.monotonic()
            if cmd.get("emergency"): self.status="EMERGENCY"; self.publish_interval=DEVICE_EMERGENCY_PUBLISH_SECONDS
            if cmd.get("clear_emergency"): self.status="ACTIVE"
    def telemetry(self):
        with self._lock:
            return {"device_id":self.device_id,"device_type":self.device_type,"priority":self.priority,
                "bandwidth":round(self.current_bandwidth,3),"latency":round(self.latency,3),
                "packet_loss":round(self.packet_loss,4),"signal_strength":self.signal_strength,
                "status":self.status,"device_state":self._state,"timestamp":int(time.time())}
