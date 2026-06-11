import numpy as np
from collections import deque
from config import (
    DROP_THRESHOLD,
    BUFFER_SIZE,
    STABLE_THRESHOLD,
    MIN_STABLE_FRAMES
)

class FallDetector:
     def __init__(self):
   

        self.hip_y = deque(maxlen=BUFFER_SIZE)

        self.drop_threshold = DROP_THRESHOLD
        self.stable_threshold = STABLE_THRESHOLD
        self.min_stable_frames = MIN_STABLE_FRAMES

     def update(self, hip_y):
        if hip_y is None:
            return False

        self.hip_y.append(hip_y)

        if len(self.hip_y) < 5:
            return False

        # ----------------------------
        # STEP 1: detect big downward movement
        # ----------------------------
        max_y = max(self.hip_y)
        min_y = min(self.hip_y)

        drop = max_y - min_y

        sudden_fall = drop > self.drop_threshold

        # ----------------------------
        # STEP 2: check stability at bottom
        # ----------------------------
        recent = list(self.hip_y)[-self.min_stable_frames:]

        stable = np.std(recent) < self.stable_threshold

        # ----------------------------
        # FINAL DECISION
        # ----------------------------
        if sudden_fall and stable:
            return True

        return False