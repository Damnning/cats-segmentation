import os
from typing import List

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path


def predict(image_path: str) -> list:
    root_path = Path(__file__).parent.parent.parent
    model = YOLO(root_path / 'models/best.pt')

    results = model(image_path, task='segment')

    return results
