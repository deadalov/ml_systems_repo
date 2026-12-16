import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "test_1000.npz"


@pytest.fixture(scope="session")
def fixed_set():
    d = np.load(FIXTURE)
    return d["images"], d["labels"]


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    import os
    os.environ["LOG_DIR"] = str(tmp_path_factory.mktemp("logs"))
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:      # runs the startup (lifespan) -> model loaded once
        yield c


@pytest.fixture
def valid_image(fixed_set):
    return (fixed_set[0][0] / 255.0).tolist()
