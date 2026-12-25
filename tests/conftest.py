import os

# Many tests are small problems, which are slower with dozens of threads.  The limit must be set
# before torch is imported.
os.environ.setdefault("OMP_NUM_THREADS", str(min(8, os.cpu_count() or 1)))

import pytest  # noqa: E402
import torch  # noqa: E402


def pytest_addoption(parser):
    parser.addoption(
        "--device", default="auto", help="cpu, cuda, cuda:1, ... (default: the GPU if there is one)"
    )
    parser.addoption("--solver", default="auto", help="auto, levinson or cholesky")


def _device(config):
    name = config.getoption("--device")
    return ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name


def pytest_report_header(config):
    solver = config.getoption("--solver")
    return f"torch_bsseval: device={_device(config)} solver={solver} torch={torch.__version__}"


@pytest.fixture(scope="session")
def options(request):
    return dict(device=_device(request.config), solver=request.config.getoption("--solver"))
