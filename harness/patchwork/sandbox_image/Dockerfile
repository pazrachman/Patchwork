# Image for running a workspace's unit tests in isolation (see harness/patchwork/sandbox.py).
# Built once by `patchwork` when missing; test runs use it with --network none.
FROM python:3.12-slim
RUN pip install --no-cache-dir pytest
