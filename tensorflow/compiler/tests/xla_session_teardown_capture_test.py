# Copyright 2026 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Checks that session teardown does not break CUDA graph capture.

Every TF1 session owns its own GPU devices and XlaDeviceCompiler, while all
sessions in a process share one CUDA context per GPU. Destroying a session runs
~DeviceCompiler -> XlaDeviceCompilerClient::WaitForProgramsToFinish(), which
calls StreamExecutor::SynchronizeAllActivity() on every GPU.

If another session is capturing a CUDA graph on that GPU at the same moment
(XLA command buffers trace cuBLAS gemms with stream capture), an unsynchronized
context sync fails and invalidates the capture or crashes in the CUDA driver.
"""

import contextlib
import gc
import os
import sys
import threading
import time

import numpy as np

from tensorflow.python.client import session as session_lib
from tensorflow.python.eager import def_function
from tensorflow.python.framework import config
from tensorflow.python.framework import dtypes
from tensorflow.python.framework import ops
from tensorflow.python.ops import array_ops
from tensorflow.python.ops import linalg_ops
from tensorflow.python.ops import math_ops
from tensorflow.python.platform import test
from tensorflow.python.platform import tf_logging as logging

_NUM_THREADS = 8
_DURATION_SECONDS = 25.0
_RUNS_PER_SESSION = 4

_SIZE = 256
# Each step is a cuBLAS gemm plus a fusion, so the XLA command buffer is above
# --xla_gpu_graph_min_graph_size and contains stream-captured gemm commands.
_NUM_STEPS = 8

# Error text from the two sides of the capture-vs-teardown race.
_FAILURE_MARKERS = (
    'CUDA_ERROR_STREAM_CAPTURE',  # _UNSUPPORTED, _INVALIDATED, _ISOLATION...
    'Error synchronizing activity while waiting for all programs to complete',
    'could not synchronize on CUDA context',
)


@contextlib.contextmanager
def _capture_stderr(path):
  """Redirects file descriptor 2 (where C++ logging writes) into `path`."""
  if os.name == 'nt':
    with open(path, 'w'):
      pass
    yield
    return
  sys.stderr.flush()
  saved = os.dup(2)
  with open(path, 'w') as f:
    os.dup2(f.fileno(), 2)
    try:
      yield
    finally:
      sys.stderr.flush()
      os.dup2(saved, 2)
      os.close(saved)


def _build_graph(seed):
  """Returns (graph, input placeholder, output) for a jit_compile chain."""
  graph = ops.Graph()
  with graph.as_default():
    x = array_ops.placeholder(dtypes.float32, shape=(_SIZE, _SIZE))
    eye = linalg_ops.eye(_SIZE, dtype=dtypes.float32)

    @def_function.function(jit_compile=True)
    def chain(x):
      # x @ I + 1 is exact for small integers, so the result is x + _NUM_STEPS.
      # The seed makes every thread's graph a distinct XLA cluster.
      for _ in range(_NUM_STEPS):
        x = math_ops.matmul(x, eye) + 1.0
      return x + 0.0 * seed

    y = chain(x)
  return graph, x, y


class XlaSessionTeardownCaptureTest(test.TestCase):

  def setUp(self):
    super().setUp()
    if not config.list_physical_devices('GPU'):
      self.skipTest('Needs a GPU.')

  def testTeardownDoesNotBreakCapture(self):
    deadline = time.monotonic() + _DURATION_SECONDS
    errors = []
    sessions = [0]
    lock = threading.Lock()

    def worker(k):
      try:
        worker_loop(k)
      except Exception as e:  # pylint: disable=broad-except
        with lock:
          errors.append(f'thread {k} setup: {type(e).__name__}: {e}')

    def worker_loop(k):
      i = 0
      while time.monotonic() < deadline:
        graph, x, y = _build_graph(seed=k)
        sess = session_lib.Session(graph=graph)
        try:
          for _ in range(_RUNS_PER_SESSION):
            # A fresh input each run moves the input buffer, so the command
            # buffer updates and recaptures its traced gemms. Keep values below
            # 1024: under TF32 only integers up to 2048 are exact.
            v = float((i % 64) * _NUM_THREADS + k)
            out = sess.run(y, {x: np.full((_SIZE, _SIZE), v, np.float32)})
            if not (out == v + _NUM_STEPS).all():
              with lock:
                errors.append(f'thread {k}: wrong result for input {v}')
            i += 1
        except Exception as e:  # pylint: disable=broad-except
          with lock:
            errors.append(f'thread {k}: {type(e).__name__}: {e}')
        finally:
          # Destroying the session destroys its devices and XlaDeviceCompiler,
          # which synchronizes every GPU context.
          sess.close()
          del sess
          gc.collect()
          with lock:
            sessions[0] += 1

    # Keep the captured log in test outputs when available so it survives a
    # driver crash.
    log_dir = (
        os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR')
        or self.create_tempdir().full_path
    )
    log_path = os.path.join(log_dir, 'stderr.log')
    with _capture_stderr(log_path):
      threads = [
          threading.Thread(target=worker, args=(k,))
          for k in range(_NUM_THREADS)
      ]
      for t in threads:
        t.start()
      for t in threads:
        t.join()

    with open(log_path) as f:
      log_text = f.read()
    bad_lines = [
        line
        for line in log_text.splitlines()
        if any(marker in line for marker in _FAILURE_MARKERS)
    ]
    logging.info(
        'Created and destroyed %d sessions; %d run errors; %d failure log '
        'lines.',
        sessions[0],
        len(errors),
        len(bad_lines),
    )
    for line in bad_lines[:20]:
      logging.error('log: %s', line)
    for e in errors[:20]:
      logging.error('run: %s', e)

    self.assertGreaterEqual(sessions[0], _NUM_THREADS)
    self.assertEmpty(errors)
    self.assertEmpty(bad_lines)


if __name__ == '__main__':
  ops.disable_eager_execution()
  test.main()
