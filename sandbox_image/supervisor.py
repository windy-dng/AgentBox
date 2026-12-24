"""Linux sandbox entrypoint. Only publish a generation after kernel initialization."""

import os
import time
from pathlib import Path

from jupyter_client import KernelManager

RUN = Path("/run/agentbox")
ROOT = Path("/workspace")
INIT = r"""
def _agentbox_setup():
    from pathlib import Path
    from uuid import uuid4
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from IPython.display import display
    def capture(result):
        for idx in plt.get_fignums():
            fig = plt.figure(idx)
            dest = Path('/workspace/outputs') / ('fig_' + uuid4().hex + '.png')
            try:
                fig.savefig(dest, format='png')
                display({'application/vnd.agentbox.plot+json': {'path': str(dest)}},raw=True)
            finally:
                plt.close(fig)
    get_ipython().events.register("post_run_cell", capture)
_agentbox_setup()
del _agentbox_setup
"""


def publish(filename: str, value: int) -> None:
    tmp = RUN / (filename + ".tmp")
    with tmp.open("x") as output:
        output.write(str(value))
    tmp.replace(RUN / filename)


def main() -> None:
    if os.getuid() != 1000 or Path.cwd() != ROOT:
        raise RuntimeError("Use the sandbox image and dedicated uid")
    for name in ("data", "outputs", ".home"):
        (ROOT / name).mkdir(exist_ok=True)
    # Nanosecond epoch prevents ABA across full container restarts.
    generation = time.time_ns() // 1000000
    while True:
        manager = KernelManager(connection_file=str(RUN / "kernel.json"), kernel_name="python3")
        manager.start_kernel(cwd=str(ROOT))
        try:
            channel = manager.blocking_client()
            channel.start_channels()
            try:
                channel.wait_for_ready(timeout=30)
                reply = channel.execute_interactive(
                    INIT,
                    timeout=45,
                    store_history=False,
                    allow_stdin=False,
                    output_hook=lambda _: None,
                )
                if reply["content"]["status"] != "ok":
                    raise RuntimeError("kernel initialization failed")
            finally:
                channel.stop_channels()
            publish("kernel.pid", manager.provisioner.pid)
            generation += 1
            publish("generation", generation)
            while manager.is_alive():
                time.sleep(0.25)
        finally:
            (RUN / "kernel.pid").unlink(missing_ok=True)
            manager.shutdown_kernel(now=True)
        time.sleep(0.25)


if __name__ == "__main__":
    main()
