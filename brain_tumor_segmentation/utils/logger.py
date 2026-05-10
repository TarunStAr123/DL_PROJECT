"""
utils/logger.py
===============
Lightweight logging wrapper that writes to:
  1. stdout (via Python's logging module)
  2. A rotating log file
  3. TensorBoard (optional)

Author: Research Team
"""

import logging
import os
import sys
from datetime import datetime
from typing import Dict, Optional

try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    _TB_AVAILABLE = False
    SummaryWriter = None


class Logger:
    """
    Unified experiment logger.

    Parameters
    ----------
    experiment_name : str
        Tag used for log file names and TensorBoard run directories.
    log_dir : str
        Directory where log files and TensorBoard events are stored.
    use_tensorboard : bool
        Whether to enable TensorBoard logging.
    """

    def __init__(
        self,
        experiment_name: str,
        log_dir: str,
        use_tensorboard: bool = True,
    ) -> None:
        self.experiment_name = experiment_name
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # ── Python logger ─────────────────────────────────────────────────
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file  = os.path.join(log_dir, f"{experiment_name}_{timestamp}.log")

        self._logger = logging.getLogger(experiment_name)
        self._logger.setLevel(logging.DEBUG)

        # Avoid duplicate handlers when Logger is re-created
        if not self._logger.handlers:
            fmt = logging.Formatter(
                "[%(asctime)s] [%(levelname)s] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            # Console handler
            ch = logging.StreamHandler(sys.stdout)
            ch.setLevel(logging.INFO)
            ch.setFormatter(fmt)
            self._logger.addHandler(ch)

            # File handler
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(fmt)
            self._logger.addHandler(fh)

        # ── TensorBoard writer ────────────────────────────────────────────
        self.writer: Optional[SummaryWriter] = None
        if use_tensorboard and _TB_AVAILABLE:
            tb_dir = os.path.join(log_dir, "tensorboard", f"{experiment_name}_{timestamp}")
            self.writer = SummaryWriter(log_dir=tb_dir)
            self.info(f"TensorBoard dir: {tb_dir}")
        elif use_tensorboard and not _TB_AVAILABLE:
            self.warning("TensorBoard not available. Install torch>=1.2 or tensorboard.")

    # ── Convenience wrappers ──────────────────────────────────────────────

    def info(self, msg: str) -> None:
        self._logger.info(msg)

    def debug(self, msg: str) -> None:
        self._logger.debug(msg)

    def warning(self, msg: str) -> None:
        self._logger.warning(msg)

    def error(self, msg: str) -> None:
        self._logger.error(msg)

    # ── Metric logging ────────────────────────────────────────────────────

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log a single scalar metric."""
        if self.writer is not None:
            self.writer.add_scalar(tag, value, step)

    def log_scalars(self, tag: str, metrics: Dict[str, float], step: int) -> None:
        """Log multiple scalars under the same tag group."""
        if self.writer is not None:
            self.writer.add_scalars(tag, metrics, step)

    def log_epoch(self, epoch: int, metrics: Dict[str, float], prefix: str = "train") -> None:
        """
        Log a full dict of epoch-level metrics.

        Parameters
        ----------
        epoch : int
        metrics : dict  e.g. {"loss": 0.42, "dice": 0.78, "iou": 0.65}
        prefix : str    "train" | "val" | "test"
        """
        msg_parts = [f"Epoch {epoch:04d} [{prefix.upper()}]"]
        for k, v in metrics.items():
            msg_parts.append(f"{k}={v:.4f}")
            self.log_scalar(f"{prefix}/{k}", v, epoch)
        self.info("  ".join(msg_parts))

    def close(self) -> None:
        """Flush and close TensorBoard writer."""
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
