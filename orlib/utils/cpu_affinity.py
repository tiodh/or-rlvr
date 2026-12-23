"""
CPU affinity manager -- hindari core yang rusak.
Dipanggil di awal setiap script training.
"""
import os
from .logger import get_logger

logger = get_logger("cpu_affinity")


def set_cpu_affinity(cpu_cores: str):
    """
    Set CPU affinity untuk proses Python saat ini.

    Args:
        cpu_cores: string format taskset, misal "0-11" atau "0-5,8-15"

    Cara mengetahui core yang rusak:
        $ dmesg | grep -i "mce\\|hardware error\\|cpu"
        $ sudo mcelog --client        # jika mcelog terinstall
        $ cat /sys/devices/system/cpu/cpu*/online  # 0 = disabled
    """
    if not cpu_cores:
        logger.info("No CPU affinity set -- using all cores.")
        return

    try:
        # Parse core string menjadi set of integers
        cores = _parse_cores(cpu_cores)

        # Set via os.sched_setaffinity (Python 3.3+, Linux only)
        pid = os.getpid()
        os.sched_setaffinity(pid, cores)

        # Verify
        active = os.sched_getaffinity(pid)
        logger.info(f"CPU affinity set: {sorted(active)} ({len(active)} cores)")

    except AttributeError:
        # os.sched_setaffinity tidak tersedia di semua OS (mis. macOS/Windows)
        logger.warning("os.sched_setaffinity not available. "
                       "Use taskset wrapper in run_pipeline.sh instead.")
    except PermissionError:
        logger.warning("Permission denied for sched_setaffinity. "
                       "Run with sudo or use taskset in shell script.")
    except Exception as e:
        logger.warning(f"Failed to set CPU affinity: {e}")


def _parse_cores(core_str: str) -> set:
    """Parse '0-5,8,10-12' -> {0,1,2,3,4,5,8,10,11,12}"""
    cores = set()
    for part in core_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-")
            cores.update(range(int(start), int(end) + 1))
        else:
            cores.add(int(part))
    return cores


def get_safe_num_workers(cfg: dict) -> int:
    """Return DataLoader num_workers yang aman."""
    return cfg.get("system", {}).get("num_cpu_workers", 4)
