"""Cấu hình đường dẫn gốc dự án để pytest import trực tiếp các module nội bộ."""

from pathlib import Path
import sys

THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))
