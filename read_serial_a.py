#!/usr/bin/env python3
"""Đọc dữ liệu cảm biến từ ESP32 qua Serial và lưu mặc định vào file CSV (OOP)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("[LỖI] Chưa cài 'pyserial'. Chạy: pip install pyserial")
    sys.exit(1)


DEFAULT_BAUD = 115200
DEFAULT_CSV = "sensor_data_a.csv"


@dataclass
class SensorSample:
    """Đối tượng đại diện cho 1 mẫu dữ liệu cảm biến đọc từ ESP32."""

    timestamp: str
    bme_ok: bool
    temp: float
    hum: float
    pres: float
    gas_ok: bool
    gas_ohm: float
    pms_ok: bool
    pm1: int
    pm2_5: int
    pm10: int

    CSV_HEADERS = [
        "timestamp", "temp", "hum", "pres",
        "gas_ohm", "gas_ok", "pm1", "pm2_5", "pm10", "bme_ok", "pms_ok",
    ]

    @classmethod
    def from_json_line(cls, raw_line: str, timestamp: str | None = None) -> SensorSample | None:
        """Parse 1 dòng JSON từ Serial thành SensorSample; trả về None nếu không hợp lệ."""
        if not (raw_line.startswith("{") and raw_line.endswith("}")):
            return None
        try:
            d = json.loads(raw_line)
        except json.JSONDecodeError:
            return None

        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return cls(
            timestamp=ts,
            bme_ok=bool(d.get("bme_ok", d.get("bm668_valid", False))),
            temp=float(d.get("temp", 0.0)),
            hum=float(d.get("hum", d.get("humidity", 0.0))),
            pres=float(d.get("pres", d.get("pressure", 0.0))),
            gas_ok=bool(d.get("gas_ok", d.get("gas_valid", False))),
            gas_ohm=float(d.get("gas_ohm", d.get("gas_res", 0.0))),
            pms_ok=bool(d.get("pms_ok", d.get("pms_valid", False))),
            pm1=int(d.get("pm1", d.get("pm1_0", 0))),
            pm2_5=int(d.get("pm2_5", 0)),
            pm10=int(d.get("pm10", 0)),
        )

    def to_csv_row(self) -> list:
        return [
            self.timestamp,
            f"{self.temp:.2f}",
            f"{self.hum:.2f}",
            f"{self.pres:.2f}",
            f"{self.gas_ohm:.0f}",
            self.gas_ok,
            self.pm1,
            self.pm2_5,
            self.pm10,
            self.bme_ok,
            self.pms_ok,
        ]

    def format_console(self) -> str:
        lines = [f"\n[{self.timestamp}]"]
        if self.bme_ok:
            gas_str = f"{self.gas_ohm:,.0f} Ω" if self.gas_ok else "Đang ổn định..."
            lines.append(
                f"  BME688 : {self.temp:.2f}°C | {self.hum:.2f}% | "
                f"{self.pres:.2f} hPa | Gas {gas_str}"
            )
        else:
            lines.append("  BME688 : Lỗi / chưa kết nối")

        if self.pms_ok:
            lines.append(
                f"  PMS5003: PM1.0={self.pm1} | PM2.5={self.pm2_5} | PM10={self.pm10} µg/m³"
            )
        else:
            lines.append("  PMS5003: Chưa có dữ liệu UART")
        return "\n".join(lines)


class SerialConnection:
    """Quản lý tìm cổng, kết nối và đọc dữ liệu từng dòng từ ESP32."""

    PORT_KEYWORDS = ("usbmodem", "usbserial", "cp210", "ch340", "ch9102", "ftdi", "uart", "esp32")
    IGNORED_PORTS = ("bluetooth", "debug-console")

    def __init__(self, port: str, baud: int = DEFAULT_BAUD, timeout: float = 1.0) -> None:
        self.port = port
        self.baud = baud
        self.timeout = timeout
        self._ser: serial.Serial | None = None

    @classmethod
    def find_esp32_port(cls) -> str | None:
        ports = [
            p for p in serial.tools.list_ports.comports()
            if not any(x in p.device.lower() for x in cls.IGNORED_PORTS)
        ]
        for p in ports:
            if any(k in f"{p.description} {p.device}".lower() for k in cls.PORT_KEYWORDS):
                return p.device
        return ports[0].device if len(ports) == 1 else None

    @staticmethod
    def list_ports() -> None:
        ports = list(serial.tools.list_ports.comports())
        if not ports:
            print("  [!] Không có cổng Serial nào.")
            return
        for p in ports:
            print(f"  - {p.device}: {p.description}")

    def ensure_open(self) -> None:
        if self._ser is not None and self._ser.is_open:
            return
        self._ser = serial.Serial(port=self.port, baudrate=self.baud, timeout=self.timeout)
        time.sleep(0.5)
        self._ser.reset_input_buffer()
        print(f"[OK] Đang đọc liên tục {self.port} ({self.baud} baud). Nhấn Ctrl+C để dừng.")

    def read_line(self) -> str:
        self.ensure_open()
        assert self._ser is not None
        return self._ser.readline().decode("utf-8", errors="ignore").strip()

    def close(self) -> None:
        if self._ser is not None and self._ser.is_open:
            self._ser.close()
        self._ser = None


@dataclass
class CsvStorage:
    """Quản lý ghi từng mẫu SensorSample ra file CSV."""

    csv_path: str = DEFAULT_CSV
    headers: list[str] = field(default_factory=lambda: list(SensorSample.CSV_HEADERS))

    def save(self, sample: SensorSample) -> None:
        is_new = not (os.path.isfile(self.csv_path) and os.path.getsize(self.csv_path) > 0)
        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(self.headers)
            writer.writerow(sample.to_csv_row())


class SerialMonitorApp:
    """Bộ điều phối chính: đọc Serial -> hiển thị -> lưu mặc định vào CSV."""

    def __init__(
        self,
        serial_conn: SerialConnection,
        storage: CsvStorage,
        reconnect_delay: float = 2.0,
    ) -> None:
        self.serial_conn = serial_conn
        self.storage = storage
        self.reconnect_delay = reconnect_delay

    def run(self) -> None:
        print(f"[CSV] Lưu mặc định vào: {self.storage.csv_path}")

        try:
            while True:
                try:
                    line = self.serial_conn.read_line()
                    if not line:
                        continue

                    sample = SensorSample.from_json_line(line)
                    if sample is None:
                        print(f"[LOG] {line}")
                        continue

                    print(sample.format_console())
                    self.storage.save(sample)

                except (serial.SerialException, OSError) as exc:
                    print(f"\n[MẤT KẾT NỐI] {exc} -> Thử lại sau {self.reconnect_delay:.0f}s...")
                    self.serial_conn.close()
                    time.sleep(self.reconnect_delay)

        except KeyboardInterrupt:
            print("\n[ĐÃ DỪNG] Đóng cổng Serial.")
        finally:
            self.serial_conn.close()


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Đọc Serial từ ESP32 và lưu CSV liên tục")
    parser.add_argument("-p", "--port", help="Cổng Serial (vd: /dev/cu.usbmodem11401, COM3)")
    parser.add_argument("-b", "--baud", type=int, default=DEFAULT_BAUD, help="Baudrate (115200)")
    parser.add_argument("-l", "--list", action="store_true", help="Liệt kê cổng Serial")
    return parser


def main() -> None:
    args = build_cli().parse_args()

    if args.list:
        SerialConnection.list_ports()
        return

    port = args.port or SerialConnection.find_esp32_port()
    if not port:
        print("[LỖI] Không tìm thấy ESP32. Các cổng hiện có:")
        SerialConnection.list_ports()
        return

    app = SerialMonitorApp(
        serial_conn=SerialConnection(port=port, baud=args.baud),
        storage=CsvStorage(csv_path=DEFAULT_CSV),
    )
    app.run()


if __name__ == "__main__":
    main()
