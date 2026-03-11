"""
Data Parser & Buffer Layer.
Implements frame synchronization state machine for handling BLE packet fragmentation,
checksum validation, and physical unit conversion.
"""

import struct
import logging
import queue
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Protocol constants
HEADER_BYTE_1 = 0xAA
HEADER_BYTE_2 = 0x55
PAYLOAD_LENGTH = 0x0C  # 12 bytes of sensor data
PACKET_TOTAL_LENGTH = 16  # AA 55 0C [12 bytes data] [1 byte checksum]

# Physical conversion factors (LSM6DSVTR)
GYRO_SCALE = 0.140        # dps per LSB (±4000 dps)
ACCEL_SCALE = 0.000488    # g per LSB (±16 g)

# Degrees to radians
import math
DEG_TO_RAD = math.pi / 180.0


@dataclass
class IMUFrame:
    """Parsed IMU data frame with physical units."""
    # Raw int16 values
    raw_gx: int
    raw_gy: int
    raw_gz: int
    raw_ax: int
    raw_ay: int
    raw_az: int

    # Physical values
    gyro_x_dps: float  # degrees per second
    gyro_y_dps: float
    gyro_z_dps: float
    accel_x_g: float   # g
    accel_y_g: float
    accel_z_g: float

    # Convenience: gyro in rad/s (needed by Madgwick)
    @property
    def gyro_x_rads(self) -> float:
        return self.gyro_x_dps * DEG_TO_RAD

    @property
    def gyro_y_rads(self) -> float:
        return self.gyro_y_dps * DEG_TO_RAD

    @property
    def gyro_z_rads(self) -> float:
        return self.gyro_z_dps * DEG_TO_RAD


class FrameSyncParser:
    """
    Frame synchronization state machine.
    Handles BLE packet fragmentation (sticky/split packets) by maintaining
    an internal byte buffer and extracting complete frames.
    """

    def __init__(self):
        self._buffer = bytearray()
        self._frames_parsed = 0
        self._frames_dropped = 0

    @property
    def stats(self):
        return {
            "parsed": self._frames_parsed,
            "dropped": self._frames_dropped,
            "buffer_len": len(self._buffer),
        }

    def feed(self, data: bytes) -> list[IMUFrame]:
        """
        Feed raw bytes into the parser.
        Returns a list of successfully parsed IMUFrame objects.
        """
        self._buffer.extend(data)
        frames = []

        while len(self._buffer) >= PACKET_TOTAL_LENGTH:
            # Search for header pattern AA 55
            header_idx = self._find_header()
            if header_idx is None:
                # No header found, discard all but the last byte
                # (last byte could be 0xAA, the start of next header)
                if len(self._buffer) > 0:
                    self._buffer = self._buffer[-1:] if self._buffer[-1] == HEADER_BYTE_1 else bytearray()
                break

            if header_idx > 0:
                # Discard bytes before header
                logger.debug(f"Discarding {header_idx} bytes before header")
                self._buffer = self._buffer[header_idx:]

            if len(self._buffer) < PACKET_TOTAL_LENGTH:
                break  # Wait for more data

            # Verify payload length byte
            if self._buffer[2] != PAYLOAD_LENGTH:
                logger.debug(f"Invalid payload length: 0x{self._buffer[2]:02X}, expected 0x{PAYLOAD_LENGTH:02X}")
                self._buffer = self._buffer[1:]  # Skip one byte and re-sync
                self._frames_dropped += 1
                continue

            # Extract the packet
            packet = self._buffer[:PACKET_TOTAL_LENGTH]

            # Validate checksum
            if not self._validate_checksum(packet):
                logger.debug("Checksum validation failed, skipping")
                self._buffer = self._buffer[1:]  # Skip one byte and re-sync
                self._frames_dropped += 1
                continue

            # Parse the frame
            frame = self._parse_frame(packet)
            if frame is not None:
                frames.append(frame)
                self._frames_parsed += 1

            # Consume the packet from buffer
            self._buffer = self._buffer[PACKET_TOTAL_LENGTH:]

        # Prevent buffer from growing unbounded
        if len(self._buffer) > PACKET_TOTAL_LENGTH * 10:
            self._buffer = self._buffer[-(PACKET_TOTAL_LENGTH * 2):]

        return frames

    def _find_header(self) -> Optional[int]:
        """Find the index of the AA 55 header in the buffer."""
        for i in range(len(self._buffer) - 1):
            if self._buffer[i] == HEADER_BYTE_1 and self._buffer[i + 1] == HEADER_BYTE_2:
                return i
        return None

    @staticmethod
    def _validate_checksum(packet: bytes) -> bool:
        """
        Validate 8-bit unsigned checksum.
        CKSUM = (0x0C + payload_bytes[0..11]) & 0xFF
        Checksum covers bytes [2] through [14], stored at byte [15].
        """
        checksum = 0
        for i in range(2, 15):  # bytes 2 to 14 inclusive (length byte + 12 data bytes)
            checksum = (checksum + packet[i]) & 0xFF
        return checksum == packet[15]

    @staticmethod
    def _parse_frame(packet: bytes) -> Optional[IMUFrame]:
        """Parse a validated packet into an IMUFrame."""
        try:
            # Extract 6 x int16 big-endian from bytes 3..14
            data = packet[3:15]
            gx, gy, gz, ax, ay, az = struct.unpack('>hhhhhh', data)

            return IMUFrame(
                raw_gx=gx, raw_gy=gy, raw_gz=gz,
                raw_ax=ax, raw_ay=ay, raw_az=az,
                gyro_x_dps=gx * GYRO_SCALE,
                gyro_y_dps=gy * GYRO_SCALE,
                gyro_z_dps=gz * GYRO_SCALE,
                accel_x_g=ax * ACCEL_SCALE,
                accel_y_g=ay * ACCEL_SCALE,
                accel_z_g=az * ACCEL_SCALE,
            )
        except struct.error as e:
            logger.error(f"Frame parse error: {e}")
            return None


class DataBufferLayer:
    """
    Consumer side: pulls raw BLE bytes from the queue,
    parses them through FrameSyncParser, and provides parsed IMU frames.
    """

    def __init__(self, raw_queue: queue.Queue):
        self._raw_queue = raw_queue
        self._parser = FrameSyncParser()

    @property
    def parser_stats(self):
        return self._parser.stats

    def get_frames(self, max_frames: int = 100) -> list[IMUFrame]:
        """
        Non-blocking: drain the raw queue, feed into parser, return parsed frames.
        Called from the main thread's timer loop.
        """
        frames = []

        # Drain available raw data from queue
        while not self._raw_queue.empty():
            try:
                raw_data = self._raw_queue.get_nowait()
                parsed = self._parser.feed(raw_data)
                frames.extend(parsed)
                if len(frames) >= max_frames:
                    break
            except queue.Empty:
                break

        return frames
