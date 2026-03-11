"""
BLE Communication Layer - runs in a dedicated thread with its own asyncio event loop.
Handles scanning, connecting, and receiving notify data from the IMU device.
"""

import asyncio
import logging
import threading
import queue
from typing import Optional, Callable

from bleak import BleakClient, BleakScanner
from bleak.backends.device import BLEDevice

logger = logging.getLogger(__name__)

# BLE UUIDs as specified in the protocol
SERVICE_UUID = "55535343-FE7D-4AE5-8FA9-9FAFD205E455"
CHARACTERISTIC_UUID = "49535343-1E4D-4BD9-BA61-23C647249616"


class BLECommLayer:
    """
    BLE communication layer that runs bleak in a separate thread.
    Produces raw byte packets into a thread-safe queue.
    """

    def __init__(self, raw_queue: queue.Queue):
        self._raw_queue = raw_queue
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._client: Optional[BleakClient] = None
        self._connected = False
        self._stop_event = threading.Event()
        self._device_address: Optional[str] = None

    @property
    def is_connected(self) -> bool:
        return self._connected and self._client is not None and self._client.is_connected

    def start(self):
        """Start the BLE thread with its own event loop."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="BLE-Thread")
        self._thread.start()

    def stop(self):
        """Stop the BLE thread gracefully."""
        self._stop_event.set()
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def scan_devices(self, callback: Callable[[list], None], timeout: float = 5.0):
        """Trigger a BLE scan from the BLE thread, results delivered via callback."""
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._scan(callback, timeout), self._loop)

    def connect_device(self, address: str, on_connected: Callable = None, on_disconnected: Callable = None):
        """Connect to a device by address from the BLE thread."""
        self._device_address = address
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self._connect(address, on_connected, on_disconnected), self._loop
            )

    def disconnect_device(self):
        """Disconnect the current device."""
        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._disconnect(), self._loop)

    # --- Internal async methods running in the BLE thread ---

    def _run_loop(self):
        """Thread entry: create and run a new asyncio event loop."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._idle_until_stop())
        except Exception as e:
            logger.error(f"BLE loop error: {e}")
        finally:
            self._loop.close()
            self._loop = None

    async def _idle_until_stop(self):
        """Keep the event loop alive until stop is requested."""
        while not self._stop_event.is_set():
            await asyncio.sleep(0.1)

    async def _scan(self, callback: Callable[[list], None], timeout: float):
        """Perform a BLE scan and return all discovered devices."""
        try:
            logger.info(f"Starting BLE scan (timeout={timeout}s)...")
            # Do NOT filter by service_uuids here — many devices only expose
            # the Service UUID in the GATT table after connection, not in the
            # advertisement packet. Windows BLE stack would silently hide them.
            devices = await BleakScanner.discover(timeout=timeout)
            filtered = []
            for d in devices:
                info = {
                    "name": d.name or "Unknown",
                    "address": d.address,
                    "rssi": d.rssi if hasattr(d, 'rssi') else None,
                }
                filtered.append(info)
            logger.info(f"Scan complete: {len(filtered)} devices found")
            callback(filtered)
        except Exception as e:
            logger.error(f"Scan error: {e}")
            callback([])

    async def _connect(self, address: str, on_connected: Callable = None, on_disconnected: Callable = None):
        """Connect to a BLE device and subscribe to notifications."""
        try:
            def _handle_disconnect(client):
                self._connected = False
                logger.info(f"Disconnected from {address}")
                if on_disconnected:
                    on_disconnected()

            self._client = BleakClient(address, disconnected_callback=_handle_disconnect)
            await self._client.connect()
            self._connected = True
            logger.info(f"Connected to {address}")

            # Subscribe to notifications
            await self._client.start_notify(CHARACTERISTIC_UUID, self._notification_handler)
            logger.info(f"Subscribed to notifications on {CHARACTERISTIC_UUID}")

            if on_connected:
                on_connected()

        except Exception as e:
            self._connected = False
            logger.error(f"Connection error: {e}")
            if on_disconnected:
                on_disconnected()

    async def _disconnect(self):
        """Disconnect from the current BLE device."""
        if self._client and self._client.is_connected:
            try:
                await self._client.stop_notify(CHARACTERISTIC_UUID)
            except Exception:
                pass
            try:
                await self._client.disconnect()
            except Exception:
                pass
        self._connected = False

    async def _shutdown(self):
        """Shutdown: disconnect and stop the event loop."""
        await self._disconnect()
        self._stop_event.set()

    def _notification_handler(self, sender, data: bytearray):
        """
        Called by bleak on each BLE notification.
        Pushes raw bytes into the thread-safe queue (producer side).
        """
        try:
            self._raw_queue.put_nowait(bytes(data))
        except queue.Full:
            logger.warning("Raw data queue full, dropping BLE packet")
