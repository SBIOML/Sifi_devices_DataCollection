from sifi_bridge_py import SifiBridge, ListSources

def main():
    bridge = SifiBridge()
    print("Bridge created, scanning for BLE devices...\n")

    devices = bridge.list_devices(ListSources.BLE)

    print("\nRaw devices response:")
    print(devices)

    print("\nFormatted device list:")
    if not devices:
        print("No devices found 😢")
        return

    # 'devices' is usually a dict or list-like; we handle both cases
    if isinstance(devices, dict):
        iterable = devices.items()
    else:
        iterable = enumerate(devices)

    for idx, dev in iterable:
        print(f"#{idx}: {dev}")

    print("\nDone scanning.")

if __name__ == "__main__":
    main()
