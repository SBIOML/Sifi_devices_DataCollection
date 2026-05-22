from multiprocessing import freeze_support
from pathlib import Path

from libemg.gui import GUI
from libemg.data_handler import OnlineDataHandler
from libemg.streamers import sifi_bioarmband_streamer


########## CONFIGS ###########

DATA_COLLECTION = "test_001"
SUBJECT = "subject_001"
SESSION = "session_005"
NUM_REPS = 5
REP_TIME = 3
REST_TIME = 1
GESTURE_LIST = [1, 2, 3, 4, 5]

##############################


def ask_before_overwrite(data_folder):
    if data_folder.exists():
        answer = input(
            f"\nWARNING: The folder already exists:\n"
            f"{data_folder.resolve()}\n\n"
            f"Continuing may overwrite existing data.\n"
            f"Do you want to continue? [y/N]: "
        )

        if answer.lower() not in ["y", "yes"]:
            print("Data collection cancelled.")
            return False

    return True


def main():
    data_folder = Path("data") / DATA_COLLECTION / SUBJECT / SESSION

    # Ask only in the main process, before starting the streamer
    if not ask_before_overwrite(data_folder):
        return

    data_folder.mkdir(parents=True, exist_ok=True)

    # Start streamer AFTER the overwrite check
    _, sm = sifi_bioarmband_streamer(name = "BioArmband_v1_1",emg=True, ppg=True, imu=True)

    odh = OnlineDataHandler(sm)

    training_ui = GUI(
        odh,
        args={
            "media_folder": "images/",
            "data_folder": str(data_folder) + "/",
            "num_reps": NUM_REPS,
            "rep_time": REP_TIME,
            "rest_time": REST_TIME,
            "auto_advance": True,
        },
        width=700,
        height=700,
        gesture_height=300,
        gesture_width=300
    )

    training_ui.download_gestures(GESTURE_LIST, "images/")
    training_ui.start_gui()


if __name__ == "__main__":
    freeze_support()
    main()