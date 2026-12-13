# Resources: https://github.com/xelest/tapo_c200_python_opencv

from concurrent.futures import ThreadPoolExecutor
import argparse
from datetime import datetime
import time
import collections
import cv2    # pip install opencv-python

import img_proc as ip

parser = argparse.ArgumentParser(description='Record images from tapo camera when there is motion.')
parser.add_argument('user', help='Username of the tapo camera')
parser.add_argument('password', help='Password of the tapo camera')
parser.add_argument('ip', help='IP address of the tapo camera')
parser.add_argument('path', help='Path where to store the video clips')
parser.add_argument('threshold', help='MSE threshold for recording a video sequence', type=float)
parser.add_argument('--yolo', metavar='CLASSES', help='Keep clips containing any listed YOLO class, e.g. person,cat')
args = parser.parse_args()

detector = None
if args.yolo:
    from yolo_filter import YoloFilter
    try:
        detector = YoloFilter(args.yolo)
    except (ValueError, ImportError) as error:
        parser.error(str(error))


clip_worker = ThreadPoolExecutor(max_workers=1) if detector else None


def process_clip(filename, frame_count):
    try:
        detector.process(filename, frame_count)
    except Exception as error:
        print(f"YOLO processing failed; kept original clip: {filename} ({error})", flush=True)


def finish_recording(writer, filename, frame_count):
    writer.release()
    if clip_worker:
        clip_worker.submit(process_clip, filename, frame_count)
    else:
        print(f"Stored clip: {filename}", flush=True)


port = 554
length_recording = 80 # frames
length_prev_recording_buffer = 20 # frames

url_lowres = f"rtsp://{args.user}:{args.password}@{args.ip}:{port}/stream2" # stream1 -> higher resolution
cap = None

prev_frame = None
is_recording = False

k_recording = 0
video_writer = None
frame_ring_buffer = collections.deque(maxlen=length_prev_recording_buffer)

while True:
    if cap is None:
        cap = cv2.VideoCapture(url_lowres)

    # Read a frame from the RTSP stream and convert to grayscale
    ret, frame = cap.read() if cap.isOpened() else (False, None)
    if not ret:
        cap.release()
        cap = None
        if video_writer is not None:
            finish_recording(video_writer, recording_file_name, buffered_frames + k_recording)
            video_writer = None
        is_recording = False
        prev_frame = None
        frame_ring_buffer.clear()
        print("Camera stream unavailable. Reconnecting in 2 seconds.", flush=True)
        for _ in range(20):
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            time.sleep(0.1)
        else:
            continue
        break
    h, w, c = frame.shape
    frame_gs = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if c == 3 else frame

    cv2.imshow("RTSP Stream", frame_gs)

    # Keep recorded frames in a ringbuffer
    frame_ring_buffer.append(frame_gs)

    if is_recording:
        k_recording += 1
        video_writer.write(frame_gs)

        # Stop recording when reaching defined number of frames
        if k_recording > length_recording:
            is_recording = False
            prev_frame = None
            finish_recording(video_writer, recording_file_name, buffered_frames + k_recording)
            video_writer = None
            print("Stop recording")

    else:
        # check if there is motion
        if prev_frame is not None:
            mse = ip.mean_square_error(frame_gs, prev_frame)

            # record a movie if there is motion
            if mse > args.threshold:
                is_recording = True
                k_recording = 0

                # create new recording and add the whole frame buffer
                recording_file_name = f"{args.path}/{datetime.now():%Y-%m-%d_%H-%M-%S}-MSE={mse:.0f}.avi"
                video_writer = cv2.VideoWriter(recording_file_name, cv2.VideoWriter_fourcc(*'MJPG'), 10, (w, h),
                                               isColor=False)

                # write whole frame buffer to the newly created video file
                buffered_frames = len(frame_ring_buffer)
                while frame_ring_buffer:
                    video_writer.write(frame_ring_buffer.popleft())

                print("Start recording: MSE=", mse)

        prev_frame = frame_gs

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the RTSP stream and close the window
if video_writer is not None:
    finish_recording(video_writer, recording_file_name, buffered_frames + k_recording)
if cap is not None:
    cap.release()
cv2.destroyAllWindows()
if clip_worker:
    clip_worker.shutdown(wait=True)


