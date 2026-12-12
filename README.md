# tapo Recorder
These are a few lines of python code, which access the rtsp stream of a tapo C200 camera. If the image changes above a certain threshold (mean squared error), a video sequence is recorded and stored. 

<img src="https://github.com/eidelen/tapo-recorder/blob/main/rsc/boggen.gif" width="450">

To filter completed clips, install the optional detector with `pip install ultralytics`
and append `--yolo person,cat` to the recorder command. Use comma-separated COCO
class names (quote the list if a name contains spaces). The model downloads on first
use. Matching clips gain the detected labels after the MSE in their filename.
Clips with no matches are deleted. Omit `--yolo` to keep every recording.
