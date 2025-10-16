import cv2
import os

# Path to the video file
video_path = '/home/ganesh/mdm/om/ActionCLIP/Videos/UAV_Human_Dataset/A076: pushing someone/P003S02G10B00H10UC022000LC021000A076R0_08281055.avi'  # Change this to your video file path

# Path to the folder where frames will be stored
output_folder = '/home/ganesh/mdm/om/ActionCLIP/frames/video_frames/UAV_Human_Dataset'  # Change this to your desired folder path

# Create the output folder if it doesn't exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Open the video using OpenCV
cap = cv2.VideoCapture(video_path)

# Check if the video file was opened successfully
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# Read and save frames from the video
frame_count = 0
while True:
    ret, frame = cap.read()
    
    # If frame was read successfully
    if not ret:
        break

    # Save the frame as an image file in the format img_00000.jpg
    frame_filename = os.path.join(output_folder, f"img_{frame_count:05d}.jpg")
    cv2.imwrite(frame_filename, frame)
    frame_count += 1

# Release the video capture object
cap.release()

print(f"Frames have been saved in the folder: {output_folder}")
